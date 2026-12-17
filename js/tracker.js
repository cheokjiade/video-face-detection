// Tracker shared by every face library (from the library bake-off), so libraries differ only in detection and descriptor.
// Cards: { c: [x, y] box centre, v: [vx, vy] px/ms or null, w: box width, last: ms, samples: [descriptor] }
// Faces: { box: [x, y, w, h], embedding? }. Boxes are tight face boxes (YuNet-sized; see boxScale in the adapters).
// Options: maxDist (centre distance in box widths, after prediction), maxGap (ms a card stays trackable), veto (min
// descriptor similarity for a position match), reidSim / margin / sameSim / reidMinW (px) for the re-find, sim(a, b).

export const cosine = (a, b) => { let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / Math.sqrt(na * nb); };
const centre = b => [b[0] + b[2] / 2, b[1] + b[3] / 2];
// Distance from a box to where a card should be now (constant velocity), in box widths.
const dist = (box, k, now) => { const dt = now - k.last, [vx, vy] = k.v ?? [0, 0], c = centre(box);
  return Math.hypot(c[0] - k.c[0] - vx * dt, c[1] - k.c[1] - vy * dt) / Math.max(box[2], k.w); };

// Best card for a descriptor (its closest sample) and the runner-up card's similarity, so a re-find can demand a clear winner.
// ponytail: linear scan over cards x samples, fine for hundreds of cards; use a vector index for thousands
export function bestMatch(desc, cards, sim) {
  let face = null, s1 = 0, second = 0;
  if (desc && sim) for (const k of cards) {
    let s = 0;
    for (const d of k.samples) s = Math.max(s, sim(desc, d));
    if (s > s1) { second = s1; face = k; s1 = s; } else if (s > second) second = s;
  }
  return { face, sim: s1, second };
}

// -> one entry per face: { card, sim, refound } or, when nothing matched, { closest, sim } (best unclaimed card, for the log).
// 1. Track: pair each face with a card seen within maxGap whose predicted centre (constant velocity) is within maxDist
//    widths, unless the descriptor vetoes it; closest pairs first, one card per face.
// 2. Re-find the rest by descriptor among cards nobody claimed this frame, strictly (threshold, margin over the runner-up),
//    and only for faces of at least reidMinW px: smaller faces' descriptors match almost anyone.
export function match(faces, cards, now, o) {
  const pairs = [], out = faces.map(() => ({})), used = new Set();
  for (const k of cards) if (now - k.last <= o.maxGap) faces.forEach((f, i) => {
    const d = dist(f.box, k, now);
    if (d > o.maxDist) return;
    const s = bestMatch(f.embedding, [k], o.sim).sim;
    if (o.sim && f.embedding && k.samples.length && s < o.veto) return;
    pairs.push([d, i, k, s]);
  });
  for (const [, i, k, sim] of pairs.sort((a, b) => a[0] - b[0])) if (!out[i].card && !used.has(k)) { out[i] = { card: k, sim }; used.add(k); }
  faces.forEach((f, i) => {
    if (out[i].card) return;
    const m = bestMatch(f.embedding, cards.filter(k => !used.has(k)), o.sim);
    out[i] = { closest: m.face, sim: m.sim };
    if (m.face && f.box[2] >= o.reidMinW && m.sim >= o.reidSim && (m.sim - m.second >= o.margin || m.sim >= o.sameSim)) {
      out[i] = { card: m.face, sim: m.sim, refound: true }; used.add(m.face);
    }
  });
  return out;
}

// Which faces position alone can't place safely, so they need a descriptor (for adapters that can skip it, see yunet.js).
// Sure = within `near` widths of one card seen in the last `stale` ms, no other card or face within `clear` widths of being as
// close, and that card's descriptor was checked (card.checked, set by the caller) in the last `refresh` ms. Tuned on one crowd clip
// at 10 scans/s: 39% of descriptors, 1 of 823 faces on a wrong card (all: 0, none: 33). Without refresh a swap is never noticed
// (32 wrong). stale is above a slow phone's scan time: below it every face is unsure, scans get slower still and stay that way.
export const SURE = { near: 0.5, clear: 0.6, stale: 350, refresh: 500 };
export function unsure(faces, cards, now, { maxGap }) {
  const near = cards.filter(k => now - k.last <= maxGap).map(k => ({ k, d: faces.map(f => dist(f.box, k, now)) }));
  return faces.map((_, i) => {
    const [a, b] = [...near].sort((x, y) => x.d[i] - y.d[i]);
    if (!a || a.d[i] > SURE.near || now - a.k.last > SURE.stale || now - (a.k.checked ?? -Infinity) > SURE.refresh) return true;
    return Math.min(b?.d[i] ?? Infinity, ...a.d.filter((_, j) => j !== i)) < a.d[i] + SURE.clear;
  });
}

// Move a card to a new sighting; velocity is the average of the last two steps.
export function move(k, box, now) {
  const c = centre(box);
  if (k.c) { const dt = now - k.last, v = [(c[0] - k.c[0]) / dt, (c[1] - k.c[1]) / dt];
    k.v = k.v ? [(k.v[0] + v[0]) / 2, (k.v[1] + v[1]) / 2] : v; }
  Object.assign(k, { c, w: box[2], last: now });
}

export function selfCheck() {
  const O = { maxDist: 0.8, maxGap: 500, veto: -1, reidSim: Infinity, margin: 0.05, sameSim: 0.95, reidMinW: 0, sim: cosine };
  const run = (frames, o) => { const cards = [];
    for (const { t, faces } of frames) match(faces, cards, t, { ...O, ...o }).forEach((m, i) => {
      let k = m.card;
      if (!k) cards.push(k = { id: cards.length + 1, samples: [], hits: [] });
      k.hits.push(i); if (faces[i].embedding) k.samples.push(faces[i].embedding); move(k, faces[i].box, t);
    });
    return cards; };
  const at = (box, embedding = [1, 0]) => ({ box, embedding });
  const cross = [0, 200, 400, 600, 1000, 1200, 1400].map(t => ({ t, faces: [at([100 + t / 10, 100, 40, 40]), at([300 - t / 10, 110, 40, 40], [0, 1])] }));
  const cr = run(cross);
  console.assert(cr.length === 2 && cr.every(k => k.hits.every(i => i === k.hits[0])), 'tracker: constant velocity keeps crossing faces apart');
  const two = [{ t: 0, faces: [at([0, 0, 10, 10]), at([100, 0, 10, 10])] }, { t: 100, faces: [at([102, 1, 10, 10]), at([1, 1, 11, 11])] }];
  console.assert(run(two).every(k => k.hits[0] !== k.hits[1]) && run(two).length === 2, 'tracker: closest pairs first');
  const far = [{ t: 0, faces: [at([0, 0, 10, 10])] }, { t: 100, faces: [at([9, 0, 10, 10])] }];
  console.assert(run(far).length === 2 && run(far, { maxGap: 50 }).length === 2 && run(far, { maxDist: 1 }).length === 1, 'tracker: only nearby, recent cards');
  const sw = [{ t: 0, faces: [at([0, 0, 10, 10])] }, { t: 200, faces: [at([1, 0, 10, 10], [0, 1])] }];
  console.assert(run(sw, { veto: 0.5 }).length === 2 && run(sw).length === 1, 'tracker: veto splits different faces');
  const re = w => [{ t: 0, faces: [at([0, 0, w, w])] }, { t: 2000, faces: [at([300, 0, w, w], [1, 0.01])] }];
  console.assert(run(re(30), { reidSim: 0.9 }).length === 1 && run(re(30)).length === 2 && run(re(10), { reidSim: 0.9, reidMinW: 24 }).length === 2,
    'tracker: re-find joins a card, but not for small faces');
  const a = [1, 0], b = [-1, 0], m1 = bestMatch(a, [{ id: 1, samples: [b, a] }], cosine);
  console.assert(m1.face?.id === 1 && m1.sim === 1 && bestMatch(a, [{ samples: [b] }], cosine).sim < 0.5, 'tracker: any identical sample matches');
  console.assert(bestMatch(a, [{ samples: [a] }, { samples: [a] }], cosine).second === 1, 'tracker: runner-up card is reported');
  const card = (x, o) => ({ c: [x + 5, 5], v: null, w: 10, last: 900, checked: 900, samples: [], ...o }), need = (xs, ks) => unsure(xs.map(x => at([x, 0, 10, 10])), ks, 1000, { maxGap: 2500 }).join();
  console.assert(need([1], [card(0)]) === 'false' && need([1, 50], [card(0)]) === 'false,true', 'tracker: one close, fresh card needs no descriptor; a new face does');
  console.assert(need([1], [card(0), card(6)]) === 'true' && need([1, 6], [card(0)]) === 'true,true', 'tracker: a rival card or face needs a descriptor');
  console.assert(need([1], [card(0, { last: 500 })]) === 'true' && need([1], [card(0, { checked: 400 })]) === 'true' && need([1], [card(0, { checked: undefined })]) === 'true',
    'tracker: a gap or an old check needs a descriptor');
  const tie = [{ t: 0, faces: [at([0, 0, 30, 30]), at([100, 0, 30, 30])] }, { t: 2000, faces: [at([300, 0, 30, 30])] }];
  console.assert(run(tie, { reidSim: 0.9, sameSim: Infinity }).length === 3 && run(tie, { reidSim: 0.9 }).length === 2,'tracker: re-find needs a margin unless near-identical');
}
