// The pipeline shared by every face library: scan a frame, match faces to cards (js/tracker.js), score and keep crops,
// draw boxes, write the log and the performance panel. The library comes in as an adapter (see js/detectors/human.js).
import { match, move, bestMatch, selfCheck as trackerSelfCheck } from './tracker.js';

const $ = id => document.getElementById(id);
const frame = document.createElement('canvas');
frame.getContext('2d', { willReadFrequently: true }); // pixels are read back every scan
const known = []; // cards still being matched: { id, samples: [], c, v, w, last, score, early, late, first, count, el }
window.known = known; // early/late crops are read from here (console, tests, a later integration)
let det, video, total = 0, firstScan = null; // total = unique faces ever, including forgotten ones; firstScan in Date ms
const cards = []; // every card ever made, for export: forgetting and MAX_CARDS drop them from `known` and the page

const MAX_LOG = 500, MAX_CARDS = 200; // keep long runs from growing the page forever
export const log = msg => {
  const el = $('log'); el.append(msg + '\n');
  while (el.childNodes.length > MAX_LOG) el.firstChild.remove();
  el.scrollTop = 1e9; console.log(msg);
};
const toBox = ([x, y, width, height]) => ({ x, y, width, height }); // adapter boxes are [x, y, w, h]
const tight = ([x, y, w, h], s = det.boxScale) => [x + w * (1 - s) / 2, y + h * (1 - s) / 2, w * s, h * s]; // same centre

// Each card keeps several descriptors from different views (near/far, head turned); a sighting matches a card if it is
// close to ANY of them. One descriptor per card split one walking person into two cards in the Tokyo walk test as her
// face grew and turned. A view is added only when it isn't already a confident match (below the re-find threshold),
// and only from trusted sightings (tracked, or a strict re-find): adding samples from borderline matches let one card
// absorb several look-alike (masked) people in a crowd test, as each wrong match made the next one easier.
const MAX_SAMPLES = 20;
const keepsView = (sim, n) => sim < det.thresholds.reid && n < MAX_SAMPLES;

// Tracking (js/tracker.js): in a masked crowd FaceRes rated different people 0.63 alike (median), so the descriptor
// can't tell neighbours apart. Box position can: a face goes to the card whose predicted centre (constant velocity) is
// closest, within MAX_DIST box widths. Centre distance rather than IoU: in a crowd walking toward the camera, faces moved
// a median 0.46 widths between scans. The descriptor only vetoes (det.thresholds.veto), so a clearly different person who
// steps into a card's spot can't inherit it. maxDist: the library bake-off's 1.0 widths after prediction, measured with
// Human's box (so 2 tight widths). maxGap 2.5 s: the bake-off's 1.5 s split the Tokyo walk into 3 cards (the face went
// undetected for up to 2 s at a time at 2 scans/s). reidMinW 0: the bake-off's 24 px floor blocked most re-finds in the
// street-crossing test (110 cards instead of 35) without fewer mixed-up early/late pairs.
// Re-find (faces tracking couldn't place) searches all remembered cards (forgetting bounds it) and must beat the runner-up
// by 0.05, unless near-identical (det.thresholds.same; FaceRes 0.95): once a person had two cards, both scored high and the
// margin alone blocked every re-find, so each return made yet another card. Descriptor thresholds live in the adapter;
// faces without a descriptor (too small, or a library without one) are matched by position only.
export const TRACK = { maxDist: 2, maxGap: 2500, reidMinW: 0, margin: 0.05 };

// Blur score: variance of the Laplacian on a fixed-size grey crop (higher = sharper).
// Detector confidence stays ~97-100% on blurred faces, so it can't be used for this.
const sharpCanvas = Object.assign(document.createElement('canvas'), { width: 64, height: 64 });
export function sharpness(source, box) {
  const S = 64, ctx = sharpCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, box.x, box.y, box.width, box.height, 0, 0, S, S);
  const d = ctx.getImageData(0, 0, S, S).data, g = new Float32Array(S * S);
  for (let i = 0; i < g.length; i++) g[i] = d[i * 4] * 0.299 + d[i * 4 + 1] * 0.587 + d[i * 4 + 2] * 0.114;
  let sum = 0, sq = 0, n = 0;
  for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
    const i = y * S + x, lap = g[i - 1] + g[i + 1] + g[i - S] + g[i + S] - 4 * g[i];
    sum += lap; sq += lap * lap; n++;
  }
  return sq / n - (sum / n) ** 2;
}

// Head turn in degrees from the adapter (Human: from the mesh, no extra model).
// frontal: 1 facing the camera, falling linearly to 0 at MAX_TURN of combined yaw and pitch.
// Linear is the simplest curve that halves a 30° profile's score, so it needs twice the sharpness to win.
const MAX_TURN = 60;
const turn = f => f.yaw == null ? MAX_TURN : Math.hypot(f.yaw, f.pitch ?? 0); // unknown = worst
const frontal = f => Math.max(0, 1 - turn(f) / MAX_TURN);
// Each card keeps its best crop (score = sharpness x frontal) from its first EARLY_MS and from after it:
// two different images of the same person, e.g. one to enrol and one to search with in a matching service.
const EARLY_MS = 1000;

function snapshot(box) {
  const pad = box.width * 0.3, c = document.createElement('canvas');
  const x = Math.max(0, box.x - pad), y = Math.max(0, box.y - pad);
  const w = Math.min(frame.width - x, box.width + pad * 2), h = Math.min(frame.height - y, box.height + pad * 2);
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(frame, x, y, w, h, 0, 0, w, h);
  return c.toDataURL('image/jpeg', 0.9); // this is what you'd POST to the API later
}

// Each crop keeps the descriptor of the face it shows, so a consumer can check early and late are one person.
const pairSim = k => k.late?.desc && k.early.desc && det.similarity ? det.similarity(k.early.desc, k.late.desc) : null;
window.pairSim = pairSim;

// Times are Date ms, as is t0 (the first scan), so a consumer gets offsets into the video/session as first - t0.
const exported = k => k.out ?? { id: k.id, first: k.first, last: k.last, count: k.count, pairSim: pairSim(k), early: k.early.url, late: k.late?.url ?? null };
export const exportCards = (source, lib) =>
  ({ version: 1, source, lib, exported: new Date().toISOString(), t0: firstScan, cards: cards.map(exported) });

function addFace(f, tbox, box, score, now) {
  const early = { url: snapshot(box), score, desc: f.embedding };
  const face = { id: ++total, samples: f.embedding ? [f.embedding] : [], score, early, late: null, first: now, count: 1, el: document.createElement('div') };
  move(face, tbox, now);
  face.el.className = 'face';
  face.el.innerHTML = `<img src="${early.url}" alt="Face ${face.id}"><div><b>#${face.id}</b> <span class="t"></span></div>`;
  $('faces').append(face.el);
  while ($('faces').children.length > MAX_CARDS) $('faces').firstElementChild.remove();
  known.push(face); cards.push(face);
  $('count').textContent = total;
  return face;
}

function render(face) {
  const time = ms => new Date(ms).toLocaleTimeString();
  face.el.querySelector('.t').textContent = `${time(face.first)}–${time(face.last)} · ${face.count} seen`;
}

// ---- performance: scan timing, FPS, memory ----
const perf = { n: 0, recent: [], max: 0, scanStamps: [], frameStamps: [], loadMs: '' };
const MB = b => (b / 1048576).toFixed(1) + ' MB';
const perSec = stamps => { const now = performance.now(); while (stamps.length && now - stamps[0] > 2000) stamps.shift(); return stamps.length / 2; };

function showPerf(copy, model, matching, faces) {
  const total = copy + model + matching, budget = +$('interval').value * 1000;
  perf.n++; perf.max = Math.max(perf.max, total); perf.scanStamps.push(performance.now());
  perf.recent = [...perf.recent.slice(-19), total]; // rolling window shows thermal slowdown that a lifetime average hides
  const avg = perf.recent.reduce((a, b) => a + b) / perf.recent.length;
  const slow = budget > 0 && avg > budget * 0.6; // scans eating most of the interval = preview stutters, interval drifts
  const r = n => n.toFixed(0);
  const cam = video.srcObject?.getVideoTracks()[0]?.getSettings() ?? {};
  const heap = performance.memory ? MB(performance.memory.usedJSHeapSize) : 'n/a (Chromium only)';
  $('perf').textContent = [
    `${budget === 0 ? 'CONTINUOUS' : slow ? 'SLOW' : 'OK'} · avg ${r(avg)} ms over last ${perf.recent.length} scans · max ${r(perf.max)} ms · budget ${budget || '—'} ms · ${perf.n} scans`,
    `FPS: scanning ${perSec(perf.scanStamps).toFixed(1)}/s (device could do ${(1000 / avg).toFixed(1)}/s) · page ${r(perSec(perf.frameStamps))}/s · camera ${cam.frameRate ? r(cam.frameRate) : '?'}/s`,
    `Last scan ${r(total)} ms = frame copy ${r(copy)} + models ${r(model)} + matching ${r(matching)} · ${faces} face(s)`,
    `Memory: ${det.name} ${det.memory() ?? 'n/a'} · JS heap ${heap}`,
    `Library ${det.name} · backend ${det.backend()} · camera ${video.videoWidth}×${video.videoHeight} · ${perf.loadMs}`,
  ].join('\n');
  $('perf').className = slow ? 'slow' : '';
}

// Boxes are drawn at the scanned frame's pixel size; CSS stretches the canvas over the video.
// They are as old as the last scan, so at a 0.5 s interval they trail moving people.
function drawBoxes(boxes) {
  const c = $('overlay'), ctx = c.getContext('2d');
  c.width = frame.width; c.height = frame.height; // also clears
  const lw = Math.max(2, frame.width / 320);
  ctx.lineWidth = lw; ctx.font = `bold ${lw * 7}px system-ui, sans-serif`; ctx.textBaseline = 'bottom';
  for (const { box, label, ok } of boxes) {
    ctx.strokeStyle = ctx.fillStyle = ok ? '#3f3' : '#fc3'; // green = matched/new card, yellow = rejected (blurry/unsure)
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    const w = ctx.measureText(label).width + lw * 2, h = lw * 8, y = Math.max(h, box.y);
    ctx.fillRect(box.x - lw / 2, y - h, w, h);
    ctx.fillStyle = '#000'; ctx.fillText(label, box.x + lw / 2, y - lw / 2);
  }
}

async function scan() {
  const now = Date.now(), t = new Date(now).toLocaleTimeString(), t0 = performance.now();
  firstScan ??= now;
  const forget = +$('forget').value * 60000; // drop cards not seen for a while: keeps matching fast, frees their samples
  if (forget) for (let i = known.length; i--;) if (now - known[i].last > forget) {
    const k = known.splice(i, 1)[0]; k.out = exported(k); // freeze the export first: pairSim needs the descriptors
    Object.assign(k, { samples: [], early: null, late: null }); // free them even if something still holds the card
  }
  frame.width = video.videoWidth; frame.height = video.videoHeight;
  frame.getContext('2d').drawImage(video, 0, 0); // freeze the frame so the crop matches the detection
  const t1 = performance.now();
  const found = await det.detect(frame, +$('detMin').value); // Human: 0.2 found ~2x the faces of 0.5 in crowd tests, at ~2x the time
  const t2 = performance.now();
  // The detector occasionally returns two boxes for one face (seen in the Tokyo walk test), which made a
  // duplicate card. Drop any box whose centre lies inside a higher-scoring box.
  const inside = (f, g) => { const cx = f.box[0] + f.box[2] / 2, cy = f.box[1] + f.box[3] / 2;
    return cx > g.box[0] && cx < g.box[0] + g.box[2] && cy > g.box[1] && cy < g.box[1] + g.box[3]; };
  const faces = found.sort((a, b) => b.score - a.score).filter((f, i, all) => !all.slice(0, i).some(g => inside(f, g)));
  // Track first (predicted box position vs recently seen cards), then re-find the rest by descriptor, strictly.
  const tboxes = faces.map(f => tight(f.box));
  const got = match(faces.map((f, i) => ({ box: tboxes[i], embedding: f.embedding })), known, now,
    { ...TRACK, veto: det.thresholds.veto, sameSim: det.thresholds.same, reidSim: +$('threshold').value, sim: det.similarity });
  const seen = [], boxes = [];
  for (const [i, f] of faces.entries()) {
    const box = toBox(f.box), sharp = sharpness(frame, box), score = sharp * frontal(f);
    const tag = `${Math.round(f.score * 100)}%/s${Math.round(sharp)}`, yaw = Math.round(f.yaw ?? NaN);
    let { card: face, sim, refound, closest } = got[i];
    if (face) {
      face.count++; move(face, tboxes[i], now);
      if (f.embedding && keepsView(sim, face.samples.length)) face.samples.push(f.embedding);
      const slot = now - face.first <= EARLY_MS ? 'early' : 'late';
      if (score > (face[slot]?.score ?? -1)) {
        face[slot] = { url: snapshot(box), score, desc: f.embedding };
        if (score > face.score) { face.score = score; face.el.querySelector('img').src = face[slot].url; } // card shows the overall best
      }
    } else if (f.score >= +$('newMin').value && sharp >= +$('minSharp').value) {
      face = addFace(f, tboxes[i], box, score, now);
      log(`${t}  NEW face #${face.id} (${tag} yaw ${yaw}° pitch ${Math.round(f.pitch ?? NaN)}°${closest ? `, closest was #${closest.id} at ${sim.toFixed(2)}` : ''})`);
    } else { seen.push(`?${tag}`); boxes.push({ box, label: `? ${Math.round(f.score * 100)}% yaw ${yaw}°`, ok: false }); continue; } // blurry or unsure: don't start a new face from it
    seen.push('#' + face.id + (refound ? '~' + sim.toFixed(2) : '')); // ~0.85 = re-found by descriptor, not tracked
    boxes.push({ box, label: `#${face.id}`, ok: true });
    render(face);
  }
  drawBoxes(boxes);
  const t3 = performance.now(), ms = Math.round(t3 - t0);
  showPerf(t1 - t0, t2 - t1, t3 - t2, faces.length);
  if (faces.length) log(`${t}  ${faces.length} face(s): ${seen.join(' ')}  [${ms} ms]`);
}

// Scans the video whenever the last scan is done and the interval has passed.
export function start(videoEl) {
  video = videoEl;
  let busy = false, lastScan = -Infinity;
  (function loop() {
    const now = performance.now();
    perf.frameStamps.push(now); perSec(perf.frameStamps); // perSec also trims old stamps
    if (!busy && !video.paused && video.readyState >= 2 && now / 1000 - lastScan >= +$('interval').value) {
      busy = true; lastScan = now / 1000;
      scan().catch(e => log('Error: ' + e.message)).finally(() => busy = false);
    }
    requestAnimationFrame(loop);
  })();
}

// Takes the loaded adapter; runs the self-check of the matching logic.
export function init(adapter, loadInfo) {
  det = adapter; perf.loadMs = loadInfo; log(loadInfo);
  $('threshold').value = det.thresholds.reid ?? '';
  $('detMin').value = det.thresholds.detect; // detector scores aren't comparable across libraries
  $('threshold').disabled = !det.similarity; // no descriptor: nothing to re-find with
  trackerSelfCheck();
  const r = det.thresholds.reid;
  console.assert(r == null || (keepsView(r - 0.1, 1) && !keepsView(r + 0.1, 1) && !keepsView(r - 0.1, MAX_SAMPLES)), 'only new views add a sample');
  console.assert(frontal({ yaw: 0, pitch: 0 }) === 1 && frontal({ yaw: 60, pitch: 0 }) < 0.01 && Math.abs(frontal({ yaw: 0, pitch: -30 }) - 0.5) < 0.01 && frontal({}) === 0,
    'frontal: 1 facing, 0 at 60° or unknown');
  const t = tight([10, 20, 40, 60], 0.5);
  console.assert(t.join() === '20,35,20,30', 'tight box keeps the centre');
  if (det.similarity) { // the library's own similarity: identical descriptors match, opposite ones don't
    const a = Array.from({ length: 1024 }, (_, i) => Math.sin(i)), b = a.map(v => -v);
    console.assert(bestMatch(a, [{ samples: [b, a] }], det.similarity).sim > 0.99 && bestMatch(a, [{ samples: [b] }], det.similarity).sim < 0.5,
      'library similarity: identical matches, opposite does not');
  }
}
