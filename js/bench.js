// Device benchmark (bench.html): runs each face library over the same frames and prints a report to paste back.
// One library per page load (?lib=<name>&run=1), so each starts with a fresh GPU context; progress and results live in
// sessionStorage between loads. Media: bench/media (public domain / CC0, see CREDITS.md).
import { match, move } from './tracker.js';
import { TRACK, sharpness } from './pipeline.js';
import { FACES } from '../bench/media/faces/faces.js';

const BENCH_VERSION = '2026-11-30.3'; // bump when the frames or the measurement change, so reports stay comparable
// An entry may carry adapter URL options after '?': 'yunet?maxside=1280' is yunet with frames shrunk to 1280 px.
const LIBS = ['human', 'yunet', 'yunet?maxside=1280', 'yunet?desc=off', 'mediapipe', 'opencv'];
const TOKYO = Array.from({ length: 25 }, (_, i) => `tokyo-${String(i).padStart(2, '0')}`); // consecutive, 0.2 s apart
const STILLS = ['armstrong', 'shanghai', 'crew', 'chinatown', 'cafeteria', 'kowloon', 'crosswalk', 'platform', 'quebec',
  'vips', 'yenching', 'fudan', 'intersection', 'artemis']; // unrelated photos, 1 face to dense crowds
const FRAMES = [...TOKYO, ...STILLS];
const PASSES = 2, PHONE_OPENCV_FRAMES = 8;
const NEW_MIN = 0.6, MIN_SHARP = 40; // index.html's defaults for "New face min confidence" / "min sharpness"
const KEY = 'faceBench';
// Face-count sweep: synthetic scenes with exactly N faces (crops from the frames above) on a grey background.
const SWEEP_N = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20], SWEEP_R = 5, SWEEP_R_OPENCV = 2;
const SIZES = [['720p', 2 / 3], ['1080p', 1]]; // 720p is the 1080p scene scaled down

const $ = id => document.getElementById(id);
const status = msg => $('status').textContent = msg;
const load = () => { try { return JSON.parse(sessionStorage.getItem(KEY)); } catch { return null; } };
const save = st => sessionStorage.setItem(KEY, JSON.stringify(st));
const UA = navigator.userAgent;
const isPhone = navigator.maxTouchPoints > 0 &&(/Mobi|Android|iPhone|iPad/.test(UA) || /Macintosh/.test(UA)); // Macintosh + touch = iPadOS
const MB = b => (b / 1048576).toFixed(0) + ' MB';
const heap = () => performance.memory ? MB(performance.memory.usedJSHeapSize) : 'n/a';

async function deviceInfo() {
  const d = { date: new Date().toISOString(), ua: UA, platform: navigator.platform, threads: navigator.hardwareConcurrency,
    deviceMemory: navigator.deviceMemory ?? 'n/a', screen: `${screen.width}x${screen.height} @${devicePixelRatio}x`,
    touch: navigator.maxTouchPoints, phone: isPhone, isolated: crossOriginIsolated };
  try {
    const h = await navigator.userAgentData?.getHighEntropyValues(['platformVersion', 'model', 'architecture', 'fullVersionList']);
    if (h) d.uaData = `${h.platform} ${h.platformVersion} ${h.architecture ?? ''} ${h.model ?? ''}`.replace(/\s+/g, ' ').trim()
      + ' · ' + (h.fullVersionList ?? []).filter(b => !/Not.A.Brand/i.test(b.brand)).map(b => `${b.brand} ${b.version}`).join(', ');
  } catch (e) { d.uaData = 'error ' + e.message; }
  try {
    const a = await navigator.gpu?.requestAdapter();
    const i = a ? a.info ?? await a.requestAdapterInfo?.() : null;
    d.webgpu = !navigator.gpu ? 'no WebGPU' : !a ? 'WebGPU present, no adapter' : i ? [i.vendor, i.architecture, i.description].filter(Boolean).join(' / ') || '(adapter info empty)' : 'adapter, no info';
  } catch (e) { d.webgpu = 'error ' + e.message; }
  try {
    const gl = document.createElement('canvas').getContext('webgl'), x = gl?.getExtension('WEBGL_debug_renderer_info');
    d.webgl = !gl ? 'no WebGL' : gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
    gl?.getExtension('WEBGL_lose_context')?.loseContext(); // don't hold a GPU context while the library runs
  } catch (e) { d.webgl = 'error ' + e.message; }
  d.canvas = await canvasCheck();
  return d;
}

// Is canvas readback exact? Fingerprinting protection (Safari 26 by default) adds noise to getImageData, which every
// library that reads pixels from a canvas sees. A drawn pattern of solid colours must read back unchanged; the hash of a
// decoded JPEG also differs if the browser decodes JPEGs differently, so only the pattern test is conclusive.
async function canvasCheck() {
  const c = Object.assign(document.createElement('canvas'), { width: 64, height: 64 }), g = c.getContext('2d', { willReadFrequently: true });
  for (let i = 0; i < 64; i++) { g.fillStyle = `rgb(${i * 4},${255 - i * 4},${(i * 37) % 256})`; g.fillRect((i % 8) * 8, (i >> 3) * 8, 8, 8); }
  const d = g.getImageData(0, 0, 64, 64).data;
  let off = 0;
  for (let p = 0; p < 64 * 64; p++) {
    const i = ((p >> 9) << 3) + ((p % 64) >> 3); // block index: row (p / 64 / 8) * 8 + column (p % 64 / 8)
    if (d[p * 4] !== i * 4 || d[p * 4 + 1] !== 255 - i * 4 || d[p * 4 + 2] !== (i * 37) % 256) off++;
  }
  const img = await loadImg('bench/media/tokyo-00.jpg');
  c.width = img.naturalWidth; c.height = img.naturalHeight; g.drawImage(img, 0, 0);
  const j = g.getImageData(0, 0, c.width, c.height).data;
  let h = 2166136261; for (let i = 0; i < j.length; i++) h = Math.imul(h ^ j[i], 16777619); // FNV-1a
  return `pattern ${off ? `NOT exact: ${off} of 4096 pixels altered (readback noise)` : 'exact'} · tokyo-00 hash ${(h >>> 0).toString(16)}`;
}

// img.decode() can reject spuriously in Chrome ("The source image cannot be decoded") when many images decode at once:
// retry with a fresh Image before giving up.
async function loadImg(src) {
  for (let i = 0; ; i++) {
    const img = new Image(); img.src = src;
    try { await img.decode(); return img; }
    catch (e) { if (i === 2) throw new Error(`${src}: ${e.message}`); await new Promise(r => setTimeout(r, 300)); }
  }
}
const loadImages = names => Promise.all(names.map(n => loadImg(`bench/media/${n}.jpg`)));

// The pipeline's matching (pipeline.js scan()) without the DOM: drop doubled boxes, track, re-find, start new cards.
// Tokyo frames are 200 ms apart (tracked); stills are 3 s apart (beyond TRACK.maxGap, so only a re-find can join them).
function tracker(det) {
  const cards = [];
  const tight = ([x, y, w, h], s = det.boxScale) => [x + w * (1 - s) / 2, y + h * (1 - s) / 2, w * s, h * s];
  const inside = (f, g) => { const cx = f.box[0] + f.box[2] / 2, cy = f.box[1] + f.box[3] / 2;
    return cx > g.box[0] && cx < g.box[0] + g.box[2] && cy > g.box[1] && cy < g.box[1] + g.box[3]; };
  return { cards, add(found, canvas, now) {
    const faces = [...found].sort((a, b) => b.score - a.score).filter((f, i, all) => !all.slice(0, i).some(g => inside(f, g)));
    const tboxes = faces.map(f => tight(f.box));
    const got = match(faces.map((f, i) => ({ box: tboxes[i], embedding: f.embedding })), cards, now,
      { ...TRACK, veto: det.thresholds.veto, sameSim: det.thresholds.same, reidSim: det.thresholds.reid ?? 0, sim: det.similarity });
    faces.forEach((f, i) => {
      const { card, sim } = got[i];
      if (card) { move(card, tboxes[i], now); if (f.embedding && sim < det.thresholds.reid && card.samples.length < 20) card.samples.push(f.embedding); }
      else if (f.score >= NEW_MIN && sharpness(canvas, { x: f.box[0], y: f.box[1], width: f.box[2], height: f.box[3] }) >= MIN_SHARP) {
        const k = { samples: f.embedding ? [f.embedding] : [] }; move(k, tboxes[i], now); cards.push(k);
      }
    });
  } };
}

// Where each face goes in the 1920x1080 scene (seeded, so the same on every device); scene N shows the first N.
// Face widths 80-140 px; each crop is clipped to a circle that touches no other.
const LAYOUT = (() => {
  let s = 20261130; const rnd = () => (s = s * 48271 % 2147483647) / 2147483647; // Park-Miller, exact in doubles
  const out = [];
  for (const f of FACES.slice(0, Math.max(...SWEEP_N))) {
    for (let tries = 0; ; tries++) {
      if (tries > 10000) throw new Error('sweep layout: no room');
      const crop = (80 + rnd() * 60) * f.rect[2] / f.face, r = crop * 0.46;
      const x = r + rnd() * (1920 - 2 * r), y = r + rnd() * (1080 - 2 * r);
      if (out.every(o => Math.hypot(o.x - x, o.y - y) >= o.r + r)) { out.push({ f, x, y, r, crop }); break; }
    }
  }
  return out;
})();

function drawScene(ctx, sprite, n, k) {
  ctx.canvas.width = Math.round(1920 * k); ctx.canvas.height = Math.round(1080 * k);
  ctx.setTransform(k, 0, 0, k, 0, 0);
  const bg = ctx.createLinearGradient(0, 0, 1920, 1080);
  bg.addColorStop(0, '#707070'); bg.addColorStop(1, '#909090');
  ctx.fillStyle = bg; ctx.fillRect(0, 0, 1920, 1080);
  for (const { f, x, y, r, crop } of LAYOUT.slice(0, n)) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.clip();
    ctx.drawImage(sprite, ...f.rect, x - crop / 2, y - crop / 2, crop, crop);
    ctx.restore();
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

async function sweep(lib, det, ctx, sprite, r, at) {
  const cv = lib === 'opencv', reps = cv ? SWEEP_R_OPENCV : SWEEP_R, minScore = det.thresholds.detect;
  const ns = SWEEP_N.filter(n => !cv || n <= (isPhone ? 5 : 10));
  r.sweep = [];
  for (const [size, k] of cv ? SIZES.slice(0, 1) : SIZES) {
    drawScene(ctx, sprite, 1, k);
    at(`sweep ${size} first run`);
    await det.detect(ctx.canvas, minScore); // a new frame size can compile new GPU kernels: not timed
    for (const n of ns) {
      status(`${lib} sweep ${size} N=${n}`);
      drawScene(ctx, sprite, n, k);
      at(`sweep ${size} N=${n}`);
      const ms = [], found = [];
      for (let i = 0; i < reps; i++) {
        const t = performance.now();
        found.push((await det.detect(ctx.canvas, minScore)).length);
        ms.push(performance.now() - t);
      }
      r.sweep.push({ size, n, ms, found });
      await new Promise(requestAnimationFrame);
    }
  }
}

async function runLib(lib, st) {
  const r = { lib, passes: [] };
  st.results[lib] = r; save(st);
  const t0 = performance.now();
  const at = where => { st.at = where; save(st); }; // last step reached, reported if the tab dies
  at('loading the library');
  const det = (await import(`./detectors/${lib.split('?')[0]}.js`)).default;
  r.name = det.name;
  r.summary = await det.load(msg => status(`${lib}: ${msg}`));
  r.loadMs = performance.now() - t0;
  let names = st.frames === false ? [] : FRAMES; // states saved before the sweep existed have no flags: frames on
  if (lib === 'opencv' && isPhone) { names = names.slice(0, PHONE_OPENCV_FRAMES); r.note = `phone: frames capped to first ${PHONE_OPENCV_FRAMES}, sweep to N<=5`; }
  status(`${lib}: loading ${names.length} frames…`);
  const imgs = await loadImages(names);
  const sprite = st.sweep ? (await loadImages(['faces/faces']))[0] : null;
  const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d', { willReadFrequently: true });
  const draw = img => { canvas.width = img.naturalWidth; canvas.height = img.naturalHeight; ctx.drawImage(img, 0, 0); };
  const minScore = det.thresholds.detect;
  if (imgs.length) draw(imgs[0]); else drawScene(ctx, sprite, 1, 2 / 3);
  at('warm-up');
  let t = performance.now();
  await det.detect(canvas, minScore);
  r.warmMs = performance.now() - t;
  for (let p = 1; p <= PASSES && imgs.length; p++) {
    const tr = tracker(det), ms = [], faces = [];
    let now = 0, tokyoCards = 0;
    for (const [i, img] of imgs.entries()) {
      status(`${lib} pass ${p} frame ${i + 1}/${imgs.length}`);
      draw(img);
      at(`pass ${p} frame ${i + 1} (${names[i]}, ${canvas.width}x${canvas.height})`);
      t = performance.now();
      const found = await det.detect(canvas, minScore);
      ms.push(performance.now() - t); faces.push(found.length);
      now += names[i].startsWith('tokyo') ? 200 : 3000;
      tr.add(found, canvas, now);
      if (names[i].startsWith('tokyo')) tokyoCards = tr.cards.length;
      await new Promise(requestAnimationFrame); // let the progress text paint
    }
    r.passes.push({ ms, faces, cards: tr.cards.length, tokyoCards, memory: det.memory() ?? 'n/a', heap: heap() });
    save(st);
  }
  if (sprite) await sweep(lib, det, ctx, sprite, r, at);
  r.backend = det.backend();
}

function next(st) {
  if (st.queue.length) { const q = st.queue[0].split('?')[1]; location.href = `bench.html?lib=${encodeURIComponent(st.queue[0])}&run=1${q ? '&' + q : ''}`; }
  else location.href = 'bench.html?done=1';
}

// ---- report ----
const pct = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const r0 = n => Math.round(n);
const BUCKETS = [[0, 2], [3, 5], [6, 10], [11, Infinity]];

export function report(st) {
  const d = st.device, L = [], W = Math.max(9, ...st.libs.map(l => l.length + 1));
  L.push(`Face bench ${BENCH_VERSION} · ${d.date}`);
  L.push(`UA: ${d.ua}`);
  L.push(`Platform: ${d.platform}${d.uaData ? ' · UA-CH: ' + d.uaData : ''}`);
  L.push(`CPU threads ${d.threads} · deviceMemory ${d.deviceMemory}${d.deviceMemory === 'n/a' ? '' : ' GB'} · screen ${d.screen} · touch ${d.touch}${d.phone ? ' (phone)' : ''} · crossOriginIsolated ${d.isolated}`);
  L.push(`WebGPU: ${d.webgpu}`);
  L.push(`WebGL: ${d.webgl}`);
  L.push(`Canvas readback: ${d.canvas ?? 'n/a'}`);
  L.push(`Frames: ${FRAMES.length} (${TOKYO.length} Tokyo walk + ${STILLS.length} stills), 1280 wide · ${PASSES} passes · ms = detect() incl. descriptors${st.frames === false ? ' · frame set skipped this run' : ''}`);
  L.push('');
  L.push('lib'.padEnd(W) + 'pass  load ms  warm ms  p50  p95   max  faces/fr  cards(tokyo)  backend | memory | JS heap');
  for (const lib of st.libs) {
    const r = st.results[lib];
    if (!r) continue;
    for (const [i, p] of (r.passes ?? []).entries()) {
      const mean = p.faces.reduce((a, b) => a + b, 0) / p.faces.length;
      L.push(`${lib.padEnd(W)}${String(i + 1).padStart(4)}  ${String(r0(r.loadMs)).padStart(7)}  ${String(r0(r.warmMs)).padStart(7)}  ${String(r0(pct(p.ms, 0.5))).padStart(3)}  ${String(r0(pct(p.ms, 0.95))).padStart(4)}  ${String(r0(Math.max(...p.ms))).padStart(4)}  ${mean.toFixed(1).padStart(8)}  ${`${p.cards}(${p.tokyoCards})`.padStart(12)}  ${r.backend ?? '?'} | ${p.memory} | ${p.heap}`);
    }
    if (r.note) L.push(`${lib.padEnd(W)} note: ${r.note}`);
  }
  L.push('');
  L.push('ms/frame by faces in frame (both passes: mean ms, n frames)');
  for (const lib of st.libs) {
    const ps = st.results[lib]?.passes;
    if (!ps?.length) continue;
    const ms = ps.flatMap(p => p.ms), faces = ps.flatMap(p => p.faces);
    L.push(`${lib.padEnd(W)} ` + BUCKETS.map(([lo, hi]) => {
      const sel = ms.filter((_, i) => faces[i] >= lo && faces[i] <= hi);
      return `${lo}${hi === Infinity ? '+' : '-' + hi}: ${sel.length ? r0(sel.reduce((a, b) => a + b, 0) / sel.length) + ' ms n' + sel.length : '-'}`;
    }).join(' · '));
  }
  const sw = st.libs.flatMap(l => SIZES.map(([size]) => [`${l} @${size}`, (st.results[l]?.sweep ?? []).filter(s => s.size === size)]))
    .filter(([, rows]) => rows.length);
  if (sw.length) {
    const SW = Math.max(...sw.map(([label]) => label.length)) + 1;
    const table = (title, cell) => {
      L.push('', title);
      L.push('N'.padEnd(SW) + SWEEP_N.map(n => String(n).padStart(9)).join(''));
      for (const [label, rows] of sw) L.push(label.padEnd(SW) + SWEEP_N.map(n => { const s = rows.find(s => s.n === n); return (s ? cell(s) : '-').padStart(9); }).join(''));
    };
    L.push('', `Face-count sweep: scenes with exactly N faces (80-140 px wide at 1080p, 2/3 of that at 720p) on grey; ${SWEEP_R} runs each (opencv ${SWEEP_R_OPENCV}, 720p and N<=10 only)`);
    table('face-count sweep: median ms (faces found)', s => `${r0(pct(s.ms, 0.5))}(${pct(s.found, 0.5)})`);
    table('face-count sweep: max ms', s => String(r0(Math.max(...s.ms))));
  }
  L.push('');
  L.push('Versions: ' + (st.libs.map(l => st.results[l]?.summary).filter(Boolean).join(' | ') || '-'));
  L.push('Errors: ' + (st.errors.length ? '' : 'none'));
  for (const e of st.errors) L.push('  ' + e);
  return L.join('\n');
}

function showReport(st) {
  $('report').textContent = report(st);
  $('out').hidden = false;
}

$('copy').onclick = async () => {
  const text = $('report').textContent;
  try { await navigator.clipboard.writeText(text); $('copied').textContent = 'Copied.'; }
  catch { // iOS without permission, or http: select it so the user can copy by hand
    const range = document.createRange(); range.selectNodeContents($('report'));
    getSelection().removeAllRanges(); getSelection().addRange(range);
    let ok = false; try { ok = document.execCommand('copy'); } catch {}
    $('copied').textContent = ok ? 'Copied.' : 'Selected: use the system Copy.';
  }
};

$('ver').textContent = 'v' + BENCH_VERSION;
$('libs').innerHTML = LIBS.map(l => `<label><input type="checkbox" value="${l}" checked> ${l}</label>`).join(' ');
$('phone').textContent = isPhone ? `Phone detected: OpenCV.js runs only the first ${PHONE_OPENCV_FRAMES} frames and sweep scenes up to 5 faces.` : '';
$('run').onclick = async () => {
  const libs = [...document.querySelectorAll('#libs input:checked')].map(i => i.value);
  const frames = $('frameset').checked, sweep = $('sweep').checked;
  if (!libs.length) return status('Pick at least one library.');
  if (!frames && !sweep) return status('Pick the frame set, the sweep or both.');
  $('run').disabled = true;
  status('Reading device info…');
  save({ libs, queue: [...libs], results: {}, errors: [], started: null, frames, sweep, device: await deviceInfo() });
  next(load());
};

const params = new URLSearchParams(location.search), st = load(), lib = params.get('lib');
if (params.get('run') && st && lib === st.queue[0]) {
  $('run').disabled = true;
  if (st.started === lib) { // the page reloaded mid-run: the tab crashed or ran out of memory
    st.errors.push(`${lib}: page reloaded during the run (crash or out of memory?) at ${st.at ?? '?'}`);
    st.queue.shift(); st.started = null;
    if (lib === 'yunet') { // retry on the CPU to tell a WebGPU crash from running out of memory
      st.queue.unshift('yunet?backend=wasm'); st.libs.splice(st.libs.indexOf('yunet') + 1, 0, 'yunet?backend=wasm');
    }
    save(st); next(st);
  } else {
    st.started = lib; save(st);
    try { await runLib(lib, st); }
    catch (e) { st.errors.push(`${lib}: ${e?.message ?? e}`); console.error(e); }
    st.queue.shift(); st.started = null; save(st);
    status(`${lib} done.`);
    next(st);
  }
} else if (st?.device && !st.queue.length) { status('Done. Copy the report below.'); showReport(st); }
else if (st?.device) { status('A run was interrupted. Press Run to start again.'); showReport(st); }
