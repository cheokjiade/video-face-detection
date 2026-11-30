// Device benchmark (bench.html): runs each face library over the same frames and prints a report to paste back.
// One library per page load (?lib=<name>&run=1), so each starts with a fresh GPU context; progress and results live in
// sessionStorage between loads. Media: bench/media (public domain / CC0, see CREDITS.md).
import { match, move } from './tracker.js';
import { TRACK, sharpness } from './pipeline.js';

const BENCH_VERSION = '2026-11-30.1'; // bump when the frames or the measurement change, so reports stay comparable
const LIBS = ['human', 'yunet', 'mediapipe', 'opencv'];
const TOKYO = Array.from({ length: 25 }, (_, i) => `tokyo-${String(i).padStart(2, '0')}`); // consecutive, 0.2 s apart
const STILLS = ['armstrong', 'shanghai', 'crew', 'chinatown', 'cafeteria', 'kowloon', 'crosswalk', 'platform', 'quebec',
  'vips', 'yenching', 'fudan', 'intersection', 'artemis']; // unrelated photos, 1 face to dense crowds
const FRAMES = [...TOKYO, ...STILLS];
const PASSES = 2, PHONE_OPENCV_FRAMES = 8;
const NEW_MIN = 0.6, MIN_SHARP = 40; // index.html's defaults for "New face min confidence" / "min sharpness"
const KEY = 'faceBench';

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
  return d;
}

function loadImages(names) {
  return Promise.all(names.map(async n => { const img = new Image(); img.src = `bench/media/${n}.jpg`; await img.decode(); return img; }));
}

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

async function runLib(lib, st) {
  const r = { lib, passes: [] };
  st.results[lib] = r; save(st);
  const t0 = performance.now();
  const at = where => { st.at = where; save(st); }; // last step reached, reported if the tab dies
  at('loading the library');
  const det = (await import(`./detectors/${lib.split('@')[0]}.js`)).default; // 'yunet@wasm' = yunet with ?backend=wasm
  r.name = det.name;
  r.summary = await det.load(msg => status(`${lib}: ${msg}`));
  r.loadMs = performance.now() - t0;
  let names = FRAMES;
  if (lib === 'opencv' && isPhone) { names = FRAMES.slice(0, PHONE_OPENCV_FRAMES); r.note = `phone: capped to first ${names.length} frames`; }
  status(`${lib}: loading ${names.length} frames…`);
  const imgs = await loadImages(names);
  const canvas = document.createElement('canvas'), ctx = canvas.getContext('2d', { willReadFrequently: true });
  const draw = img => { canvas.width = img.naturalWidth; canvas.height = img.naturalHeight; ctx.drawImage(img, 0, 0); };
  const minScore = det.thresholds.detect;
  draw(imgs[0]);
  at('warm-up');
  let t = performance.now();
  await det.detect(canvas, minScore);
  r.warmMs = performance.now() - t;
  for (let p = 1; p <= PASSES; p++) {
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
  r.backend = det.backend();
}

function next(st) {
  if (st.queue.length) location.href = `bench.html?lib=${st.queue[0]}&run=1${st.queue[0].includes('@') ? '&backend=' + st.queue[0].split('@')[1] : ''}`;
  else location.href = 'bench.html?done=1';
}

// ---- report ----
const pct = (a, q) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const r0 = n => Math.round(n);
const BUCKETS = [[0, 2], [3, 5], [6, 10], [11, Infinity]];

export function report(st) {
  const d = st.device, L = [];
  L.push(`Face bench ${BENCH_VERSION} · ${d.date}`);
  L.push(`UA: ${d.ua}`);
  L.push(`Platform: ${d.platform}${d.uaData ? ' · UA-CH: ' + d.uaData : ''}`);
  L.push(`CPU threads ${d.threads} · deviceMemory ${d.deviceMemory}${d.deviceMemory === 'n/a' ? '' : ' GB'} · screen ${d.screen} · touch ${d.touch}${d.phone ? ' (phone)' : ''} · crossOriginIsolated ${d.isolated}`);
  L.push(`WebGPU: ${d.webgpu}`);
  L.push(`WebGL: ${d.webgl}`);
  L.push(`Frames: ${FRAMES.length} (${TOKYO.length} Tokyo walk + ${STILLS.length} stills), 1280 wide · ${PASSES} passes · ms = detect() incl. descriptors`);
  L.push('');
  L.push('lib       pass  load ms  warm ms  p50  p95   max  faces/fr  cards(tokyo)  backend | memory | JS heap');
  for (const lib of st.libs) {
    const r = st.results[lib];
    if (!r) continue;
    for (const [i, p] of (r.passes ?? []).entries()) {
      const mean = p.faces.reduce((a, b) => a + b, 0) / p.faces.length;
      L.push(`${lib.padEnd(9)} ${String(i + 1).padStart(4)}  ${String(r0(r.loadMs)).padStart(7)}  ${String(r0(r.warmMs)).padStart(7)}  ${String(r0(pct(p.ms, 0.5))).padStart(3)}  ${String(r0(pct(p.ms, 0.95))).padStart(4)}  ${String(r0(Math.max(...p.ms))).padStart(4)}  ${mean.toFixed(1).padStart(8)}  ${`${p.cards}(${p.tokyoCards})`.padStart(12)}  ${r.backend ?? '?'} | ${p.memory} | ${p.heap}`);
    }
    if (r.note) L.push(`${lib.padEnd(9)} note: ${r.note}`);
  }
  L.push('');
  L.push('ms/frame by faces in frame (both passes: mean ms, n frames)');
  for (const lib of st.libs) {
    const ps = st.results[lib]?.passes;
    if (!ps?.length) continue;
    const ms = ps.flatMap(p => p.ms), faces = ps.flatMap(p => p.faces);
    L.push(`${lib.padEnd(9)} ` + BUCKETS.map(([lo, hi]) => {
      const sel = ms.filter((_, i) => faces[i] >= lo && faces[i] <= hi);
      return `${lo}${hi === Infinity ? '+' : '-' + hi}: ${sel.length ? r0(sel.reduce((a, b) => a + b, 0) / sel.length) + ' ms n' + sel.length : '-'}`;
    }).join(' · '));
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
$('phone').textContent = isPhone ? `Phone detected: OpenCV.js runs only the first ${PHONE_OPENCV_FRAMES} frames.` : '';
$('run').onclick = async () => {
  const libs = [...document.querySelectorAll('#libs input:checked')].map(i => i.value);
  if (!libs.length) return status('Pick at least one library.');
  $('run').disabled = true;
  status('Reading device info…');
  save({ libs, queue: [...libs], results: {}, errors: [], started: null, device: await deviceInfo() });
  next(load());
};

const params = new URLSearchParams(location.search), st = load(), lib = params.get('lib');
if (params.get('run') && st && lib === st.queue[0]) {
  $('run').disabled = true;
  if (st.started === lib) { // the page reloaded mid-run: the tab crashed or ran out of memory
    st.errors.push(`${lib}: page reloaded during the run (crash or out of memory?) at ${st.at ?? '?'}`);
    st.queue.shift(); st.started = null;
    if (lib === 'yunet') { // retry on the CPU to tell a WebGPU crash from running out of memory
      st.queue.unshift('yunet@wasm'); st.libs.splice(st.libs.indexOf('yunet') + 1, 0, 'yunet@wasm');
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
