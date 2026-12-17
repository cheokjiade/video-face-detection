// YuNet (face detector, 2023mar, MIT) + SFace (128-value descriptor, 2021dec, Apache-2.0) from the OpenCV model zoo,
// run on onnxruntime-web 1.31.1 (MIT): WebGPU, or WASM where WebGPU is missing or fails. Contract: see human.js.
// GitHub Pages can't send COOP/COEP headers, so the page isn't cross-origin isolated and WASM runs single-threaded.
import { decodeYunet, pad32, headAngle, align112, selfCheck } from './face5.js';
import { cosine } from '../tracker.js';

// ?ort=dev: Microsoft's last npm test build (12 Nov 2026), to retest the iPhone. 1.31.1 on WebGPU gets the tab killed there, probably
// WebKit using GBs to compile the asyncify wasm (microsoft/onnxruntime #26827); #33563, in 1.32+, cuts that. Testing only: drop this
// and pin the stable npm release once there is one.
const ORT = new URLSearchParams(location.search).get('ort') === 'dev'
  ? 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.33.0-dev.20261112-74f861c52/dist/'
  : 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const ort = await import(ORT + 'ort.webgpu.min.mjs');
ort.env.wasm.wasmPaths = ORT;
// yunet_dyn.onnx: the zoo's YuNet with the 640x640 input made H x W, so whole frames go in unscaled (models/README.md).
const YUNET = new URL('../../models/yunet_dyn.onnx', import.meta.url).href;
// sface_int8bq.onnx: the zoo's block-quantized SFace (int8 weights, fp32 maths; 10.7 MB instead of 39 MB), fixed to load in
// onnxruntime (models/README.md). Same separation and speed as fp32 here; the plain int8 model was 20-30x slower.
const SFACE = new URL('../../models/sface_int8bq.onnx', import.meta.url).href;
// Faces narrower than this get no descriptor (still tracked by position). In the station clips, strangers' faces of 16 px
// or more scored at most 0.40-0.6 alike, while smaller faces reached 0.65, as alike as the same person across frames; and
// each descriptor costs ~13-15 ms on WebGPU, so a crowd of small faces no longer slows every scan. 12 px was tried:
// fewer mixed-up cards in the street crossing (small faces), but more in the station clip and ~20 ms slower scans.
const MIN_DESC_W = 20;
// ?desc=off: YuNet alone, for comparison. SFace isn't loaded; cards are matched by position only (no veto, no re-find).
// ?desc=auto: SFace only for faces the tracker can't place safely by position (tracker.js unsure).
// ponytail: in auto, a best early/late crop taken from a skipped face has no descriptor, so pairSim is null for that card;
// describe the kept crops on demand if a consumer needs it.
const MODE = new URLSearchParams(location.search).get('desc'), DESC = MODE !== 'off', AUTO = MODE === 'auto';
let described = 0, describable = 0;

let det, rec, ep;
const s = ms => (ms / 1000).toFixed(1) + ' s';
async function session(url, eps) {
  for (const e of eps) try { return [await ort.InferenceSession.create(url, { executionProviders: [e], graphOptimizationLevel: 'all' }), e]; }
  catch (err) { console.warn(`onnxruntime ${e} failed for ${url.split('/').pop()}: ${err.message}`); }
  throw new Error('onnxruntime: no backend could load ' + url);
}
const forced = new URLSearchParams(location.search).get('backend'); // ?backend=wasm to compare

// Every ORT tensor created or returned is disposed once read (frees GPU buffers for WebGPU outputs).
async function run(sess, feeds) {
  const out = await sess.run(feeds), data = {};
  for (const [k, t] of Object.entries(out)) { data[k] = t.data; t.dispose(); }
  for (const t of Object.values(feeds)) t.dispose();
  return data;
}

function yunetInput(canvas) { // BGR float 0..255, NCHW, padded to a multiple of 32 (outside the canvas reads as 0)
  const pw = pad32(canvas.width), ph = pad32(canvas.height);
  const d = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, pw, ph).data, A = pw * ph, t = new Float32Array(3 * A);
  for (let i = 0; i < A; i++) { t[i] = d[i * 4 + 2]; t[A + i] = d[i * 4 + 1]; t[2 * A + i] = d[i * 4]; }
  return { input: new ort.Tensor('float32', t, [1, 3, ph, pw]), pw, ph };
}
function sfaceInput(canvas, kps) { // RGB float 0..255, NCHW 112 x 112
  const d = align112(canvas, kps).getContext('2d').getImageData(0, 0, 112, 112).data, A = 112 * 112, t = new Float32Array(3 * A);
  for (let i = 0; i < A; i++) { t[i] = d[i * 4]; t[A + i] = d[i * 4 + 1]; t[2 * A + i] = d[i * 4 + 2]; }
  return new ort.Tensor('float32', t, [1, 3, 112, 112]);
}

// ?maxside=N: shrink frames whose longer side exceeds N before YuNet (iOS WebGPU was killed on a 1280x1920 frame);
// boxes and landmarks are scaled back, so SFace still aligns from the full-resolution frame.
const MAX_SIDE = +new URLSearchParams(location.search).get('maxside') || Infinity;
let small;
async function detect(canvas, minScore, pick) {
  const k = Math.min(1, MAX_SIDE / Math.max(canvas.width, canvas.height));
  let src = canvas;
  if (k < 1) {
    small ??= document.createElement('canvas');
    small.width = Math.round(canvas.width * k); small.height = Math.round(canvas.height * k);
    small.getContext('2d', { willReadFrequently: true }).drawImage(canvas, 0, 0, small.width, small.height);
    src = small;
  }
  const { input, pw, ph } = yunetInput(src);
  const faces = decodeYunet(await run(det, { input }), pw, ph, minScore);
  if (k < 1) for (const f of faces) { f.box = f.box.map(v => v / k); f.landmarks5 = f.landmarks5.map(([x, y]) => [x / k, y / k]); }
  const want = AUTO && pick?.(faces); // no pick (callers without a tracker): describe every face
  for (const [i, f] of faces.entries()) {
    Object.assign(f, headAngle(...f.landmarks5.slice(0, 3)));
    if (!DESC || f.box[2] < MIN_DESC_W) continue;
    describable++;
    if (want && !want[i]) continue;
    f.embedding = (await run(rec, { data: sfaceInput(canvas, f.landmarks5) })).fc1; described++;
  }
  return faces;
}

export default {
  name: AUTO ? 'YuNet + SFace when unsure' : DESC ? 'YuNet + SFace' : 'YuNet only',
  boxScale: 1, // YuNet's box is the tight face box the tracker is tuned in
  // SFace (bake-off, station clips): same person across frames median ~0.7, strangers in one frame p99 0.44-0.48.
  // veto 0.3: a tracked face is refused only when clearly someone else. reid 0.6: a re-find must look like the same person.
  // same 0.8: above every stranger pair measured, so a re-find this close skips the runner-up margin.
  // detect 0.5: the bake-off's floor; at 0.2 YuNet returned ~14 boxes a scan on a one-person clip, mostly not faces.
  thresholds: DESC ? { detect: 0.5, veto: 0.3, reid: 0.6, same: 0.8 } : { detect: 0.5, veto: null, reid: null, same: null },
  async load(onProgress) {
    selfCheck();
    const t0 = performance.now(), eps = forced ? [forced] : ['webgpu', 'wasm'];
    [det, ep] = await session(YUNET, eps);
    if (DESC) { onProgress('Loading SFace (10 MB)…'); [rec] = await session(SFACE, [ep]); }
    const t1 = performance.now(), c = Object.assign(document.createElement('canvas'), { width: 320, height: 240 });
    onProgress('Warming up…');
    await detect(c, 0.99); // first run compiles shaders / allocates; do it now, not on the first camera scan
    if (DESC) await run(rec, { data: new ort.Tensor('float32', new Float32Array(3 * 112 * 112), [1, 3, 112, 112]) });
    return `onnxruntime-web ${ort.env.versions?.web ?? '1.31.1'} (${ep}) · models loaded in ${s(t1 - t0)} · warm-up ${s(performance.now() - t1)}`;
  },
  detect,
  similarity: DESC ? cosine : null, // as FaceRecognizerSF's FR_COSINE
  memory: () => 'n/a (onnxruntime-web reports no buffer stats)',
  backend: () => ep + (AUTO && describable ? ` (SFace ran on ${Math.round(100 * described / describable)}% of faces)` : '') + (MAX_SIDE < Infinity ? ` (frames capped to ${MAX_SIDE} px)` : '') + (ep === 'wasm' ? ` (${crossOriginIsolated ? 'multi-threaded' : 'single-threaded: page not cross-origin isolated'})` : ''),
};
