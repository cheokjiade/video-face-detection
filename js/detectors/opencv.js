// OpenCV.js 4.10 (Apache-2.0; the official build repackaged on npm as @techstark/opencv-js) running the same YuNet and
// SFace models as yunet.js through its dnn module, on the CPU in WASM (single-threaded: GitHub Pages can't make the
// page cross-origin isolated). Same decoding and alignment as yunet.js (face5.js). Contract: see human.js.
import { decodeYunet, YUNET_OUTPUTS, pad32, headAngle, align112, selfCheck } from './face5.js';
import { cosine } from '../tracker.js';

const OPENCV = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js';
const YUNET = new URL('../../models/yunet_dyn.onnx', import.meta.url).href;
// SFace int8 (9.9 MB) from the zoo's Hugging Face mirror (sends CORS headers; pinned to a commit). OpenCV has a native int8
// path for it; it can't read the block-quantized file yunet.js uses, and onnxruntime-web runs this one 20-30x slower.
const SFACE = 'https://huggingface.co/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec_int8.onnx';
const MIN_DESC_W = 20; // as yunet.js: smaller faces get no descriptor and are tracked by position only

let cv, det, rec;
const s = ms => (ms / 1000).toFixed(1) + ' s', MB = b => (b / 1048576).toFixed(0) + ' MB';
async function net(url, file) {
  const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
  cv.FS_createDataFile('/', file, bytes, true, false, false);
  try { return cv.readNetFromONNX(file); }
  catch (e) { throw typeof e === 'number' ? new Error(cv.exceptionFromPtr(e).msg) : e; } // OpenCV.js throws C++ exceptions as pointers
  finally { cv.FS_unlink('/' + file); } // the net holds its own copy; don't keep the file in the WASM heap too
}
// Every Mat / MatVector made here is deleted before returning: OpenCV.js memory is not garbage-collected.
function forward(n, blob, names) {
  n.setInput(blob);
  const outs = new cv.MatVector(), o = {};
  n.forward2(outs, names); // this build takes a plain JS array of output names
  names.forEach((k, i) => { const m = outs.get(i); o[k] = m.data32F.slice(); m.delete(); });
  outs.delete(); blob.delete();
  return o;
}
function blobOf(canvas, code, pw, ph) { // 0..255 float NCHW blob of the canvas, colour-converted, zero-padded to pw x ph
  const src = cv.imread(canvas), c3 = new cv.Mat(), pad = new cv.Mat();
  cv.cvtColor(src, c3, code);
  cv.copyMakeBorder(c3, pad, 0, ph - canvas.height, 0, pw - canvas.width, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
  const blob = cv.blobFromImage(pad, 1, new cv.Size(pw, ph), new cv.Scalar(0, 0, 0, 0), false, false);
  [src, c3, pad].forEach(m => m.delete());
  return blob;
}

async function detect(canvas, minScore) {
  const pw = pad32(canvas.width), ph = pad32(canvas.height);
  const faces = decodeYunet(forward(det, blobOf(canvas, cv.COLOR_RGBA2BGR, pw, ph), YUNET_OUTPUTS), pw, ph, minScore);
  for (const f of faces) {
    Object.assign(f, headAngle(...f.landmarks5.slice(0, 3)));
    if (f.box[2] >= MIN_DESC_W) f.embedding = forward(rec, blobOf(align112(canvas, f.landmarks5), cv.COLOR_RGBA2RGB, 112, 112), ['fc1']).fc1;
  }
  return faces;
}

export default {
  name: 'OpenCV.js',
  boxScale: 1, // YuNet, as yunet.js
  thresholds: { detect: 0.5, veto: 0.3, reid: 0.6, same: 0.8 }, // as yunet.js
  async load(onProgress) {
    selfCheck();
    const t0 = performance.now();
    await new Promise((ok, err) => document.head.append(Object.assign(document.createElement('script'), { src: OPENCV, onload: ok, onerror: () => err(new Error('could not load ' + OPENCV)) })));
    cv = window.cv instanceof Promise ? await window.cv : window.cv;
    if (!cv.Mat) await new Promise(ok => cv.onRuntimeInitialized = ok);
    onProgress('Loading YuNet and SFace (10 MB)…');
    [det, rec] = [await net(YUNET, 'yunet.onnx'), await net(SFACE, 'sface.onnx')];
    const t1 = performance.now();
    onProgress('Warming up…');
    await detect(Object.assign(document.createElement('canvas'), { width: 320, height: 240 }), 0.99);
    return `OpenCV.js ${cv.getBuildInformation?.().match(/General configuration for OpenCV ([\d.]+)/)?.[1] ?? '4.10'} · models loaded in ${s(t1 - t0)} · warm-up ${s(performance.now() - t1)}`;
  },
  detect,
  similarity: cosine,
  memory: () => `WASM heap ${MB((cv.HEAP8 ?? cv.wasmMemory?.buffer)?.byteLength ?? NaN)}`,
  backend: () => 'CPU (WASM, single-threaded)',
};
