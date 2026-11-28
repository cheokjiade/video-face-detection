// MediaPipe Tasks Vision 1.2.3 (Apache-2.0) face detector with the full-range BlazeFace model (Apache-2.0, 1 MB),
// on its GPU delegate (WebGL), or CPU (WASM) where that fails. Detection only: its 6 keypoints are too rough to align a
// face for a descriptor, so faces are matched by position alone (no veto, no re-find). Contract: see human.js.
import { FaceDetector, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs';
import { headAngle, selfCheck } from './face5.js';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite';
let fd, delegate, minConf;
const s = ms => (ms / 1000).toFixed(1) + ' s';

export default {
  name: 'MediaPipe',
  boxScale: 0.93, // MediaPipe's box is ~1.08x YuNet's tight box for the same face (median over the bake-off clips)
  thresholds: { detect: 0.5, veto: null, reid: null, same: null }, // detect: MediaPipe's default; no descriptor
  async load(onProgress) {
    selfCheck();
    const t0 = performance.now(), files = await FilesetResolver.forVisionTasks(WASM);
    const forced = new URLSearchParams(location.search).get('backend')?.toUpperCase(); // ?backend=cpu to compare
    for (delegate of forced ? [forced] : ['GPU', 'CPU']) try {
      fd = await FaceDetector.createFromOptions(files, { baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'IMAGE', minDetectionConfidence: minConf = 0.5 });
      break;
    } catch (e) { console.warn(`MediaPipe ${delegate} delegate failed: ${e.message}`); }
    if (!fd) throw new Error('MediaPipe: no delegate could load the model');
    const t1 = performance.now();
    onProgress('Warming up…');
    fd.detect(Object.assign(document.createElement('canvas'), { width: 320, height: 240 })); // compiles shaders now, not on the first scan
    return `MediaPipe Tasks Vision 1.2.3 (${delegate}) · model loaded in ${s(t1 - t0)} · warm-up ${s(performance.now() - t1)}`;
  },
  async detect(canvas, minScore) {
    if (minScore !== minConf) await fd.setOptions({ minDetectionConfidence: minConf = minScore });
    const W = canvas.width, H = canvas.height;
    return fd.detect(canvas).detections.map(d => { const b = d.boundingBox, k = d.keypoints.map(p => [p.x * W, p.y * H]);
      return { box: [b.originX, b.originY, b.width, b.height], score: d.categories[0].score, ...headAngle(k[0], k[1], k[2]) }; }); // eyes, nose tip
  },
  similarity: null,
  memory: () => 'n/a (MediaPipe reports no memory stats)',
  backend: () => delegate === 'GPU' ? 'GPU (WebGL)' : 'CPU (WASM)',
};
