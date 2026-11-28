// Shared by the YuNet adapters (yunet.js on onnxruntime-web, opencv.js on OpenCV.js) and MediaPipe (head angle only):
// YuNet output decoding, SFace alignment, and a head angle from eyes + nose. Ported from the library bake-off, where the
// decoding matched OpenCV's FaceDetectorYN and the alignment gave SFace descriptors 0.999 alike to FaceRecognizerSF's.

// YuNet decoding as OpenCV's FaceDetectorYN: per stride, score = sqrt(cls * obj), box and 5 landmarks (eyes, nose,
// mouth corners) relative to the grid cell. o: { cls_8, obj_8, bbox_8, kps_8, ... } as flat Float32Arrays;
// pw x ph is the padded input size (multiple of 32).
export function decodeYunet(o, pw, ph, minScore) {
  const dets = [];
  for (const s of [8, 16, 32]) {
    const cols = pw / s, rows = ph / s, cls = o['cls_' + s], obj = o['obj_' + s], bb = o['bbox_' + s], kp = o['kps_' + s];
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c, score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (score < minScore) continue;
      const cx = (c + bb[i * 4]) * s, cy = (r + bb[i * 4 + 1]) * s, w = Math.exp(bb[i * 4 + 2]) * s, h = Math.exp(bb[i * 4 + 3]) * s;
      const kps = []; for (let k = 0; k < 5; k++) kps.push([(kp[i * 10 + 2 * k] + c) * s, (kp[i * 10 + 2 * k + 1] + r) * s]);
      dets.push({ box: [cx - w / 2, cy - h / 2, w, h], score, landmarks5: kps });
    }
  }
  return nms(dets, 0.3); // FaceDetectorYN's default NMS threshold
}
export const YUNET_OUTPUTS = [8, 16, 32].flatMap(s => ['cls_', 'obj_', 'bbox_', 'kps_'].map(n => n + s));
export const pad32 = n => Math.ceil(n / 32) * 32; // YuNet's strides need the input to be a multiple of 32

const iou = (a, b) => { const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (a[2] * a[3] + b[2] * b[3] - i); };
function nms(dets, t) { const keep = [];
  for (const d of dets.sort((a, b) => b.score - a.score)) if (keep.every(k => iou(k.box, d.box) <= t)) keep.push(d);
  return keep; }

// Head angle from the eyes and nose tip, in degrees. Rotates into the eye line's frame, then: yaw from how far the nose
// sits sideways from the eye midpoint, pitch from how far below the eye line it sits compared with a frontal face
// (0.57 eye distances in the ArcFace template). Both scaled by 0.6 eye distances, roughly the nose tip's depth in front
// of the eyes, and asin'd. ponytail: a rough 2D proxy (no 3D head model, ignores face shape); a landmark mesh if it matters.
export function headAngle(eyeA, eyeB, nose) {
  const [l, r] = eyeA[0] < eyeB[0] ? [eyeA, eyeB] : [eyeB, eyeA];
  const ed = Math.hypot(r[0] - l[0], r[1] - l[1]), u = [(r[0] - l[0]) / ed, (r[1] - l[1]) / ed];
  const v = [nose[0] - (l[0] + r[0]) / 2, nose[1] - (l[1] + r[1]) / 2];
  const dx = (v[0] * u[0] + v[1] * u[1]) / ed, dy = (v[1] * u[0] - v[0] * u[1]) / ed;
  const deg = x => Math.asin(Math.max(-1, Math.min(1, x))) * 180 / Math.PI;
  return { yaw: deg(dx / 0.6), pitch: deg((dy - 0.57) / 0.6) };
}

// SFace input: the face warped (similarity transform, least squares over the 5 landmarks) onto the ArcFace 112x112
// template, as OpenCV's FaceRecognizerSF.alignCrop does. Returns the 112x112 canvas.
const TPL = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
function fit(src, dst) { // x -> [a -b; b a] x + t
  const n = src.length, ms = [0, 0], md = [0, 0];
  src.forEach((p, i) => { ms[0] += p[0] / n; ms[1] += p[1] / n; md[0] += dst[i][0] / n; md[1] += dst[i][1] / n; });
  let ss = 0, A = 0, B = 0;
  src.forEach((p, i) => { const x = p[0] - ms[0], y = p[1] - ms[1], X = dst[i][0] - md[0], Y = dst[i][1] - md[1];
    ss += x * x + y * y; A += x * X + y * Y; B += x * Y - y * X; });
  const a = A / ss, b = B / ss;
  return [a, b, md[0] - (a * ms[0] - b * ms[1]), md[1] - (b * ms[0] + a * ms[1])];
}
const alignCanvas = Object.assign(document.createElement('canvas'), { width: 112, height: 112 });
const actx = alignCanvas.getContext('2d', { willReadFrequently: true });
export function align112(source, kps) {
  const [le, re] = kps[0][0] < kps[1][0] ? [kps[0], kps[1]] : [kps[1], kps[0]]; // left/right by x, as the template
  const [lm, rm] = kps[3][0] < kps[4][0] ? [kps[3], kps[4]] : [kps[4], kps[3]];
  const [a, b, tx, ty] = fit([le, re, kps[2], lm, rm], TPL);
  actx.setTransform(1, 0, 0, 1, 0, 0); actx.fillStyle = '#000'; actx.fillRect(0, 0, 112, 112);
  actx.setTransform(a, b, -b, a, tx, ty); actx.drawImage(source, 0, 0);
  return alignCanvas;
}

export function selfCheck() {
  const h = headAngle(TPL[0], TPL[1], TPL[2]), side = headAngle(TPL[0], TPL[1], [TPL[2][0] + 20, TPL[2][1]]);
  console.assert(Math.abs(h.yaw) < 1 && Math.abs(h.pitch) < 1 && side.yaw > 60, 'headAngle: template is frontal, nose to the side is turned');
  const t = fit(TPL.map(([x, y]) => [x * 2 + 5, y * 2 - 3]), TPL);
  console.assert(Math.abs(t[0] - 0.5) < 1e-6 && Math.abs(t[1]) < 1e-6 && Math.abs(t[2] + 2.5) < 1e-6 && Math.abs(t[3] - 1.5) < 1e-6, 'align: recovers a scale + shift');
  const k = nms([{ box: [0, 0, 10, 10], score: 0.9 }, { box: [1, 1, 10, 10], score: 0.8 }, { box: [50, 0, 10, 10], score: 0.7 }], 0.3);
  console.assert(k.length === 2 && k[0].score === 0.9, 'nms keeps the best of overlapping boxes');
  const z = n => new Float32Array(n), o = {}; // one 32 x 32 input: a single confident cell at stride 32, all others 0
  for (const s of [8, 16, 32]) { const n = (32 / s) ** 2; Object.assign(o, { ['cls_' + s]: z(n), ['obj_' + s]: z(n), ['bbox_' + s]: z(n * 4), ['kps_' + s]: z(n * 10) }); }
  o.cls_32[0] = o.obj_32[0] = 0.81;
  const d = decodeYunet(o, 32, 32, 0.5);
  console.assert(d.length === 1 && Math.abs(d[0].score - 0.81) < 1e-6 && d[0].box.join() === '-16,-16,32,32', 'yunet decode: score = sqrt(cls*obj), box from the grid cell');
}
