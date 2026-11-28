// Human (@vladmandic/human 3.3.6, MIT): BlazeFace finds faces, FaceMesh aligns them (and gives the head angle),
// FaceRes turns each into a 1024-value descriptor.
// Adapter contract, shared by every library in js/detectors/ (index.html loads one with import()):
//   name, boxScale (tight face width = box width x boxScale), thresholds { detect, veto, reid, same }: the default
//   detector score floor, then for the descriptor the tracker veto, the re-find minimum and the score that re-finds
//   without a runner-up margin (null when there is no descriptor),
//   async load(onProgress) -> summary string, async detect(canvas, minScore) -> [{ box: [x, y, w, h], score,
//   embedding? (may be left out for small faces), landmarks5?, yaw?, pitch? (degrees) }],
//   similarity(a, b) -> 0..1, or null (no descriptor),
//   memory() -> string or null, backend() -> string.
import { Human } from 'https://cdn.jsdelivr.net/npm/@vladmandic/human@3.3.6/dist/human.esm.js';

const human = new Human({
  modelBasePath: 'https://cdn.jsdelivr.net/npm/@vladmandic/human@3.3.6/models/',
  backend: new URLSearchParams(location.search).get('backend') || '', // e.g. ?backend=webgl to compare; '' = Human picks
  cacheSensitivity: 0,          // default reuses old results when the frame barely changes: snapshots would lag reality
  filter: { enabled: false },
  face: {
    detector: { maxDetected: 50, minConfidence: 0.2, rotation: false }, // default maxDetected is 1; each face adds alignment + descriptor time
    mesh: { enabled: true },      // needed to align faces for the descriptor
    description: { enabled: true }, // FaceRes: the 1024-value face descriptor used for dedupe
    iris: { enabled: false }, emotion: { enabled: false }, antispoof: { enabled: false }, liveness: { enabled: false },
  },
  body: { enabled: false }, hand: { enabled: false }, object: { enabled: false },
  gesture: { enabled: false }, segmentation: { enabled: false },
});
window.human = human; // handy for poking at it from the browser console

const deg = r => r * 180 / Math.PI, MB = b => (b / 1048576).toFixed(1) + ' MB', s = ms => (ms / 1000).toFixed(1) + ' s';

export default {
  name: 'Human',
  // Human's box is about 2x wider than YuNet's tight box for the same face (median over the bake-off clips).
  boxScale: 0.5,
  // FaceRes: in a masked crowd the same person scored a median 0.91 across frames, different people reached 0.8 in 9% of pairs.
  // same 0.95: near-identical, so a re-find this close skips the runner-up margin.
  thresholds: { detect: 0.2, veto: 0.65, reid: 0.8, same: 0.95 },
  async load(onProgress) {
    const t0 = performance.now();
    await human.load();
    onProgress('Warming up GPU…');
    const t1 = performance.now();
    await human.warmup(); // first run of each model compiles GPU shaders; do it now, not on the first camera scan
    return `Human ${human.version} · models loaded in ${s(t1 - t0)} · GPU warm-up ${s(performance.now() - t1)}`;
  },
  async detect(canvas, minScore) {
    human.config.face.detector.minConfidence = minScore;
    const res = await human.detect(canvas);
    if (res.error) throw new Error(res.error);
    return res.face.filter(f => f.embedding?.length).map(f => ({ box: f.box, score: f.score, embedding: f.embedding,
      yaw: f.rotation ? deg(f.rotation.angle.yaw) : undefined, pitch: f.rotation ? deg(f.rotation.angle.pitch) : undefined }));
  },
  similarity: (a, b) => human.match.similarity(a, b),
  memory() { const m = human.tf.memory();
    return `TF.js ${MB(m.numBytes)} in ${m.numTensors} tensors${m.numBytesInGPU != null ? ` · GPU ${MB(m.numBytesInGPU)}` : ''}`; },
  backend: () => human.tf.getBackend(),
};
