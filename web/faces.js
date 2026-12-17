// Face finder: Google's MediaPipe Face Landmarker, run entirely in this browser tab (WebAssembly).
// The photo never leaves the device; only the library and the model are downloaded, once, then cached.
// It returns, for each face, its outline and the outlines of the eyes, brows, nose and lips, so the
// painter can keep its finest brush for them. It copes with tilted heads and with any skin tone.

const LIB = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
// landmarks along the nose: bridge, tip, nostrils (MediaPipe's 468-point face mesh)
const NOSE = [168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 49, 279, 64, 294];

let loading = null;

export function loadFaceFinder() {
  if (!loading) loading = (async () => {
    const vision = await import(/* webpackIgnore: true */ `${LIB}/vision_bundle.mjs`);
    const files = await vision.FilesetResolver.forVisionTasks(`${LIB}/wasm`);
    const finder = await vision.FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL, delegate: "CPU" },
      runningMode: "IMAGE", numFaces: 6, minFaceDetectionConfidence: 0.35, minFacePresenceConfidence: 0.35,
    });
    return { vision, finder };
  })();
  loading.catch(() => { loading = null; }); // a failed download can be retried with the next photo
  return loading;
}

// convex hull (monotone chain) of [x, y] points
function hull(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), q) <= 0) lower.pop(); lower.push(q); }
  for (const q of p.reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), q) <= 0) upper.pop(); upper.push(q); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

// grow a polygon about its centre, so a feature's mask includes the lashes and lip edges around it
function grow(poly, k) {
  const cx = poly.reduce((s, p) => s + p[0], 0) / poly.length, cy = poly.reduce((s, p) => s + p[1], 0) / poly.length;
  return poly.map(([x, y]) => [cx + (x - cx) * k, cy + (y - cy) * k]);
}

const indices = (connections) => [...new Set(connections.flatMap((c) => [c.start, c.end]))];

// Find the faces in a canvas. Resolves to [] when there are none; rejects if the finder can't load.
export async function findFaces(canvas) {
  const { vision, finder } = await loadFaceFinder();
  const FL = vision.FaceLandmarker, w = canvas.width, h = canvas.height;
  const groups = {
    oval: indices(FL.FACE_LANDMARKS_FACE_OVAL),
    leftEye: indices(FL.FACE_LANDMARKS_LEFT_EYE).concat(indices(FL.FACE_LANDMARKS_LEFT_IRIS || [])),
    rightEye: indices(FL.FACE_LANDMARKS_RIGHT_EYE).concat(indices(FL.FACE_LANDMARKS_RIGHT_IRIS || [])),
    leftBrow: indices(FL.FACE_LANDMARKS_LEFT_EYEBROW),
    rightBrow: indices(FL.FACE_LANDMARKS_RIGHT_EYEBROW),
    lips: indices(FL.FACE_LANDMARKS_LIPS),
  };
  const result = finder.detect(canvas);
  return (result.faceLandmarks || []).map((lm) => {
    const at = (ids) => ids.filter((i) => lm[i]).map((i) => [lm[i].x * w, lm[i].y * h]);
    const oval = hull(at(groups.oval));
    const xs = oval.map((p) => p[0]), ys = oval.map((p) => p[1]);
    const eyes = [hull(at(groups.leftEye)), hull(at(groups.rightEye))];
    return {
      width: Math.max(...xs) - Math.min(...xs),
      box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
      oval,
      eyes,
      features: [
        grow(eyes[0], 1.45), grow(eyes[1], 1.45),
        grow(hull(at(groups.leftBrow)), 1.2), grow(hull(at(groups.rightBrow)), 1.2),
        grow(hull(at(NOSE)), 1.1),
        grow(hull(at(groups.lips)), 1.2),
      ],
    };
  }).filter((f) => f.width > 24); // too small to paint differently
}
