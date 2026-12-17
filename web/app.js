// Oil Painting Studio (web): drop a photo, watch every stage of the painting live. Nothing is uploaded.
import { GROUND, LAYERS, Painterly } from "./painterly.js";
import { findFaces, loadFaceFinder } from "./faces.js";

const PAD = 0; // the painting fills the photo's rectangle exactly: clean, straight edges
const LONG_SIDE = 1280; // working resolution; Save PNG writes this size
const STAGES = ["Load photo", "Find the subject", "Read the flow", ...LAYERS.map((l) => l[0]), "Face and eyes", "Light and varnish"];
// what each stage is doing, in a sentence, shown under the stage name while it runs
const DESCRIBE = [
  "Fitting the photo onto a canvas toned with warm umber.",
  "Looking for faces, so eyes and lips can get the finest brush.",
  "Reading which way every edge runs. The strokes will follow it.",
  "Big masses of colour with a broad brush, like an underpainting.",
  "The main shapes and values, with a large brush.",
  "Turning the forms with mid-sized strokes.",
  "Smaller strokes, only where the painting still differs from the photo.",
  "Outlines and texture with the finest general brush.",
  "Soft, blended skin first, then the eyes, brows, nose and lips.",
  "Lighting the relief of the paint, then a thin varnish sheen.",
];
const SUBJECT = 1, FLOW = 2, PAINT = 3, FACE = PAINT + LAYERS.length, LIGHT = FACE + 1;
const GROUPS = [["Prepare", 0, PAINT], ["Paint", PAINT, LIGHT], ["Finish", LIGHT, STAGES.length]];
const $ = (id) => document.getElementById(id);
const els = {
  app: $("app"), head: $("head"), title: $("stageTitle"), sub: $("stageSub"), note: $("stageNote"), segments: $("segments"),
  viewport: $("viewport"), empty: $("empty"), art: $("artwork"), toast: $("toast"), toolbar: $("toolbar"), legend: $("legend"),
  photo: $("photoC"), flow: $("flowC"), paint: $("paintC"), lit: $("litC"), height: $("heightC"), mark: $("markC"),
  scan: $("scanline"), split: $("split"), tagL: $("tagLeft"), tagR: $("tagRight"),
  desc: $("stageDesc"), file: $("fileInfo"), timeline: $("timeline"), strokes: $("statStrokes"), time: $("statTime"),
  open: $("openBtn"), choose: $("chooseBtn"), sample: $("sampleBtn"), pause: $("pauseBtn"), restart: $("restartBtn"),
  save: $("saveBtn"), zoom: $("zoomBtn"), input: $("fileInput"),
  side: $("sideFrame"), sideC: $("sideC"), sideInner: $("sideInner"), artInner: $("artInner"), artTag: $("artTag"),
};

const S = { job: null, gen: null, stage: -1, progress: new Array(STAGES.length).fill(0), view: "side", speed: 2,
  paused: false, done: false, painted: false, started: 0, finished: 0, name: "", source: null, split: 50, zoomed: false,
  flowReady: false, scanRow: 0, layout: "", faces: null, subject: "", sublayer: "" };

// ---------------------------------------------------------------- timeline
function buildTimeline() {
  els.timeline.innerHTML = "";
  els.segments.innerHTML = "";
  for (const [name, a, b] of GROUPS) {
    const g = document.createElement("li"); g.className = "group"; g.textContent = name; els.timeline.append(g);
    for (let i = a; i < b; i++) {
      const li = document.createElement("li");
      li.className = "step"; li.dataset.i = i;
      li.innerHTML = `<span class="dot"></span><span class="name">${STAGES[i]}</span><span class="pct"></span><span class="bar" hidden></span>`;
      els.timeline.append(li);
    }
  }
  for (let i = 0; i < STAGES.length; i++) els.segments.append(document.createElement("i"));
}

function setStage(i) {
  if (S.stage >= 0 && S.stage < STAGES.length) S.progress[S.stage] = 1;
  S.stage = i;
}
const progress = (p) => { if (S.stage >= 0 && S.stage < STAGES.length) S.progress[S.stage] = Math.max(0, Math.min(1, p)); };
const overall = () => S.progress.reduce((a, b) => a + b, 0) / STAGES.length;

function renderProgress() {
  const steps = els.timeline.querySelectorAll(".step"), segs = els.segments.children;
  steps.forEach((li) => {
    const i = +li.dataset.i, st = !S.job ? "" : i < S.stage ? "done" : i === S.stage ? "active" : "";
    if (li.dataset.st !== st) { li.className = "step " + st; li.dataset.st = st; li.querySelector(".bar").hidden = st !== "active"; }
    if (st === "active") {
      li.style.setProperty("--p", S.progress[i]);
      li.querySelector(".bar").style.setProperty("--p", S.progress[i]);
      li.querySelector(".pct").textContent = S.paused ? "paused" : `${Math.round(S.progress[i] * 100)}%`;
    } else li.querySelector(".pct").textContent = "";
  });
  [...segs].forEach((s, i) => { s.className = i < S.stage ? "done" : ""; s.style.setProperty("--p", i < S.stage ? 1 : i === S.stage ? S.progress[i] : 0); });
  const t = elapsed();
  els.strokes.textContent = (S.job ? S.job.strokes : 0).toLocaleString("en-US");
  els.time.textContent = `${t.toFixed(1)} s`;
  if (S.done) {
    els.title.textContent = "Finished";
    els.sub.textContent = `${S.job.strokes.toLocaleString("en-US")} strokes in ${t.toFixed(1)} s`;
    els.note.textContent = "Z to look closer · S to save";
    els.desc.textContent = S.faces && S.faces.length ? "Finished. The face was painted with brushes sized to it; compare the two sides, or zoom in with Z."
      : "Finished. Compare the two sides, switch views below, or zoom in with Z.";
  } else if (S.stage >= 0) {
    els.title.textContent = STAGES[S.stage];
    els.sub.textContent = `Stage ${S.stage + 1} of ${STAGES.length}`;
    els.note.textContent = S.paused ? "Paused" : `${Math.round(overall() * 100)}%`;
    els.desc.textContent = S.stage === FACE && !(S.faces && S.faces.length) ? "No face in this picture, so nothing extra to paint here."
      : S.stage === FACE && S.sublayer ? `${S.sublayer}: ${DESCRIBE[FACE]}` : DESCRIBE[S.stage] || "";
  }
}
const elapsed = () => (!S.started ? 0 : ((S.finished || performance.now()) - S.started) / 1000);

// ---------------------------------------------------------------- views
const available = (v) => !!S.job && ({ side: true, photo: true, flow: S.flowReady, painting: S.stage >= PAINT, compare: S.painted })[v];

// Side by side: the photo on the left, the live stage on the right (blank canvas, flow, then the painting)
function activeView() {
  if (available(S.view)) return S.view;
  return "side";
}

function renderView() {
  const v = activeView(), side = v === "side";
  const right = side ? (S.stage === SUBJECT ? "subject" : S.stage === FLOW ? "flow" : S.stage < PAINT ? "canvas" : "painting") : v;
  const show = { photo: right === "photo" || right === "compare" || right === "subject", flow: right === "flow",
    paint: right === "painting" || right === "compare" || right === "canvas" };
  els.mark.classList.toggle("show", right === "subject" || (right === "photo" && S.stage === SUBJECT));
  els.artInner.classList.toggle("dim", right === "subject");
  if (S.layout !== (side ? "side" : "one")) { S.layout = side ? "side" : "one"; fitArtwork(); }
  els.side.hidden = !side;
  els.artTag.hidden = !side;
  els.artTag.textContent = right === "subject" ? S.subject || "Looking for faces" : right === "flow" ? "Flow"
    : right === "canvas" ? "Canvas" : S.done ? "Painting" : S.stage === FACE && S.sublayer ? `Painting the face · ${S.sublayer}` : "Painting live";
  els.photo.classList.toggle("show", show.photo);
  els.flow.classList.toggle("show", show.flow);
  els.paint.classList.toggle("show", show.paint);
  els.lit.classList.toggle("show", right === "painting" && S.stage === LIGHT && !S.painted);
  els.photo.style.zIndex = v === "compare" ? 3 : 0;
  els.photo.style.clipPath = v === "compare" ? `inset(0 0 0 ${S.split}%)` : "none";
  els.split.hidden = els.tagL.hidden = els.tagR.hidden = v !== "compare";
  els.split.style.left = `${S.split}%`;
  els.split.setAttribute("aria-valuenow", Math.round(S.split));
  els.scan.hidden = !(right === "flow" && S.stage === FLOW && S.scanRow < S.job.h);
  if (!els.scan.hidden) els.scan.style.top = `${((PAD + S.scanRow) / (S.job.h + 2 * PAD)) * 100}%`;
  els.legend.hidden = right !== "flow";
  for (const b of document.querySelectorAll("#views button")) {
    b.disabled = !available(b.dataset.view);
    b.setAttribute("aria-pressed", String(b.dataset.view === S.view));
  }
  for (const b of document.querySelectorAll("#speeds button")) b.setAttribute("aria-pressed", String(+b.dataset.speed === S.speed));
  els.zoom.hidden = !S.done;
  els.zoom.querySelector("span").textContent = S.zoomed ? "Zoom out" : "Zoom in";
  els.pause.disabled = !S.gen;
  els.pause.querySelector("span").textContent = S.paused ? "Resume" : "Pause";
  $("pauseIcon").innerHTML = S.paused ? '<path d="M8 5l11 7-11 7z" fill="currentColor"/>' : '<path d="M8 5v14M16 5v14"/>';
  els.restart.disabled = !S.job;
  els.save.disabled = !S.painted;
  els.save.classList.toggle("primary", S.painted);
  els.open.classList.toggle("primary", !S.painted);
}

function place(el, x, y, w, h) { Object.assign(el.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` }); }

// One picture centred, or two side by side; on a tall screen the pair stacks, whichever shows them larger
function fitArtwork() {
  if (!S.job) return;
  const W = S.job.w + 2 * PAD, H = S.job.h + 2 * PAD, gap = 16;
  const vw = els.viewport.clientWidth, vh = els.viewport.clientHeight;
  if (S.layout !== "side") {
    const s = Math.min(vw / W, vh / H);
    place(els.art, (vw - W * s) / 2, (vh - H * s) / 2, W * s, H * s);
    return;
  }
  const across = Math.min((vw - gap) / (2 * W), vh / H), stacked = Math.min(vw / W, (vh - gap) / (2 * H));
  const sideways = vw >= 700 || across >= stacked; // left and right, except on a phone
  const s = sideways ? across : stacked, w = W * s, h = H * s;
  if (sideways) {
    const x = (vw - 2 * w - gap) / 2, y = (vh - h) / 2;
    place(els.side, x, y, w, h); place(els.art, x + w + gap, y, w, h);
  } else {
    const x = (vw - w) / 2, y = (vh - 2 * h - gap) / 2;
    place(els.side, x, y, w, h); place(els.art, x, y + h + gap, w, h);
  }
}

let toastTimer = 0;
function say(text) {
  els.toast.textContent = text;
  els.toast.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove("on"), 3400);
}

// ---------------------------------------------------------------- loading
async function start(source, name) {
  let bmp;
  try {
    const blob = source instanceof Blob ? source : await (await fetch(source)).blob();
    bmp = await createImageBitmap(blob, { imageOrientation: "from-image" });
  } catch {
    say("That file isn't an image I can open. Try a JPG, PNG or WebP.");
    return;
  }
  const scale = Math.min(1, LONG_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * scale)), h = Math.max(1, Math.round(bmp.height * scale));
  const small = document.createElement("canvas");
  small.width = w; small.height = h;
  const sctx = small.getContext("2d", { willReadFrequently: true });
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(bmp, 0, 0, w, h);

  const W = w + 2 * PAD, H = h + 2 * PAD;
  for (const c of [els.photo, els.flow, els.paint, els.lit, els.height, els.sideC, els.mark]) { c.width = W; c.height = H; }
  loadFaceFinder().catch(() => {}); // starts downloading while the photo settles in
  const ground = `rgb(${GROUND.map((v) => Math.round(v * 255)).join(",")})`;
  for (const c of [els.photo, els.flow, els.sideC]) { const x = c.getContext("2d"); x.fillStyle = ground; x.fillRect(0, 0, W, H); }
  els.photo.getContext("2d").drawImage(small, PAD, PAD);
  els.sideC.getContext("2d").drawImage(small, PAD, PAD);

  Object.assign(S, { job: new Painterly(small, els.paint, els.height), small, faces: null, subject: "", stage: -1, progress: new Array(STAGES.length).fill(0),
    view: "side", layout: "", paused: false, done: false, painted: false, started: performance.now(), finished: 0, name, source,
    split: 50, zoomed: false, flowReady: false, scanRow: 0 });
  S.gen = pipeline();
  els.lit.style.opacity = 0;
  els.artInner.style.transform = els.sideInner.style.transform = "";
  els.empty.hidden = true; els.art.hidden = false; els.head.hidden = false; els.toolbar.hidden = false;
  els.file.textContent = `${name} · ${bmp.width}×${bmp.height}`;
  document.title = `${name} · Oil Painting Studio`;
  renderView();
  els.art.animate([{ transform: "scale(.94)", opacity: 0 }, { transform: "scale(1)", opacity: 1 }],
    { duration: 450, easing: "cubic-bezier(.2,1.4,.4,1)" });
}

function* pipeline() {
  const job = S.job;
  setStage(0);
  for (let i = 0; i < 40; i++) { progress(i / 39); yield; }

  // find the subject: faces get their own, finer brushwork
  setStage(SUBJECT);
  yield;
  let faces = null, failed = false;
  const asked = performance.now();
  findFaces(S.small).then((f) => { faces = f; }, (e) => { failed = true; console.warn("face finder:", e); });
  while (faces === null && !failed) {
    const t = performance.now() - asked;
    if (t > 30000) { failed = true; break; }
    progress(Math.min(0.85, t / 6000));
    yield;
  }
  faces = faces || [];
  job.setFaces(faces);
  S.faces = faces;
  window.__faces = faces.map((f) => Math.round(f.width));
  drawMarks(faces);
  S.subject = faces.length === 1 ? "Face found: eyes and lips get the finest brush"
    : faces.length > 1 ? `${faces.length} faces found: each gets the finest brush`
    : failed ? "Couldn't load the face finder: painting without it" : "No face here: every part gets the same care";
  for (let f = 0; f < 70; f++) { progress(0.85 + (0.15 * f) / 69); yield; }

  // the flow field, revealed row by row
  setStage(FLOW);
  yield; // let the stage name show before the analysis
  const vis = yield* job.analyse();
  S.flowReady = true;
  const fctx = els.flow.getContext("2d");
  for (let f = 1, done = 0; f <= 50; f++) {
    S.scanRow = Math.round(job.h * (1 - Math.pow(1 - f / 50, 3)));
    fctx.putImageData(vis, PAD, PAD, 0, done, job.w, S.scanRow - done);
    done = S.scanRow;
    progress(f / 50);
    yield;
  }

  // layer by layer, coarse to fine; then the face, with brushes sized to the face
  const layers = job.layers();
  for (let li = 0; li < LAYERS.length; li++) {
    setStage(PAINT + li);
    yield* paintLayer(layers[li], 0, 1);
  }
  setStage(FACE);
  const faceLayers = layers.slice(LAYERS.length);
  if (!faceLayers.length) for (let f = 0; f < 24; f++) { progress(f / 23); yield; }
  for (let fi = 0; fi < faceLayers.length; fi++) yield* paintLayer(faceLayers[fi], fi / faceLayers.length, 1 / faceLayers.length);

  // light and varnish: the relief catches the light
  setStage(LIGHT);
  yield;
  const lit = yield* job.lit();
  els.lit.getContext("2d").putImageData(lit, 0, 0);
  els.lit.style.opacity = 0;
  yield;
  els.lit.style.opacity = 1;
  for (let f = 1; f <= 55; f++) { progress(f / 55); yield; }
  els.paint.getContext("2d").putImageData(lit, 0, 0);
  setStage(STAGES.length);
  S.painted = S.done = true;
  S.finished = performance.now();
  say("Finished. Press S to save it.");
}

// one layer of strokes, a frame's budget at a time; progress runs from p0 over the span
function* paintLayer(L, p0, span) {
  S.sublayer = L.region ? L.name : "";
  const job = S.job, plan = yield* job.plan(L);
  let i = 0;
  while (i < plan.starts.length) {
    if (S.paused) { yield; continue; }
    const t0 = performance.now(), budget = Math.min(16, 8 + S.speed), n = L.perFrame * S.speed;
    for (let k = 0; k < n && i < plan.starts.length && performance.now() - t0 < budget; k++) job.stroke(plan.starts[i++], plan);
    progress(p0 + span * (i / plan.starts.length));
    yield;
  }
}

// the faces the painter found, outlined over the photo: face, eyes, brows, nose and lips
function drawMarks(faces) {
  const ctx = els.mark.getContext("2d"), k = Math.max(1, S.job.k);
  ctx.clearRect(0, 0, els.mark.width, els.mark.height);
  ctx.lineJoin = "round";
  const poly = (p) => { ctx.beginPath(); p.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); };
  for (const f of faces) {
    ctx.setLineDash([6 * k, 5 * k]); ctx.lineWidth = 2 * k; ctx.strokeStyle = "rgba(242,235,226,.85)";
    poly(f.oval); ctx.stroke();
    ctx.setLineDash([]); ctx.lineWidth = 2.2 * k; ctx.strokeStyle = "#f0ba74";
    for (const p of f.features) { poly(p); ctx.stroke(); }
    ctx.fillStyle = "rgba(240,186,116,.18)";
    for (const p of f.eyes) { poly(p); ctx.fill(); }
  }
}

function tick() {
  if (S.gen) {
    const holding = S.paused && S.stage < PAINT;
    if (!holding && S.gen.next().done) S.gen = null;
  }
  if (S.job) { renderProgress(); renderView(); }
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- actions
function openPicker() { els.input.value = ""; els.input.click(); }
function togglePause() { if (S.gen) { S.paused = !S.paused; say(S.paused ? "Paused. Press Space to carry on." : "Painting again"); } }
function restart() { if (S.source) start(S.source, S.name); }
function setView(v) { if (available(v)) S.view = v; }
function setSpeed(s) { S.speed = s; }
function toggleZoom() {
  if (!S.done) return;
  S.zoomed = !S.zoomed;
  // both pictures zoom together and follow the same point, so detail can be compared side by side
  els.artInner.style.transform = els.sideInner.style.transform = S.zoomed ? "scale(2.4)" : "";
}
function save() {
  if (!S.painted) { say("The painting can be saved once it's finished"); return; }
  els.paint.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${S.name.replace(/\.[^.]+$/, "")}_painted.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    say(`Saved ${a.download} (${els.paint.width}×${els.paint.height})`);
  }, "image/png");
}

els.open.onclick = els.choose.onclick = openPicker;
els.sample.onclick = () => start("sample.jpg", "sample.jpg");
els.input.onchange = () => { const f = els.input.files[0]; if (f) start(f, f.name); };
els.pause.onclick = togglePause;
els.restart.onclick = restart;
els.save.onclick = save;
els.zoom.onclick = toggleZoom;
document.querySelectorAll("#views button").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
document.querySelectorAll("#speeds button").forEach((b) => (b.onclick = () => setSpeed(+b.dataset.speed)));

// compare split and zoom both follow the pointer over either picture
for (const frame of [els.art, els.side]) frame.addEventListener("pointermove", (e) => {
  const r = frame.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * 100, y = ((e.clientY - r.top) / r.height) * 100;
  if (frame === els.art && activeView() === "compare") S.split = Math.max(0, Math.min(100, x));
  if (S.zoomed) els.artInner.style.transformOrigin = els.sideInner.style.transformOrigin = `${x}% ${y}%`;
});
els.split.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") { S.split = Math.max(0, Math.min(100, S.split + (e.key === "ArrowLeft" ? -5 : 5))); e.preventDefault(); }
});

// drag and drop anywhere in the window
let dragDepth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; els.app.classList.add("dragging"); });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; els.app.classList.remove("dragging"); } });
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; els.app.classList.remove("dragging");
  const f = e.dataTransfer.files[0];
  if (f) start(f, f.name);
});

addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase(); // Space always pauses here; Enter presses the focused button
  if (k === "o") openPicker();
  else if (k === " ") { e.preventDefault(); togglePause(); }
  else if (k === "r") restart();
  else if (k === "s") save();
  else if (k === "z") toggleZoom();
  else if ("12345".includes(k) && k) setView(["side", "painting", "photo", "flow", "compare"][+k - 1]);
  else if (k === "+" || k === "=") setSpeed([1, 2, 4, 8][Math.min(3, [1, 2, 4, 8].indexOf(S.speed) + 1)]);
  else if (k === "-") setSpeed([1, 2, 4, 8][Math.max(0, [1, 2, 4, 8].indexOf(S.speed) - 1)]);
});

addEventListener("keyup", (e) => { if (e.key === " ") e.preventDefault(); }, true);
new ResizeObserver(fitArtwork).observe(els.viewport);
buildTimeline();
renderProgress();
requestAnimationFrame(tick);
