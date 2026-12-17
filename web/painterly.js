// Painterly engine for the browser: the same method as painterly.py, in plain JavaScript.
//
// Paint coarse to fine (Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes",
// SIGGRAPH 98): each finer brush only touches places where the canvas still differs from the photo.
// Strokes follow a smoothed structure-tensor flow field, carry bristle texture, and the paint's thickness
// is kept in a height map that is lit like impasto at the end.
//
// Faces are painted the way a portrait painter works: skin in soft, blended strokes that follow its form
// (no extra contrast, little relief), then the eyes, brows, nose and lips with a small brush and short
// strokes, sized to the face rather than to the picture. They stay brushstrokes, never a copy of the photo.
// Everything runs on this device.

export const GROUND = [0.43, 0.34, 0.26]; // warm toned ground (imprimatura)

// name, brush radius at 800 px, error threshold, strokes per frame at 1x, max steps, paint thickness
export const LAYERS = [
  ["Block in",      15.0, 0.0,    4, 8, 0.30],
  ["Big shapes",     8.5, 0.08,   6, 10, 0.40],
  ["Form",           5.0, 0.075, 10, 10, 0.50],
  ["Detail",         2.9, 0.075, 16, 8, 0.60],
  ["Fine detail",    1.25, 0.0625, 24, 4, 0.65],
];
// face layers: brush radius as a fraction of the face's width, threshold, strokes per frame, max steps, thickness,
// where, and how opaque the paint is. Skin is built up in thin, overlapping layers that blend into each other
// (threshold 0: the whole face gets a pass, so no patch is left from the coarse brushes); the features get
// smaller brushes and shorter strokes, still visible as strokes.
export const FACE_LAYERS = [
  ["Skin",          1 / 28, 0.0,   10, 6, 0.32, "face", 0.55],
  ["Skin detail",   1 / 50, 0.0,   14, 5, 0.36, "face", 0.55],
  ["Features",      1 / 80, 0.02,  16, 4, 0.42, "feature", 0.8],
  ["Eyes and lips", 1 / 160, 0.02, 22, 3, 0.45, "feature", 0.9],
];
const REF_BLUR = 0.5;
const OPACITY = 0.94;
const CURVE = 0.6;
const LIGHT = norm3([-0.45, -0.6, 0.66]);
const ANGLE = { portrait: -0.62, scene: -0.08 }; // painter's default direction where there are no edges

function norm3(v) { const n = Math.hypot(...v); return v.map((x) => x / n); }
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

// small seeded random generator, so a photo paints the same way twice
function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- image helpers
function boxBlur(src, w, h, r, horizontal) {
  const out = new Float32Array(src.length);
  const inv = 1 / (2 * r + 1);
  const n = horizontal ? w : h, lines = horizontal ? h : w;
  const stride = horizontal ? 1 : w, step = horizontal ? w : 1;
  for (let l = 0; l < lines; l++) {
    const base = l * step;
    let acc = 0;
    for (let k = -r; k <= r; k++) acc += src[base + clamp(k, 0, n - 1) * stride];
    for (let i = 0; i < n; i++) {
      out[base + i * stride] = acc * inv;
      acc += src[base + clamp(i + r + 1, 0, n - 1) * stride] - src[base + clamp(i - r, 0, n - 1) * stride];
    }
  }
  return out;
}

// Gaussian blur approximated by three box blurs: linear time at any sigma
export function blur(src, w, h, sigma) {
  if (sigma < 0.35) return Float32Array.from(src);
  const ideal = Math.sqrt((12 * sigma * sigma) / 3 + 1);
  let wl = Math.floor(ideal); if (wl % 2 === 0) wl--;
  const m = Math.round((12 * sigma * sigma - 3 * wl * wl - 12 * wl - 9) / (-4 * wl - 4));
  let a = src;
  for (let i = 0; i < 3; i++) {
    const r = ((i < m ? wl : wl + 2) - 1) / 2;
    a = boxBlur(boxBlur(a, w, h, r, true), w, h, r, false);
  }
  return a;
}

function sobel(g, w, h) {
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1) * w, y1 = y * w, y2 = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1), x2 = Math.min(w - 1, x + 1);
      gx[y1 + x] = g[y0 + x2] - g[y0 + x0] + 2 * (g[y1 + x2] - g[y1 + x0]) + g[y2 + x2] - g[y2 + x0];
      gy[y1 + x] = g[y2 + x0] - g[y0 + x0] + 2 * (g[y2 + x] - g[y0 + x]) + g[y2 + x2] - g[y0 + x2];
    }
  }
  return [gx, gy];
}

function percentile(arr, p) {
  const n = Math.min(arr.length, 40000), s = new Float32Array(n), stride = arr.length / n;
  for (let i = 0; i < n; i++) s[i] = arr[Math.floor(i * stride)];
  s.sort();
  return s[Math.min(n - 1, Math.floor((p / 100) * n))];
}

function hsv(h, s, v) {
  const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  return [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
}

// Polygons filled into a soft 0..1 mask (anti-aliased by the canvas, then feathered)
function rasterise(polys, w, h, feather) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  for (const poly of polys) {
    ctx.beginPath();
    poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill();
  }
  const d = ctx.getImageData(0, 0, w, h).data, m = new Float32Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4 + 3] / 255;
  return blur(m, w, h, feather);
}

// ---------------------------------------------------------------- the painter
export class Painterly {
  // photoCanvas: the fitted photo. paint/height: canvases of the same size.
  constructor(photoCanvas, paintCanvas, heightCanvas, seed = 11) {
    this.w = photoCanvas.width; this.h = photoCanvas.height;
    this.k = Math.max(this.w, this.h) / 800;
    this.rand = mulberry32(seed);
    this.paint = paintCanvas.getContext("2d", { willReadFrequently: true });
    this.height = heightCanvas.getContext("2d", { willReadFrequently: true });
    const px = photoCanvas.getContext("2d").getImageData(0, 0, this.w, this.h).data;
    const n = this.w * this.h;
    this.src = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) this.src[c][i] = px[i * 4 + c] / 255;
    this.faces = [];
    this.faceMask = this.featureMask = null;
    this.strokes = 0;

    // the toned ground with a faint canvas weave
    const { w, h } = this, period = Math.max(3, 3.6 * this.k);
    const weave = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      weave[y * w + x] = Math.sin((x * 2 * Math.PI) / period) * Math.sin((y * 2 * Math.PI) / period) * 0.6 + this.gauss() * 0.35;
    this.weave = blur(weave, w, h, 0.7);
    const g = this.paint.createImageData(w, h);
    for (let i = 0; i < n; i++) {
      const m = 1 + 0.035 * this.weave[i];
      g.data[i * 4] = GROUND[0] * m * 255; g.data[i * 4 + 1] = GROUND[1] * m * 255;
      g.data[i * 4 + 2] = GROUND[2] * m * 255; g.data[i * 4 + 3] = 255;
    }
    this.paint.putImageData(g, 0, 0);
    this.height.fillStyle = "#000";
    this.height.fillRect(0, 0, w, h);
  }

  gauss() { // Box-Muller
    const u = 1 - this.rand(), v = this.rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Faces found in the photo: [{ width, oval: [[x,y],...], features: [[[x,y],...], ...] }] in pixels
  setFaces(faces) {
    this.faces = faces || [];
    if (!this.faces.length) return;
    const fw = Math.max(...this.faces.map((f) => f.width));
    this.faceWidth = fw;
    this.faceMask = rasterise(this.faces.map((f) => f.oval), this.w, this.h, Math.max(1.5, fw * 0.035));
    this.featureMask = rasterise(this.faces.flatMap((f) => f.features), this.w, this.h, Math.max(1, fw * 0.02));
  }

  // The layers this picture gets: the five general ones, then the face's own when there is a face
  layers() {
    const out = LAYERS.map(([name, r0, thresh, perFrame, steps, thick], i) => ({
      name, R: Math.max(1.2, r0 * this.k), thresh: thresh * (i === LAYERS.length - 1 ? 1.25 : 1), perFrame, steps, thick,
      edges: i >= LAYERS.length - 2, region: null }));
    if (this.faceMask) for (const [name, frac, thresh, perFrame, steps, thick, region, alpha] of FACE_LAYERS)
      out.push({ name, R: Math.max(region === "face" ? 1.6 : 0.9, frac * this.faceWidth), thresh, perFrame, steps, thick, edges: false, region, alpha });
    return out;
  }

  // A painter doesn't copy the photo's tones: they push the light and dark masses apart and warm up dull
  // colour (local contrast, a gentle S-curve, vibrance). Skin is left alone: contrast there reads as age.
  enhance() {
    const { w, h } = this, n = w * h, [r, g, b] = this.src, fm = this.faceMask;
    const L = new Float32Array(n);
    for (let i = 0; i < n; i++) L[i] = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
    const wide = blur(L, w, h, Math.max(6, 22 * this.k));
    for (let i = 0; i < n; i++) {
      const amt = fm ? 1 - clamp(fm[i] * 1.4, 0, 1) : 1;
      let l = L[i] + 0.16 * amt * (L[i] - wide[i]);                  // clarity
      l = clamp(l + 0.25 * amt * l * (1 - l) * (2 * l - 1), 0, 1);   // gentle S-curve
      const dl = l - L[i];
      const cr = r[i] + dl, cg = g[i] + dl, cb = b[i] + dl;
      const mx = Math.max(cr, cg, cb), mn = Math.min(cr, cg, cb);
      const sat = mx > 1e-4 ? (mx - mn) / mx : 0;
      const boost = 1 + 0.14 * amt * (1 - sat);                      // vibrance
      r[i] = clamp(l + (cr - l) * boost, 0, 1);
      g[i] = clamp(l + (cg - l) * boost, 0, 1);
      b[i] = clamp(l + (cb - l) * boost, 0, 1);
    }
  }

  // Flow field from two structure tensors. A generator: it yields between the heavy passes so the page
  // keeps drawing, and returns ImageData picturing the field (hue = direction).
  *analyse() {
    this.enhance();
    yield;
    const { w, h, k } = this, n = w * h, [r, g, b] = this.src, fm = this.faceMask;
    const gray = new Float32Array(n);
    for (let i = 0; i < n; i++) gray[i] = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
    const [gx, gy] = sobel(gray, w, h);
    const xx = new Float32Array(n), xy = new Float32Array(n), yy = new Float32Array(n);
    for (let i = 0; i < n; i++) { xx[i] = gx[i] * gx[i]; xy[i] = gx[i] * gy[i]; yy[i] = gy[i] * gy[i]; }
    yield;
    const fine = Math.max(1, 1.8 * k), broad = Math.max(4, 11 * k);
    const fxx = blur(xx, w, h, fine); yield;
    const fxy = blur(xy, w, h, fine); yield;
    const fyy = blur(yy, w, h, fine); yield;
    const bxx = blur(xx, w, h, broad); yield;
    const bxy = blur(xy, w, h, broad); yield;
    const byy = blur(yy, w, h, broad); yield;
    this.strength = new Float32Array(n);
    for (let i = 0; i < n; i++) this.strength[i] = Math.sqrt(Math.max(0, fxx[i] + fyy[i]));
    const p90 = percentile(this.strength, 90) + 1e-6, p98 = percentile(this.strength, 98) + 1e-6;
    this.edge = new Float32Array(n); // 0 in flat areas, 1 on the strongest outlines
    for (let i = 0; i < n; i++) this.edge[i] = clamp(this.strength[i] / p90 - 0.15, 0, 1);
    let wander = new Float32Array(n);
    for (let i = 0; i < n; i++) wander[i] = this.gauss();
    wander = blur(wander, w, h, 30 * k);
    yield;
    let sd = 0; for (let i = 0; i < n; i++) sd += wander[i] * wander[i];
    sd = Math.sqrt(sd / n) + 1e-9;
    const bg = ANGLE[this.faces.length ? "portrait" : "scene"];
    this.angle = new Float32Array(n);
    const vis = new ImageData(w, h);
    for (let i = 0; i < n; i++) {
      const d = fxx[i] - fyy[i], spread = Math.sqrt(d * d + 4 * fxy[i] * fxy[i]);
      const coh = spread / (fxx[i] + fyy[i] + 1e-6);
      const wgt = clamp(coh * 1.6, 0, 1);
      const fx = -d, fy = -2 * fxy[i], nf = Math.hypot(fx, fy) + 1e-9;
      const bx = -(bxx[i] - byy[i]), by = -2 * bxy[i], nb = Math.hypot(bx, by) + 1e-9;
      let vx = (wgt * fx) / nf + ((1 - wgt) * bx) / nb, vy = (wgt * fy) / nf + ((1 - wgt) * by) / nb;
      const edge = clamp((this.strength[i] / p90 - 0.1) / 0.3, 0, 1) * clamp(coh * 2, 0, 1);
      // where the picture is calm: a painter's default direction; on skin, the broad form of the face
      const base = 2 * (bg + (wander[i] * 0.45) / sd), f = fm ? clamp(fm[i] * 1.5, 0, 1) : 0;
      const cx = (1 - f) * Math.cos(base) + (f * bx) / nb, cy = (1 - f) * Math.sin(base) + (f * by) / nb;
      const nv = Math.hypot(vx, vy) + 1e-9, nc = Math.hypot(cx, cy) + 1e-9;
      vx = (edge * vx) / nv + ((1 - edge) * cx) / nc;
      vy = (edge * vy) / nv + ((1 - edge) * cy) / nc;
      const a = 0.5 * Math.atan2(vy, vx);
      this.angle[i] = a;
      const [cr, cg, cb] = hsv((((a % Math.PI) + Math.PI) % Math.PI) / Math.PI, 0.55,
        Math.pow(clamp(this.strength[i] / p98, 0, 1), 0.75));
      vis.data[i * 4] = cr * 255; vis.data[i * 4 + 1] = cg * 255; vis.data[i * 4 + 2] = cb * 255; vis.data[i * 4 + 3] = 255;
    }
    return vis;
  }

  // Where a layer's brush starts strokes: one per brush-sized cell that is still too far from the photo.
  // A generator like analyse(): yields between passes, returns the plan.
  *plan(L) {
    const { w, h } = this, n = w * h, R = L.R, fm = this.faceMask;
    const region = L.region === "face" ? fm : L.region === "feature" ? this.featureMask : null;
    const ref = [];
    for (const c of this.src) { ref.push(blur(c, w, h, Math.max(0.5, R * REF_BLUR))); yield; }
    const snap = this.paint.getImageData(0, 0, w, h).data;
    const diff = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const dr = snap[i * 4] / 255 - ref[0][i], dg = snap[i * 4 + 1] / 255 - ref[1][i], db = snap[i * 4 + 2] / 255 - ref[2][i];
      diff[i] = Math.sqrt(dr * dr + dg * dg + db * db);
    }
    // the two finest general brushes work harder along outlines (ridges, tree edges, shorelines) but leave
    // faces to the face layers, whose brushes are sized to the face
    const sharpen = L.edges ? 0.55 : 0, leaveFace = L.edges && fm;
    const g = Math.max(2, Math.ceil(R)), starts = [];
    for (let cy = 0; cy < h; cy += g) for (let cx = 0; cx < w; cx += g) { // edge cells included, even when partial
      const y1 = Math.min(h, cy + g), x1 = Math.min(w, cx + g);
      let sum = 0, esum = 0, msum = 0, fsum = 0, best = -1, bi = 0;
      for (let y = cy; y < y1; y++) for (let x = cx; x < x1; x++) {
        const i = y * w + x, d = diff[i];
        sum += d; esum += this.edge[i];
        if (region) msum += region[i];
        if (leaveFace) fsum += fm[i];
        if (d > best) { best = d; bi = i; }
      }
      const cnt = (y1 - cy) * (x1 - cx);
      if (region && msum / cnt < 0.3) continue;
      if (leaveFace && fsum / cnt > 0.55) continue;
      if (sum / cnt > L.thresh * (1 - sharpen * (esum / cnt))) starts.push(bi);
    }
    for (let i = starts.length - 1; i > 0; i--) { // shuffle
      const j = Math.floor(this.rand() * (i + 1)); [starts[i], starts[j]] = [starts[j], starts[i]];
    }
    return { R, ref, snap, starts, soft: !!L.region, steps: L.steps, thick: L.thick, alpha: L.alpha || OPACITY };
  }

  // Trace one curved stroke along the flow from pixel index i0 and lay it down
  stroke(i0, plan) {
    const { w, h } = this, { R, ref, snap, soft } = plan;
    const x0 = i0 % w, y0 = (i0 / w) | 0;
    // paint mixed by hand varies a little; on a face it is mixed more carefully
    const jit = soft ? 0.006 : R > 3 ? 0.022 : 0.01, m = 1 + this.gauss() * jit;
    const c = [0, 1, 2].map((ch) => clamp(ref[ch][i0] * m + this.gauss() * (jit / 3), 0, 1));
    const pts = [[x0, y0]];
    let x = x0, y = y0, pdx = 0, pdy = 0;
    const minSteps = R > 3 ? 2 : 1;
    for (let s = 0; s < plan.steps; s++) {
      const i = ((y | 0) * w + (x | 0));
      if (s >= minSteps) { // stop once the canvas here is already closer to the photo than this colour
        let dc = 0, ds = 0;
        for (let ch = 0; ch < 3; ch++) {
          dc += Math.abs(ref[ch][i] - snap[i * 4 + ch] / 255);
          ds += Math.abs(ref[ch][i] - c[ch]);
        }
        if (dc < ds) break;
      }
      let dx = Math.cos(this.angle[i]), dy = Math.sin(this.angle[i]);
      if (s === 0) { if (this.rand() < 0.5) { dx = -dx; dy = -dy; } }
      else {
        if (dx * pdx + dy * pdy < 0) { dx = -dx; dy = -dy; }
        dx = CURVE * dx + (1 - CURVE) * pdx; dy = CURVE * dy + (1 - CURVE) * pdy;
        const nn = Math.hypot(dx, dy) || 1; dx /= nn; dy /= nn;
      }
      x += dx * R; y += dy * R;
      if (x < 0 || y < 0 || x >= w || y >= h) break;
      pts.push([x, y]); pdx = dx; pdy = dy;
    }
    if (pts.length === 1) { const a = this.angle[i0]; pts.push([x0 + Math.cos(a) * R * 0.8, y0 + Math.sin(a) * R * 0.8]); }
    this.strokes++;
    this.render(pts, c, R, plan.thick, soft, plan.alpha);
  }

  path(ctx, pts, ox = 0, oy = 0) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0] + ox, pts[0][1] + oy);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0] + ox, pts[i][1] + oy);
  }

  render(pts, c, R, thickness, soft, alpha = OPACITY) {
    const P = this.paint, H = this.height, v = 0.5 + this.rand() * 0.5;
    const spread = soft ? 0.35 : 1; // on skin the bristles barely show: blended paint
    const rgb = (k) => `rgb(${(c[0] * k * 255) | 0},${(c[1] * k * 255) | 0},${(c[2] * k * 255) | 0})`;
    const grey = (t) => { const g = (clamp(t, 0, 1) * 255) | 0; return `rgb(${g},${g},${g})`; };
    for (const ctx of [P, H]) { ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.lineWidth = 2 * R; }
    // the body of the stroke
    P.globalAlpha = soft ? alpha : alpha * (0.8 + 0.2 * v); P.strokeStyle = rgb(1 + spread * (0.1 * v - 0.05));
    this.path(P, pts); P.stroke();
    H.globalAlpha = OPACITY * 0.85; H.strokeStyle = grey(thickness * (0.55 + 0.45 * v));
    this.path(H, pts); H.stroke();
    if (R >= 3) { // bristles: thin tracks across the width, each with its own load of paint
      const nb = clamp(Math.round(R * 1.3), 3, 10), bw = Math.max(1, (2 * R) / nb + 0.5);
      const a = pts[pts.length - 1], b = pts[0];
      let tx = a[0] - b[0], ty = a[1] - b[1]; const tn = Math.hypot(tx, ty) || 1; tx /= tn; ty /= tn;
      P.lineWidth = bw; H.lineWidth = bw;
      for (let j = 0; j < nb; j++) {
        const o = (((j + 0.5) / nb) * 2 - 1) * R * 0.9, bv = 0.5 + this.rand() * 0.5;
        P.globalAlpha = soft ? 0.25 * alpha : 0.45; P.strokeStyle = rgb(1 + spread * (0.16 * bv - 0.08));
        this.path(P, pts, -ty * o, tx * o); P.stroke();
        H.globalAlpha = 0.5; H.strokeStyle = grey(thickness * (0.55 + 0.45 * bv));
        this.path(H, pts, -ty * o, tx * o); H.stroke();
      }
    }
    P.globalAlpha = 1; H.globalAlpha = 1;
  }

  // The painting lit from the upper left: impasto relief, the weave, a soft varnish sheen
  *lit(bump = 1.35) {
    const W = this.w, Ht = this.h, n = W * Ht, fm = this.faceMask;
    const hd = this.height.getImageData(0, 0, W, Ht).data, cd = this.paint.getImageData(0, 0, W, Ht);
    let hgt = new Float32Array(n);
    for (let i = 0; i < n; i++) hgt[i] = hd[i * 4] / 255;
    hgt = blur(hgt, W, Ht, 1.2 * Math.max(1, this.k));
    yield;
    for (let i = 0; i < n; i++) hgt[i] += 0.06 * this.weave[i];
    const [gx, gy] = sobel(hgt, W, Ht);
    yield;
    // a light unsharp mask on the paint layer: crisp stroke edges, like fresh paint, without halos
    const c = cd.data, col = [0, 1, 2].map((ch) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = c[i * 4 + ch]; return a; });
    for (let ch = 0; ch < 3; ch++) {
      const soft = blur(col[ch], W, Ht, 0.8);
      for (let i = 0; i < n; i++) c[i * 4 + ch] = clamp(col[ch][i] + (fm ? 0.3 - 0.24 * fm[i] : 0.3) * (col[ch][i] - soft[i]), 0, 255);
      yield;
    }
    const [lx, ly, lz] = LIGHT, hv = norm3([lx, ly, lz + 1]);
    const out = new ImageData(W, Ht), o = out.data;
    // skin gets a gentler relief: thick ridges across a cheek read as blemishes
    const bumpAt = (i) => bump * (fm ? 1 - 0.6 * fm[i] : 1);
    // relief shading must not darken the picture overall: measure its average and take it back out
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const b = bumpAt(i), nx = (-gx[i] / 8) * b, ny = (-gy[i] / 8) * b, inv = 1 / Math.sqrt(nx * nx + ny * ny + 1);
      mean += (nx * lx + ny * ly + lz) * inv;
    }
    mean /= n;
    const tint = [1.01, 1.0, 0.98], sheen = [1.0, 0.97, 0.9];
    for (let i = 0; i < n; i++) {
      const b = bumpAt(i), nx = (-gx[i] / 8) * b, ny = (-gy[i] / 8) * b, inv = 1 / Math.sqrt(nx * nx + ny * ny + 1);
      const shade = 1 + ((nx * lx + ny * ly + lz) * inv - mean) * 1.5;
      const spec = Math.pow(clamp((nx * hv[0] + ny * hv[1] + hv[2]) * inv, 0, 1), 70) * 0.16;
      for (let ch = 0; ch < 3; ch++) o[i * 4 + ch] = clamp(((c[i * 4 + ch] / 255) * shade + spec * sheen[ch]) * tint[ch], 0, 1) * 255;
      o[i * 4 + 3] = 255;
    }
    return out;
  }
}
