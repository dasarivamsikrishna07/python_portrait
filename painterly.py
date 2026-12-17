"""Painterly engine: layered, error-driven brushstrokes that follow the flow of the picture.

The method follows Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes"
(SIGGRAPH 1998): paint coarse to fine, and let each finer brush touch only the places where the canvas
still differs from the photo. Detail then lands on edges and texture while flat areas stay calm.

On top of that:
  * stroke direction comes from a smoothed structure-tensor flow field, so strokes run along hair, ridges
    and shorelines instead of jittering pixel to pixel;
  * every stroke is laid down as a bundle of bristles with slightly different loads of paint;
  * a height map records how thick the paint is, and at the end it is lit like impasto, over a faint
    canvas weave, with a soft varnish highlight;
  * the canvas starts toned with a warm ground (an imprimatura), so any gap reads as underpainting;
  * the photo gets a painter's tonal push first (local contrast, a gentle S-curve, vibrance), except on skin;
  * faces (found with OpenCV's YuNet detector, any skin tone, tilted heads included) are painted like a
    portrait: skin in thin blended layers that follow its form, then the eyes, brows, nose and lips with
    brushes sized to the face. They stay brushstrokes, never a copy of the photo;
  * the paint fills the photo's rectangle exactly, so the edges are clean and straight.

Usage:
    p = Painterly(rgb_image)              # PIL image or HxWx3 uint8 array
    p.find_face()                         # optional: faces get their own brushwork
    vis = p.analyse()                     # flow field; returns a picture of it
    for L in p.layers():
        plan = p.plan(L)
        for x, y in plan["starts"]:
            p.stroke(x, y, plan)
    final = p.lit()                       # float HxWx3 in 0..1
"""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")

GROUND = np.array([0.43, 0.34, 0.26], np.float32)    # warm toned ground, like raw umber thinned out
LAYERS = (
    # name,         brush radius (at 800 px), error threshold, strokes per frame at 1x, max steps, paint thickness
    ("Block in",    15.0, 0.000, 4, 8, 0.30),
    ("Big shapes",   8.5, 0.080, 6, 10, 0.40),
    ("Form",         5.0, 0.075, 10, 10, 0.50),
    ("Detail",       2.9, 0.075, 16, 8, 0.60),
    ("Fine detail",  1.25, 0.0625, 24, 4, 0.65),
)
# the face's own layers: brush radius as a fraction of the face width, threshold, strokes per frame, max steps,
# thickness, where, and how opaque the paint is. Skin is built up in thin overlapping layers (threshold 0: the
# whole face gets a pass); the features get smaller brushes and shorter strokes.
FACE_LAYERS = (
    ("Skin",          1 / 28, 0.0,   10, 6, 0.32, "face", 0.55),
    ("Skin detail",   1 / 50, 0.0,   14, 5, 0.36, "face", 0.55),
    ("Features",      1 / 80, 0.02,  16, 4, 0.42, "feature", 0.80),
    ("Eyes and lips", 1 / 160, 0.02, 22, 3, 0.45, "feature", 0.90),
)
# where the picture has no edges, strokes take a painter's default direction: a diagonal cross-hatch
# behind a portrait, near-horizontal for skies and water in everything else
BACKGROUND_ANGLE = {"portrait": -0.62, "scene": -0.08}
REF_BLUR = 0.5        # each layer paints towards the photo blurred by this fraction of its brush radius
OPACITY = 0.94
CURVE = 0.6           # how strongly a stroke turns to follow the flow at each step (Hertzmann's fc)
LIGHT = np.array([-0.45, -0.60, 0.66], np.float32)  # light from the upper left
LIGHT /= np.linalg.norm(LIGHT)


class Painterly:
    def __init__(self, photo, pad=0, seed=11):
        self.src = np.ascontiguousarray(np.asarray(photo, dtype=np.float32)[..., :3] / 255.0)
        self.h, self.w = self.src.shape[:2]
        self.pad = pad
        self.k = max(self.h, self.w) / 800.0            # brush scale: the same look at any resolution
        self.rng = np.random.default_rng(seed)
        cv2.setRNGSeed(seed)
        H, W = self.h + 2 * pad, self.w + 2 * pad
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        period = max(3.0, 3.6 * self.k)
        weave = np.sin(xx * 2 * math.pi / period) * np.sin(yy * 2 * math.pi / period) * 0.6
        weave += noise((H, W), 0.35)
        self.weave = cv2.GaussianBlur(weave.astype(np.float32), (0, 0), 0.7)
        self.canvas = np.empty((H, W, 3), np.float32)
        self.canvas[:] = GROUND
        self.canvas *= (1 + 0.035 * self.weave)[..., None]
        self.height = np.zeros((H, W), np.float32)
        self.angle = self.strength = self.edge = None
        self.faces = []                                  # [(x, y, w, h, landmarks 5x2)]
        self.face = None                                 # the largest, as (x, y, w, h)
        self.face_mask = self.feature_mask = None
        self.face_width = 0.0
        self.eyes = None
        self.strokes = 0

    # ------------------------------------------------------------------ the subject
    def find_face(self):
        """Faces as soft masks: the face's oval, and its eyes and brows, nose and lips. Uses YuNet (a small
        CNN that copes with any skin tone and tilted heads); falls back to OpenCV's Haar cascade."""
        g8 = (np.clip(self.src, 0, 1) * 255).astype(np.uint8)
        faces = []
        if os.path.exists(YUNET) and hasattr(cv2, "FaceDetectorYN"):
            try:
                det = cv2.FaceDetectorYN.create(YUNET, "", (self.w, self.h), 0.6, 0.3, 50)
                _, found = det.detect(cv2.cvtColor(g8, cv2.COLOR_RGB2BGR))
                for f in (found if found is not None else []):
                    x, y, fw, fh = map(float, f[:4])
                    faces.append((x, y, fw, fh, np.asarray(f[4:14], np.float32).reshape(5, 2)))
            except cv2.error:
                faces = []
        if not faces and hasattr(cv2, "CascadeClassifier"):
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            m = min(self.h, self.w)
            for x, y, fw, fh in cascade.detectMultiScale(cv2.cvtColor(g8, cv2.COLOR_RGB2GRAY), 1.1, 5, minSize=(m // 8, m // 8)):
                # landmarks by proportion: right eye, left eye, nose tip, right and left mouth corners
                lm = np.array([[.32, .40], [.68, .40], [.5, .58], [.36, .76], [.64, .76]], np.float32) * [fw, fh] + [x, y]
                faces.append((float(x), float(y), float(fw), float(fh), lm))
        faces = [f for f in faces if f[2] > 24]
        if not faces:
            return None
        self.faces = faces
        big = max(faces, key=lambda f: f[2] * f[3])
        self.face = tuple(int(v) for v in big[:4])
        self.face_width = big[2]
        self.eyes = tuple(tuple(map(float, p)) for p in sorted(big[4][:2].tolist()))
        face, feat = np.zeros((self.h, self.w), np.float32), np.zeros((self.h, self.w), np.float32)
        for x, y, fw, fh, lm in faces:
            re, le, nose, rm, lmo = lm
            roll = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0]))   # head tilt from the eye line
            eye_c = (re + le) / 2
            mouth = (rm + lmo) / 2
            span = float(np.linalg.norm(le - re)) or fw * 0.36
            # the face oval: centred between the eyes and the mouth, about 2 eye-spans wide
            centre = eye_c + (mouth - eye_c) * 0.35
            cv2.ellipse(face, tuple(int(v) for v in np.round(centre)), (int(span * 1.05), int(span * 1.45)), roll, 0, 360, 1.0, -1)
            up = np.array([math.sin(math.radians(roll)), -math.cos(math.radians(roll))], np.float32)
            for e in (re, le):                           # each eye with its brow above it
                c = e + up * span * 0.12
                cv2.ellipse(feat, tuple(int(v) for v in np.round(c)), (int(span * 0.36), int(span * 0.26)), roll, 0, 360, 1.0, -1)
            nc = (eye_c + nose) / 2 + (nose - eye_c) * 0.15   # the nose, from the bridge to the nostrils
            nl = float(np.linalg.norm(nose - eye_c))
            cv2.ellipse(feat, tuple(int(v) for v in np.round(nc)), (int(span * 0.24), int(nl * 0.62 + 2)), roll, 0, 360, 1.0, -1)
            ml = float(np.linalg.norm(lmo - rm))
            cv2.ellipse(feat, tuple(int(v) for v in np.round(mouth)), (int(ml * 0.68 + 2), int(span * 0.2)), roll, 0, 360, 1.0, -1)
        fw = self.face_width
        self.face_mask = cv2.GaussianBlur(face, (0, 0), max(1.5, fw * 0.035))
        self.feature_mask = cv2.GaussianBlur(feat, (0, 0), max(1.0, fw * 0.02))
        return self.face

    def layers(self):
        """The layers this picture gets: the five general ones, then the face's own when there is a face."""
        out = []
        for i, (name, r0, thresh, per_frame, steps, thick) in enumerate(LAYERS):
            out.append(dict(name=name, R=max(1.2, r0 * self.k), thresh=thresh * (1.25 if i == len(LAYERS) - 1 else 1),
                            per_frame=per_frame, steps=steps, thick=thick, edges=i >= len(LAYERS) - 2, region=None,
                            alpha=OPACITY))
        if self.face_mask is not None:
            for name, frac, thresh, per_frame, steps, thick, region, alpha in FACE_LAYERS:
                out.append(dict(name=name, R=max(1.6 if region == "face" else 0.9, frac * self.face_width), thresh=thresh,
                                per_frame=per_frame, steps=steps, thick=thick, edges=False, region=region, alpha=alpha))
        return out

    # ------------------------------------------------------------------ analysis
    def analyse(self, background_angle=None):
        """Flow field from two structure tensors: a fine one for edges, a broad one for calm areas.
        Returns an RGB uint8 picture of it (hue = stroke direction, brightness = edge strength)."""
        self.src = enhance(self.src, self.k, self.face_mask)   # what the brush paints toward
        gray = cv2.cvtColor(self.src, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        def orient(sigma):
            jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
            jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
            jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
            spread = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
            coherence = spread / (jxx + jyy + 1e-6)
            # doubled-angle vector of the direction *along* the edge (perpendicular to the gradient)
            return -(jxx - jyy), -2 * jxy, coherence, jxx + jyy

        fx, fy, coh, energy = orient(max(1.0, 1.8 * self.k))
        bx, by, _, _ = orient(max(4.0, 11.0 * self.k))
        wgt = np.clip(coh * 1.6, 0, 1)
        nf = np.sqrt(fx * fx + fy * fy) + 1e-9
        nb = np.sqrt(bx * bx + by * by) + 1e-9
        vx = wgt * fx / nf + (1 - wgt) * bx / nb
        vy = wgt * fy / nf + (1 - wgt) * by / nb
        self.strength = np.sqrt(energy).astype(np.float32)
        rel = self.strength / (float(np.percentile(self.strength, 90)) + 1e-6)
        self.edge = np.clip(rel - 0.15, 0, 1).astype(np.float32)   # 0 in flat areas, 1 on strong outlines
        edge = np.clip((rel - 0.10) / 0.30, 0, 1) * np.clip(coh * 2.0, 0, 1)
        # calm areas take a painter's default direction with a slow wander; on skin, the broad form of the face
        wander = cv2.GaussianBlur(noise((self.h, self.w), 1.0), (0, 0), 30 * self.k)
        wander *= 0.45 / (wander.std() + 1e-6)
        if background_angle is None:
            background_angle = BACKGROUND_ANGLE["portrait" if self.faces else "scene"]
        base = 2 * (background_angle + wander)
        cx, cy = np.cos(base), np.sin(base)
        if self.face_mask is not None:
            f = np.clip(self.face_mask * 1.5, 0, 1)
            cx, cy = (1 - f) * cx + f * bx / nb, (1 - f) * cy + f * by / nb
        nc = np.sqrt(cx * cx + cy * cy) + 1e-9
        n = np.sqrt(vx * vx + vy * vy) + 1e-9
        vx = edge * vx / n + (1 - edge) * cx / nc
        vy = edge * vy / n + (1 - edge) * cy / nc
        self.angle = (0.5 * np.arctan2(vy, vx)).astype(np.float32)

        hue = ((self.angle % math.pi) / math.pi * 179).astype(np.uint8)
        top = float(np.percentile(self.strength, 98)) + 1e-6
        val = (np.clip(self.strength / top, 0, 1) ** 0.75 * 255).astype(np.uint8)
        hsv = np.dstack([hue, np.full_like(hue, 140), val])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # ------------------------------------------------------------------ painting
    def plan(self, L):
        """Where this layer's brush should start strokes: one per grid cell whose average error is too
        high, placed at the worst pixel in that cell, in random order."""
        R = L["R"]
        ref = cv2.GaussianBlur(self.src, (0, 0), max(0.5, R * REF_BLUR))
        p, h, w = self.pad, self.h, self.w
        diff = np.sqrt(((self.canvas[p:p + h, p:p + w] - ref) ** 2).sum(2))
        g = max(2, math.ceil(R))                         # one start per brush-sized cell, at any resolution
        hb, wb = -(-h // g), -(-w // g)                  # cells along the right and bottom edges count too

        def cells_of(a):
            a = np.pad(a, ((0, hb * g - h), (0, wb * g - w)), mode="edge")
            return a.reshape(hb, g, wb, g).transpose(0, 2, 1, 3).reshape(hb, wb, g * g)
        cells = cells_of(diff)
        mean, worst = cells.mean(2), cells.argmax(2)
        limit = np.full((hb, wb), L["thresh"], np.float32)
        if L["edges"] and self.edge is not None:
            limit *= 1 - 0.55 * cells_of(self.edge).mean(2)   # finest general brushes work harder along outlines
            if self.face_mask is not None:                    # ... but leave faces to the face layers
                limit[cells_of(self.face_mask).mean(2) > 0.55] = np.inf
        region = {"face": self.face_mask, "feature": self.feature_mask}.get(L["region"])
        if region is not None:
            limit[cells_of(region).mean(2) < 0.3] = np.inf
        ys, xs = np.nonzero(mean > limit)
        off = worst[ys, xs]
        px = np.minimum(xs * g + off % g, w - 1)
        py = np.minimum(ys * g + off // g, h - 1)
        order = self.rng.permutation(len(px))
        return dict(R=R, ref=ref, starts=list(zip(px[order].tolist(), py[order].tolist())), soft=L["region"] is not None,
                    steps=L["steps"], thick=L["thick"], alpha=L["alpha"])

    def stroke(self, x0, y0, plan):
        """Trace one curved stroke from (x0, y0) along the flow and lay it down. Returns its bounding box
        in canvas coordinates (x0, y0, x1, y1), or None."""
        h, w, p = self.h, self.w, self.pad
        R, ref, soft = plan["R"], plan["ref"], plan["soft"]
        canvas, angle = self.canvas, self.angle
        c = ref[y0, x0].astype(np.float32)
        # a little variation in value and temperature, like paint mixed by hand; mixed carefully on a face
        j = 0.006 if soft else 0.022 if R > 3 else 0.010
        c = np.clip(c * (1 + self.rng.normal(0, j)) + self.rng.normal(0, j / 3, 3), 0, 1).astype(np.float32)
        min_steps = 2 if R > 3 else 1
        pts = [(float(x0), float(y0))]
        x, y = float(x0), float(y0)
        pdx = pdy = 0.0
        for i in range(plan["steps"]):
            xi, yi = int(x), int(y)
            if i >= min_steps:
                # stop once the canvas here is already closer to the photo than this stroke's colour
                target = ref[yi, xi]
                if np.abs(target - canvas[p + yi, p + xi]).sum() < np.abs(target - c).sum():
                    break
            a = float(angle[yi, xi])
            dx, dy = math.cos(a), math.sin(a)
            if i == 0:
                if self.rng.random() < 0.5:
                    dx, dy = -dx, -dy
            else:
                if dx * pdx + dy * pdy < 0:
                    dx, dy = -dx, -dy
                dx, dy = CURVE * dx + (1 - CURVE) * pdx, CURVE * dy + (1 - CURVE) * pdy
                n = math.hypot(dx, dy) or 1.0
                dx, dy = dx / n, dy / n
            x, y = x + dx * R, y + dy * R
            if not (0 <= x < w and 0 <= y < h):
                break
            pts.append((x, y))
            pdx, pdy = dx, dy
        if len(pts) == 1:                                # a dab: give it a short body along the flow
            a = float(angle[y0, x0])
            pts.append((x0 + math.cos(a) * R * 0.8, y0 + math.sin(a) * R * 0.8))
        self.strokes += 1
        return self.render(np.asarray(pts, np.float32), c, R, plan["thick"], soft, plan["alpha"])

    def render(self, P, color, R, thickness=0.6, soft=False, opacity=OPACITY):
        p = self.pad
        H, W = self.height.shape
        P = P + p
        x0, y0 = max(0, int(P[:, 0].min() - R - 3)), max(0, int(P[:, 1].min() - R - 3))
        x1, y1 = min(W, int(P[:, 0].max() + R + 4)), min(H, int(P[:, 1].max() + R + 4))
        if x1 <= x0 or y1 <= y0:
            return None
        shape = (y1 - y0, x1 - x0)
        origin = np.array([x0, y0], np.float32)
        thick = max(1, int(round(2 * R)))
        mask = np.zeros(shape, np.float32)
        cv2.polylines(mask, [((P - origin) * 16).round().astype(np.int32).reshape(-1, 1, 2)],
                      False, 1.0, thick, cv2.LINE_AA, 4)
        spread = 0.35 if soft else 1.0                   # on skin the bristles barely show: blended paint

        if R < 3.0:
            # a brush this small has no visible bristle tracks: one stroke with its own load of paint
            v = float(self.rng.uniform(0.5, 1.0))
            alpha = mask * (opacity if soft else opacity * (0.8 + 0.2 * v))
            region = self.canvas[y0:y1, x0:x1]
            region += (color * (1 + spread * (0.1 * v - 0.05)) - region) * alpha[..., None]
            hg = self.height[y0:y1, x0:x1]
            hg += (thickness * (0.55 + 0.45 * v) - hg) * (mask * OPACITY * 0.85)
            return x0, y0, x1, y1

        # bristles: thin parallel tracks across the stroke width, each carrying a different load
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        nb = int(np.clip(R * 1.3, 3, 10))
        bt = max(1, int(round(2 * R / nb)) + 1)
        tex = np.zeros(shape, np.float32)
        for o, v in zip((np.arange(nb) + 0.5) / nb * 2 - 1, self.rng.uniform(0.5, 1.0, nb)):
            Q = (P + N * (o * R * 0.9) - origin) * 16
            cv2.polylines(tex, [Q.round().astype(np.int32).reshape(-1, 1, 2)], False, float(v), bt, cv2.LINE_AA, 4)
        bristle = np.where(tex > 0, tex, 0.7)

        alpha = mask * (opacity if soft else opacity * (0.8 + 0.2 * bristle))
        shade = 1 + spread * (0.1 * bristle - 0.05)      # bristle tracks a touch lighter or darker
        region = self.canvas[y0:y1, x0:x1]
        region += (color[None, None, :] * shade[..., None] - region) * alpha[..., None]
        hg = self.height[y0:y1, x0:x1]
        hg += (thickness * (0.55 + 0.45 * bristle) - hg) * (mask * OPACITY * 0.85)
        return x0, y0, x1, y1

    # ------------------------------------------------------------------ finish
    def lit(self, bump=1.35):
        """The canvas lit from the upper left: impasto ridges catch light and cast a little shade,
        the weave shows faintly, and a soft varnish sheen sits on the thickest paint."""
        p = self.pad
        fm = np.zeros(self.height.shape, np.float32)
        if self.face_mask is not None:
            fm[p:p + self.h, p:p + self.w] = self.face_mask
        hgt = cv2.GaussianBlur(self.height, (0, 0), 1.2 * max(1.0, self.k)) + 0.06 * self.weave
        # a light unsharp mask on the paint: crisp stroke edges, like fresh paint; gentler on skin
        amount = (0.3 - 0.24 * fm)[..., None]
        paint = np.clip(self.canvas + amount * (self.canvas - cv2.GaussianBlur(self.canvas, (0, 0), 0.8)), 0, 1)
        gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        b = bump * (1 - 0.6 * fm)                        # skin gets a gentler relief
        nx, ny = -gx * b, -gy * b
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        lx, ly, lz = LIGHT
        diffuse = (nx * lx + ny * ly + lz) * inv
        shade = 1.0 + (diffuse - float(diffuse.mean())) * 1.5   # relief, without darkening the picture overall
        hv = LIGHT + np.array([0, 0, 1], np.float32)
        hv /= np.linalg.norm(hv)
        spec = np.clip((nx * hv[0] + ny * hv[1] + hv[2]) * inv, 0, 1) ** 70 * 0.16
        out = paint * shade[..., None] + spec[..., None] * np.array([1.0, 0.97, 0.9], np.float32)
        out = np.clip(out, 0, 1) * np.array([1.01, 1.0, 0.98], np.float32)   # varnish: a touch of warmth
        return np.clip(out, 0, 1).astype(np.float32)


def enhance(src, k=1.0, face_mask=None):
    """A painter doesn't copy the photo's tones: local contrast ("clarity") from a wide blur, a gentle
    S-curve, and vibrance that lifts muted colours more than saturated ones. Skin is left alone: contrast
    there reads as age."""
    amt = 1.0 if face_mask is None else (1 - np.clip(face_mask * 1.4, 0, 1))
    L = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    wide = cv2.GaussianBlur(L, (0, 0), max(6.0, 22.0 * k))
    l = L + 0.16 * amt * (L - wide)
    l = np.clip(l + 0.25 * amt * l * (1 - l) * (2 * l - 1), 0, 1)
    c = src + (l - L)[..., None]
    mx, mn = c.max(2), c.min(2)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0)
    boost = (1 + 0.14 * amt * (1 - sat))[..., None]
    return np.ascontiguousarray(np.clip(l[..., None] + (c - l[..., None]) * boost, 0, 1).astype(np.float32))


def load_image(path):
    """Any photo as RGB, turned upright if the camera recorded a rotation."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def noise(shape, sigma):
    """Gaussian noise from OpenCV, which (unlike numpy's generator) lets other threads run meanwhile."""
    out = np.empty(shape, np.float32)
    cv2.randn(out, 0.0, sigma)
    return out


def to_uint8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
