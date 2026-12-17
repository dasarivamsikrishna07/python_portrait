"""Oil Painting Studio: drop a photo onto the window and watch it become an oil painting, stage by stage.
Portraits, landscapes, anything: faces get an extra-fine brush when one is found.

    python studio.py                         # opens an empty studio; drop a photo, press O, or try the sample
    python studio.py path/to/photo           # starts painting that photo straight away
    python studio.py --export photo [out]    # no window: paints at full size and saves photo_painted.png

Every stage is shown live: the photo landing, the flow field the strokes will follow, the subject being found,
each brush layer from broad block-in to fine detail, the light coming up on the relief, and the finished painting. A Compare view puts the photo and
the painting side by side under a split you move with the mouse.

The brushwork lives in painterly.py. PaintJob below runs it a few milliseconds at a time, so the
window stays responsive, and Studio is the window around it.
"""
import colorsys
import math
import os
import random
import sys
import threading
import time

import cv2
import numpy as np
import pygame
from PIL import Image

from painterly import GROUND, LAYERS, Painterly, load_image, to_uint8

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "web", "sample.jpg")     # the same sample the web version offers

# ---------------------------------------------------------------- design tokens
# One warm grey family, one accent. The accent is only spent on the primary action, the current
# selection and progress. Shapes: panels 18, buttons 10, selectors and chips are full pills.
BG = (16, 13, 12)
PANEL = (29, 24, 22)
RAISED = (40, 34, 31)
HOVER = (53, 46, 42)
LINE = (62, 54, 48)
TEXT = (242, 235, 226)
SOFT = (206, 195, 182)
MUTED = (160, 148, 136)
DISABLED = (112, 103, 95)
ACCENT = (226, 166, 90)            # warm ochre, like the ground of an underpainting
ACCENT_HI = (240, 186, 116)
ON_ACCENT = (30, 20, 11)
GROUND_RGB = tuple(int(v * 255) for v in GROUND)   # the toned canvas the strokes go onto
R_PANEL, R_BUTTON = 18, 10

MARGIN = 20
PAD = 0                            # the painting fills the photo's rectangle exactly: clean, straight edges
SIDE_GAP = 16
HEADER_H, TOOLBAR_H = 70, 74
ZOOM_TO = 2.15
SPEEDS = (1, 2, 4, 8)
EXPORT_LONG_SIDE = 1600
STAGE_NAMES = ("Load photo", "Find the subject", "Read the flow") + tuple(l[0] for l in LAYERS) + \
              ("Face and eyes", "Light and varnish")
FACE_STAGE = 3 + len(LAYERS)
STAGE_GROUPS = (("Prepare", 0, 3), ("Paint", 3, FACE_STAGE + 1), ("Finish", FACE_STAGE + 1, len(STAGE_NAMES)))
VIEWS = (("side", "Side by side"), ("painting", "Painting"), ("photo", "Photo"), ("edges", "Flow"), ("compare", "Compare"))


# ---------------------------------------------------------------- small helpers
def font(size, weight="regular", serif=False):
    if serif:
        names = [("georgia", True), ("cambria", True), ("timesnewroman", True)]
    elif weight == "semibold":
        names = [("segoeuisemibold", False), ("segoeui", True), ("arial", True)]
    else:
        names = [("segoeui", weight == "bold"), ("helveticaneue", weight == "bold"), ("arial", weight == "bold")]
    for name, bold in names:
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size + 6)


def ease_out_back(t):
    c = 1.4
    t -= 1
    return 1 + (c + 1) * t ** 3 + c * t ** 2


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def pil_to_surface(img):
    return pygame.image.frombuffer(img.tobytes(), img.size, "RGB").copy()


def rounded(surf, color, rect, r=R_BUTTON, width=0):
    pygame.draw.rect(surf, color, rect, width, border_radius=int(r))


def draw_check(surf, color, center, size=6, width=2):
    x, y = center
    pygame.draw.lines(surf, color, False,
                      [(x - size, y), (x - size * 0.3, y + size * 0.7), (x + size, y - size * 0.75)], width)


def draw_icon(surf, name, center, color, s=9, w=2):
    """Line icons drawn in code: one family, one stroke weight."""
    x, y = center
    if name == "image":
        r = pygame.Rect(0, 0, int(2.2 * s), int(1.7 * s))
        r.center = (x, y)
        pygame.draw.rect(surf, color, r, w, border_radius=max(2, s // 4))
        pygame.draw.lines(surf, color, False, [(r.x + w + 1, r.bottom - w - 2), (r.x + r.w * 0.38, r.y + r.h * 0.45),
                                               (r.x + r.w * 0.58, r.y + r.h * 0.68), (r.x + r.w * 0.72, r.y + r.h * 0.55),
                                               (r.right - w - 1, r.bottom - w - 2)], w)
        pygame.draw.circle(surf, color, (r.x + r.w * 0.72, r.y + r.h * 0.3), max(2, s // 5))
    elif name == "pause":
        bw, bh = max(3, s * 0.42), s * 1.6
        rounded(surf, color, (x - s * 0.6, y - bh / 2, bw, bh), 1)
        rounded(surf, color, (x + s * 0.6 - bw, y - bh / 2, bw, bh), 1)
    elif name == "play":
        pygame.draw.polygon(surf, color, [(x - s * 0.55, y - s * 0.8), (x - s * 0.55, y + s * 0.8), (x + s * 0.8, y)])
    elif name == "restart":
        rr = pygame.Rect(0, 0, 2 * s, 2 * s)
        rr.center = (x, y)
        pygame.draw.arc(surf, color, rr, math.radians(50), math.radians(340), w)
        a = math.radians(50)
        ax, ay = x + s * math.cos(a), y - s * math.sin(a)
        dx, dy = math.sin(a), math.cos(a)                      # clockwise tangent, screen coordinates
        nx, ny = -dy, dx
        pygame.draw.polygon(surf, color, [(ax + dx * 4.5, ay + dy * 4.5), (ax - dx * 2 + nx * 4.5, ay - dy * 2 + ny * 4.5),
                                          (ax - dx * 2 - nx * 4.5, ay - dy * 2 - ny * 4.5)])
    elif name == "save":
        pygame.draw.line(surf, color, (x, y - s), (x, y + s * 0.25), w)
        pygame.draw.polygon(surf, color, [(x - s * 0.55, y - s * 0.12), (x + s * 0.55, y - s * 0.12), (x, y + s * 0.5)])
        pygame.draw.lines(surf, color, False, [(x - s, y + s * 0.35), (x - s, y + s), (x + s, y + s), (x + s, y + s * 0.35)], w)
    elif name == "zoom":
        pygame.draw.circle(surf, color, (x - s * 0.2, y - s * 0.2), s * 0.72, w)
        pygame.draw.line(surf, color, (x + s * 0.32, y + s * 0.32), (x + s * 0.95, y + s * 0.95), w + 1)
    elif name == "brush":
        pygame.draw.line(surf, color, (x + s * 0.95, y - s * 0.95), (x - s * 0.1, y + s * 0.1), w + 1)
        pygame.draw.circle(surf, color, (x - s * 0.45, y + s * 0.45), s * 0.5)


def make_spotlight(size):
    """A soft warm pool of light, like a lamp over an easel; built small and scaled up so it is smooth."""
    w, h = max(1, size[0]), max(1, size[1])
    small = pygame.Surface((64, 44), pygame.SRCALPHA)
    for yy in range(44):
        for xx in range(64):
            d = math.hypot((xx - 32) / 34, (yy - 19) / 26)
            small.set_at((xx, yy), (255, 226, 190, int(30 * max(0.0, 1 - d) ** 1.6)))
    return pygame.transform.smoothscale(small, (w, h))


def make_shadow(size, spread=34):
    """A blurred drop shadow for a picture of `size`, made by scaling a tiny rectangle up."""
    w, h = size
    W, H = w + 2 * spread, h + 2 * spread
    k = 8
    tiny = pygame.Surface((max(2, W // k), max(2, H // k)), pygame.SRCALPHA)
    pygame.draw.rect(tiny, (0, 0, 0, 150), (spread // k, spread // k, max(1, w // k), max(1, h // k)))
    return pygame.transform.smoothscale(tiny, (W, H))


# ---------------------------------------------------------------- the painting job
class PaintJob:
    """Turns one photo into a painting as a generator: each next() does a few milliseconds of work,
    so a window can draw every step in between. With visual=False it skips the on-screen extras
    (pauses and reveals) and is used for full-size saving and --export."""

    def __init__(self, img, fit, visual=True):
        self.src_img, self.fit, self.visual = img, fit, visual
        self.stages = [[n, "pending", 0.0] for n in STAGE_NAMES]
        self.stage = -1
        self.strokes = 0
        self.speed = 1
        self.paused = False
        self.photo = self.photo_surf = self.edge_surf = self.painting = self.eyes = None
        self.engine = None
        self.scan_row = 0
        self.painted = False

    def set_stage(self, i):
        if 0 <= self.stage < len(self.stages):
            self.stages[self.stage][1], self.stages[self.stage][2] = "done", 1.0
        self.stage = i
        if i < len(self.stages):
            self.stages[i][1] = "active"

    def progress(self, p):
        if 0 <= self.stage < len(self.stages):
            self.stages[self.stage][2] = max(0.0, min(1.0, p))

    def overall(self):
        done = sum(1 for s in self.stages if s[1] == "done")
        cur = self.stages[self.stage][2] if 0 <= self.stage < len(self.stages) else 0.0
        return min(1.0, (done + cur) / len(self.stages))

    def sync(self, img, box=None):
        """Copy (part of) a float canvas into the painting surface."""
        x0, y0, x1, y1 = box or (0, 0, img.shape[1], img.shape[0])
        part = np.ascontiguousarray(to_uint8(img[y0:y1, x0:x1]))
        self.painting.blit(pygame.image.frombuffer(part.tobytes(), (x1 - x0, y1 - y0), "RGB"), (x0, y0))

    def run(self, budget=0.010):
        img = self.src_img
        # 1. load and fit the photo
        self.set_stage(0)
        cw, ch = self.fit
        scale = min(cw / img.width, ch / img.height)
        if not self.visual:
            scale = min(1.0, scale)                      # never upscale a photo for export
        self.photo = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                                Image.Resampling.LANCZOS)
        w, h = self.photo.size
        self.photo_surf = pil_to_surface(self.photo)
        eng = self.engine = Painterly(self.photo, PAD)
        if self.visual:
            for i in range(40):                          # let the photo land before analysing it
                self.progress(i / 39)
                yield

        # 2. the subject: a face (and its eyes) gets the finest brush; anything else is painted evenly
        self.set_stage(1)
        eng.find_face()
        self.eyes = eng.eyes
        if self.visual:
            for i in range(55):
                self.progress(i / 54)
                yield

        # 3. the flow field the strokes will follow, revealed row by row
        self.set_stage(2)
        flow = eng.analyse()
        if self.visual:
            full = pygame.image.frombuffer(np.ascontiguousarray(flow).tobytes(), (w, h), "RGB")
            frames = 50
            for i in range(1, frames + 1):
                self.scan_row = int(h * ease_out_cubic(i / frames))
                surf = pygame.Surface((w, h))
                surf.blit(full, (0, 0), (0, 0, w, self.scan_row))
                self.edge_surf = surf
                self.progress(i / frames)
                yield
            self.edge_surf = full

        # 4. paint, layer by layer, coarse to fine
        if self.visual:
            self.painting = pygame.Surface(eng.canvas.shape[1::-1])
            self.sync(eng.canvas)
        layers = eng.layers()
        for li in range(len(LAYERS)):
            self.set_stage(3 + li)
            yield from self.paint_layer(layers[li], budget, 0.0, 1.0)
        # 5. the face, with brushes sized to the face: blended skin, then eyes, brows, nose and lips
        self.set_stage(FACE_STAGE)
        face_layers = layers[len(LAYERS):]
        if not face_layers and self.visual:
            for f in range(24):
                self.progress(f / 23)
                yield
        for fi, L in enumerate(face_layers):
            yield from self.paint_layer(L, budget, fi / len(face_layers), 1 / len(face_layers))

        # 6. light and varnish: the paint's relief catches the light
        self.set_stage(FACE_STAGE + 1)
        lit = eng.lit()
        if self.visual:
            base, frames = eng.canvas.copy(), 45
            for f in range(1, frames + 1):
                t = ease_out_cubic(f / frames)
                self.sync(base + (lit - base) * t)
                self.progress(f / frames)
                yield
        eng.canvas = lit
        if self.visual:
            self.sync(lit)
        self.painted = True

    def paint_layer(self, L, budget, p0, span):
        """One layer of strokes, a frame's budget at a time; progress runs from p0 over span."""
        eng = self.engine
        plan = eng.plan(L)
        starts = plan["starts"]
        total, i = max(1, len(starts)), 0
        while i < len(starts):
            if self.paused:
                yield
                continue
            t0 = time.perf_counter()
            n = L["per_frame"] * self.speed if self.visual else 1 << 30
            box = None
            for _ in range(n):
                # speed raises the stroke count, but one step never spends more than `budget` painting
                if i >= len(starts) or time.perf_counter() - t0 > getattr(self, "budget", budget):
                    break
                x, y = starts[i]
                i += 1
                b = eng.stroke(x, y, plan)
                if b and self.visual:
                    box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
            self.strokes = eng.strokes
            if box:
                self.sync(eng.canvas, box)
            self.progress(p0 + span * i / total)
            yield

    def write_png(self, path):
        """Save the finished painting. OpenCV encodes without holding the GIL, and tofile copes with
        any characters in the path."""
        bgr = cv2.cvtColor(to_uint8(self.engine.canvas), cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode(".png", bgr)
        if not ok:
            raise IOError("PNG encoding failed")
        data.tofile(path)
        return bgr.shape[1], bgr.shape[0]

# ---------------------------------------------------------------- widgets
class Button:
    def __init__(self, label, action, key="", icon=None, group=None, value=None):
        self.label, self.action, self.key, self.icon = label, action, key, icon
        self.group, self.value = group, value
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.pop = 1.0          # eased press feedback, rests at 1.0
        self.hover = 0.0        # eased hover, 0..1 over ~150 ms
        self.enabled = True
        self.visible = False    # set each frame by whoever draws it

    def usable(self):
        return self.visible and self.enabled

    def press(self):
        if self.usable():
            self.pop = 0.0
            self.action()


# ---------------------------------------------------------------- the studio
class Studio:
    def __init__(self, first_photo=None):
        pygame.init()
        pygame.display.set_caption("Oil Painting Studio")
        info = pygame.display.Info()
        w = min(1480, max(1000, info.current_w - 120)) if info.current_w > 0 else 1400
        h = min(920, max(680, info.current_h - 140)) if info.current_h > 0 else 860
        self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        pygame.display.set_icon(self.make_window_icon())
        self.clock = pygame.time.Clock()
        self.f_title = font(27, serif=True)
        self.f_display = font(30, "semibold")
        self.f_head = font(22, "semibold")
        self.f_stat = font(22, "semibold")
        self.f_body = font(18)
        self.f_semi = font(18, "semibold")
        self.f_small = font(16)
        self.f_label = font(14, "semibold")
        self.f_key = font(13, "semibold")

        self.view = "side"
        self.speed = 2
        self.paused = False
        self.toast = None                   # (text, started_at)
        self.focus = -1                     # keyboard focus index into self.buttons
        self.cursor_kind = None
        self.save_job = self.save_task = None
        self.save_target = None
        self._shadow = (None, None)
        self.spot = None
        self.reset_state()

        self.buttons = [Button(label, (lambda v=v: self.set_view(v)), str(i + 1), group="view", value=v)
                        for i, (v, label) in enumerate(VIEWS)]
        self.buttons += [Button(f"{s}\u00d7", (lambda s=s: self.set_speed(s)), group="speed", value=s) for s in SPEEDS]
        self.b_open = Button("Open photo", self.open_dialog, "O", "image")
        self.b_pause = Button("Pause", self.toggle_pause, "Space", "pause")
        self.b_restart = Button("Restart", self.restart, "R", "restart")
        self.b_save = Button("Save PNG", self.save, "S", "save")
        self.b_zoom = Button("Zoom out", self.toggle_zoom, "Z", "zoom")
        self.b_choose = Button("Choose a photo", self.open_dialog, "O", "image")
        self.b_sample = Button("Try the sample", lambda: self.start(SAMPLE), "", "brush")
        self.buttons += [self.b_choose, self.b_sample, self.b_open, self.b_pause, self.b_restart, self.b_save, self.b_zoom]
        self.layout()
        if first_photo:
            self.start(first_photo)

    @staticmethod
    def make_window_icon():
        ic = pygame.Surface((32, 32), pygame.SRCALPHA)
        rounded(ic, (*ACCENT, 255), (2, 2, 28, 28), 7)
        draw_icon(ic, "brush", (16, 16), ON_ACCENT, 9, 2)
        return ic

    # ------------------------------------------------------------ state
    def reset_state(self):
        self.path = None
        self.job = None
        self.task = None
        self.started = None
        self.finished_at = None
        self.done = False
        self.zoom = 1.0
        self.zoom_target = 1.0
        self.photo_pop = 1.0
        self.split = None                    # compare split, in photo pixels
        self.boards = {}                     # cached photo-on-canvas surfaces

    # the job's state, read through the studio so the window code stays short
    stage = property(lambda self: self.job.stage if self.job else -1)
    stages = property(lambda self: self.job.stages if self.job else [[n, "pending", 0.0] for n in STAGE_NAMES])
    strokes = property(lambda self: self.job.strokes if self.job else 0)
    eyes = property(lambda self: self.job.eyes if self.job else None)
    photo = property(lambda self: self.job.photo if self.job else None)
    photo_surf = property(lambda self: self.job.photo_surf if self.job else None)
    edge_surf = property(lambda self: self.job.edge_surf if self.job else None)
    painting = property(lambda self: self.job.painting if self.job else None)
    scan_row = property(lambda self: self.job.scan_row if self.job else 0)

    def elapsed(self):
        return 0.0 if not self.started else (self.finished_at or time.perf_counter()) - self.started

    # ------------------------------------------------------------ actions
    def available(self, v):
        if not self.job:
            return False
        return {"side": True, "photo": self.photo_surf is not None, "edges": self.edge_surf is not None,
                "painting": self.painting is not None, "compare": self.job.painted}.get(v, False)

    def set_view(self, v):
        if self.available(v):
            self.view = v

    def set_speed(self, s):
        self.speed = s

    def toggle_pause(self):
        if self.task:
            self.paused = not self.paused
            self.say("Paused. Press Space to carry on." if self.paused else "Painting again")

    def toggle_zoom(self):
        if self.done:
            self.zoom_target = 1.0 if self.zoom_target > 1.0 else ZOOM_TO

    def restart(self):
        if self.path:
            self.start(self.path)

    def say(self, text):
        self.toast = (text, time.perf_counter())

    def save(self):
        """Paint the photo again at full size (long side up to EXPORT_LONG_SIDE), a slice per frame."""
        if not (self.job and self.job.painted):
            self.say("The painting can be saved once it's finished")
            return
        if self.save_task:
            return
        base = os.path.splitext(os.path.basename(self.path))[0]
        self.save_target = os.path.join(os.path.dirname(os.path.abspath(self.path)), f"{base}_painted.png")
        self.save_job = PaintJob(self.job.src_img, (EXPORT_LONG_SIDE, EXPORT_LONG_SIDE), visual=False)
        # a background thread: numpy and OpenCV release the GIL, so the window keeps its frame rate
        self.save_error = None
        self.save_task = threading.Thread(target=self.save_worker, daemon=True)
        self.save_task.start()
        self.say("Saving at full size. You can keep watching meanwhile.")

    def save_worker(self):
        try:
            for _ in self.save_job.run(budget=1.0):
                pass
            self.save_size = self.save_job.write_png(self.save_target)
        except Exception as exc:                         # reported on the main thread
            self.save_error = exc

    def finish_save(self):
        if self.save_error:
            self.say(f"Couldn't save: {self.save_error}")
        else:
            self.say(f"Saved {os.path.basename(self.save_target)} ({self.save_size[0]}\u00d7{self.save_size[1]}) next to the photo")
        self.save_job = self.save_task = None

    def open_dialog(self):
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                title="Choose a photo",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")])
            root.destroy()
        except Exception as exc:
            self.say(f"Couldn't open the file picker ({exc}). Drop a photo instead.")
            return
        if path:
            self.start(path)

    def start(self, path):
        try:
            img = load_image(path)
        except Exception:
            self.say("That file isn't an image I can open. Try a JPG or PNG.")
            return
        self.reset_state()
        self.path = path
        self.paused = False
        self.view = "side"
        a = self.art_rect
        self.job = PaintJob(img, (a.w - 2 * PAD, a.h - 2 * PAD))
        self.task = self.pipeline()
        self.started = time.perf_counter()
        self.photo_pop = 0.0
        pygame.display.set_caption(f"{os.path.basename(path)} \u00b7 Oil Painting Studio")

    def pipeline(self):
        yield from self.job.run()
        self.job.set_stage(len(STAGE_NAMES))
        self.done = True
        self.finished_at = time.perf_counter()
        self.say("Finished. Press S to save it at full size.")

    # ------------------------------------------------------------ layout
    def layout(self):
        W, H = self.screen.get_size()
        side = 372 if W >= 1180 else 320
        self.side_rect = pygame.Rect(W - side - MARGIN, MARGIN, side, H - 2 * MARGIN)
        self.canvas_rect = pygame.Rect(MARGIN, MARGIN, W - side - 3 * MARGIN, H - 2 * MARGIN)
        cr = self.canvas_rect
        self.art_rect = pygame.Rect(cr.x + 24, cr.y + HEADER_H, cr.w - 48, cr.h - HEADER_H - TOOLBAR_H)
        self.spot = make_spotlight(cr.size)

    # ------------------------------------------------------------ mapping between the picture and the screen
    def mapping(self, size, focus=None, zoom=1.0):
        r = self.art_rect
        sw, sh = size
        s = min(1.0, r.w / sw, r.h / sh) * zoom
        cx, cy = sw / 2, sh / 2
        if focus and zoom > 1.0:
            t = min(1.0, (zoom - 1.0) / (ZOOM_TO - 1.0))
            cx, cy = cx + (focus[0] - cx) * t, cy + (focus[1] - cy) * t
        return r, cx - r.w / s / 2, cy - r.h / s / 2, s

    @staticmethod
    def to_screen(m, x, y):
        r, left, top, s = m
        return r.x + (x - left) * s, r.y + (y - top) * s

    @staticmethod
    def to_picture(m, X, Y):
        r, left, top, s = m
        return left + (X - r.x) / s, top + (Y - r.y) / s

    def blit_mapped(self, surf, m, shadow=True):
        r, left, top, s = m
        sw, sh = surf.get_size()
        full = pygame.Rect(*map(round, self.to_screen(m, 0, 0)), round(sw * s), round(sh * s))
        if shadow and r.contains(full):                 # the whole picture is in view: hang it with a shadow
            if self._shadow[0] != full.size:
                self._shadow = (full.size, make_shadow(full.size))
            self.screen.blit(self._shadow[1], (full.x - 34, full.y - 34 + 12))
        x0, y0 = max(0, math.floor(left)), max(0, math.floor(top))
        x1, y1 = min(sw, math.ceil(left + r.w / s)), min(sh, math.ceil(top + r.h / s))
        if x1 <= x0 or y1 <= y0:
            return full.clip(r)
        part = surf.subsurface((x0, y0, x1 - x0, y1 - y0))
        if abs(s - 1.0) > 1e-3:
            part = pygame.transform.smoothscale(part, (max(1, round(part.get_width() * s)), max(1, round(part.get_height() * s))))
        sx, sy = self.to_screen(m, x0, y0)
        self.screen.set_clip(r)
        self.screen.blit(part, (round(sx), round(sy)))
        self.screen.set_clip(None)
        return full.clip(r)

    def board(self, kind):
        """The photo or edge map placed on bare canvas, the same size as the painting, so views line up."""
        src = {"photo": self.photo_surf, "edges": self.edge_surf}.get(kind)
        key = (kind, id(src), self.scan_row if kind == "edges" else 0)
        if self.boards.get(kind, (None,))[0] != key:
            w, h = self.photo_surf.get_size()
            b = pygame.Surface((w + 2 * PAD, h + 2 * PAD))
            b.fill(GROUND_RGB)
            if src is not None:                         # "blank" is the bare toned canvas
                b.blit(src, (PAD, PAD))
            self.boards[kind] = (key, b)
        return self.boards[kind][1]

    def gaze_focus(self):
        """Where Z zooms to: between the eyes for a portrait, the centre for anything else."""
        if not self.eyes:
            return None
        (lx, ly), (rx, ry) = self.eyes
        return PAD + (lx + rx) / 2, PAD + (ly + ry) / 2

    # ------------------------------------------------------------ the canvas
    def active_view(self):
        if self.view != "side" and self.available(self.view):
            return self.view
        return "side"

    def live_view(self):
        """What the right-hand picture shows in Side by side: the stage that is running now."""
        if self.stage <= 0:
            return "photo"
        if self.stage == 1:
            return "eyes"
        if self.stage == 2:
            return "edges" if self.edge_surf else "photo"
        return "painting"

    def draw_canvas(self):
        cr = self.canvas_rect
        rounded(self.screen, PANEL, cr, R_PANEL)
        self.screen.blit(self.spot, cr.topleft)
        rounded(self.screen, LINE, cr, R_PANEL, 1)
        if not self.job:
            self.draw_empty()
            return
        v = self.active_view()
        size = self.painting.get_size() if self.painting else (self.photo_surf.get_width() + 2 * PAD,
                                                               self.photo_surf.get_height() + 2 * PAD)
        if v != "side":
            self.draw_view(v, size)
            return
        # Side by side: the photo on the left, the stage that is running on the right. Both follow Z zoom.
        full = self.art_rect
        sw, sh = size
        across = min((full.w - SIDE_GAP) / (2 * sw), full.h / sh)
        stacked = min(full.w / sw, (full.h - SIDE_GAP) / (2 * sh))
        if full.w >= 700 or across >= stacked:
            hw = (full.w - SIDE_GAP) // 2
            left, right = pygame.Rect(full.x, full.y, hw, full.h), pygame.Rect(full.right - hw, full.y, hw, full.h)
        else:
            hh = (full.h - SIDE_GAP) // 2
            left, right = pygame.Rect(full.x, full.y, full.w, hh), pygame.Rect(full.x, full.bottom - hh, full.w, hh)
        live = self.live_view()
        if live == "photo":
            live = "blank"
        try:
            self.art_rect = left
            b = self.blit_mapped(self.board("photo"), self.mapping(size, self.gaze_focus(), self.zoom))
            self.chip("Photo", (b.x + 14, b.y + 14))
            self.art_rect = right
            b = self.draw_view(live, size)
            if b is not None:
                found = "Face found: eyes and lips get the finest brush" if self.eyes else "No face here: every part gets the same care"
                label = {"blank": "Canvas", "eyes": found if self.stages[1][2] >= 0.6 else "Looking for a face", "edges": "Flow"}.get(
                    live, "Painting" if self.done else "Painting live")
                self.chip(label, (b.x + 14, b.y + 14))
        finally:
            self.art_rect = full

    def draw_view(self, v, size):
        """Draw one view into self.art_rect; returns the picture's bounds on screen."""
        mouse = pygame.mouse.get_pos()
        bounds = None
        if v == "blank":
            bounds = self.blit_mapped(self.board("blank"), self.mapping(size))
        elif v == "photo":
            k = 0.94 + 0.06 * ease_out_back(self.photo_pop) if self.photo_pop < 1.0 else 1.0
            bounds = self.blit_mapped(self.board("photo"), self.mapping(size, zoom=k), shadow=self.photo_pop >= 1.0)
        elif v == "edges":
            m = self.mapping(size)
            bounds = self.blit_mapped(self.board("edges"), m)
            if self.stage == 2 and self.scan_row < self.photo_surf.get_height():   # the scanline reading the image
                _, y = self.to_screen(m, 0, PAD + self.scan_row)
                glow = pygame.Surface((bounds.w, 18), pygame.SRCALPHA)
                for i in range(9):
                    pygame.draw.line(glow, (*ACCENT, 10 + i * 6), (0, i), (bounds.w, i))
                self.screen.blit(glow, (bounds.x, y - 9))
                pygame.draw.line(self.screen, ACCENT_HI, (bounds.x, y), (bounds.right - 1, y), 2)
        elif v == "eyes":
            m = self.mapping(size)
            bounds = self.blit_mapped(self.board("photo"), m)
            shade = pygame.Surface(bounds.size, pygame.SRCALPHA)
            shade.fill((0, 0, 0, 120))
            self.screen.blit(shade, bounds.topleft)
            p = min(1.0, self.stages[1][2] * 1.6)
            if not self.eyes and p >= 1.0 and self.active_view() != "side":   # side by side says it in the label
                self.chip("No face here: every part gets the same care", bounds.center, center=True)
            if self.eyes:
                face = self.job.engine.face if self.job.engine else None
                if face and p >= 1.0:                    # the face the finest brush will work on
                    fx, fy, fw, fh = face
                    ax, ay = self.to_screen(m, PAD + fx, PAD + fy)
                    fr = pygame.Rect(round(ax), round(ay), round(fw * m[3]), round(fh * m[3]))
                    for cx_, cy_, dx_, dy_ in ((fr.left, fr.top, 1, 1), (fr.right, fr.top, -1, 1),
                                               (fr.left, fr.bottom, 1, -1), (fr.right, fr.bottom, -1, -1)):
                        pygame.draw.line(self.screen, SOFT, (cx_, cy_), (cx_ + dx_ * 18, cy_), 2)
                        pygame.draw.line(self.screen, SOFT, (cx_, cy_), (cx_, cy_ + dy_ * 18), 2)
                for (ex, ey), label, side in zip(self.eyes, ("Left eye", "Right eye"), (-1, 1)):
                    sx, sy = self.to_screen(m, PAD + ex, PAD + ey)
                    rad = 11 + 34 * (1 - ease_out_back(p))
                    pygame.draw.circle(self.screen, ACCENT_HI, (sx, sy), max(7, rad), 2)
                    for d in (-1, 1):
                        pygame.draw.line(self.screen, ACCENT_HI, (sx + d * (rad + 3), sy), (sx + d * (rad + 11), sy), 2)
                    if p >= 1.0:                     # labels sit outward, so two close eyes never collide
                        cw_ = self.f_small.size(label)[0] + 28
                        self.chip(label, (sx + 30 if side > 0 else sx - 30 - cw_, sy + 22))
        elif v == "compare":
            focus = self.gaze_focus()
            m = self.mapping(size, focus, self.zoom)
            w, h = self.photo_surf.get_size()
            if self.art_rect.collidepoint(mouse):
                self.split = max(0.0, min(w, self.to_picture(m, *mouse)[0] - PAD))
            elif self.split is None:
                self.split = w / 2
            sx = int(self.split)
            scene = self.painting.copy()
            scene.blit(self.photo_surf, (PAD + sx, PAD), (sx, 0, w - sx, h))
            bounds = self.blit_mapped(scene, m)
            X, _ = self.to_screen(m, PAD + sx, 0)
            if bounds.left <= X <= bounds.right:
                pygame.draw.line(self.screen, TEXT, (X, bounds.top), (X, bounds.bottom - 1), 2)
                cy = bounds.centery
                pygame.draw.circle(self.screen, PANEL, (X, cy), 18)
                pygame.draw.circle(self.screen, TEXT, (X, cy), 18, 2)
                for d in (-1, 1):
                    pygame.draw.polygon(self.screen, TEXT, [(X + d * 4, cy - 6), (X + d * 4, cy + 6), (X + d * 10, cy)])
            self.chip("Painting", (bounds.x + 14, bounds.y + 14))
            t = self.f_small.size("Photo")[0] + 28
            self.chip("Photo", (bounds.right - 14 - t, bounds.y + 14))
        else:
            if not self.painting:
                return None
            focus = self.gaze_focus()
            m = self.mapping(self.painting.get_size(), focus, self.zoom)
            bounds = self.blit_mapped(self.painting, m)
        return bounds

    def chip(self, text, pos, center=False):
        t = self.f_small.render(text, True, TEXT)
        box = pygame.Rect(0, 0, t.get_width() + 28, t.get_height() + 10)
        if center:
            box.midtop = pos
        else:
            box.topleft = pos
        surf = pygame.Surface(box.size, pygame.SRCALPHA)
        rounded(surf, (14, 11, 10, 215), surf.get_rect(), box.h // 2)
        self.screen.blit(surf, box.topleft)
        self.screen.blit(t, (box.x + 14, box.y + 5))

    def draw_header(self):
        cr = self.canvas_rect
        x, y, right = cr.x + 24, cr.y + 16, cr.right - 24
        n = len(STAGE_NAMES)
        if self.stage >= n:
            title, sub = "Finished", f"{self.strokes:,} strokes in {self.elapsed():.1f} s"
            note = "Z to look closer \u00b7 S to save"
        else:
            title, sub = self.stages[max(0, self.stage)][0], f"Stage {max(0, self.stage) + 1} of {n}"
            note = f"{int(self.job.overall() * 100)}%"
        t = self.f_head.render(title, True, TEXT)
        self.screen.blit(t, (x, y))
        st = self.f_small.render(sub, True, MUTED)
        self.screen.blit(st, (x + t.get_width() + 14, y + t.get_height() - st.get_height() - 2))
        if self.paused:
            box = pygame.Rect(0, 0, 104, 30)
            box.topright = (right, y)
            rounded(self.screen, RAISED, box, 15)
            rounded(self.screen, LINE, box, 15, 1)
            draw_icon(self.screen, "pause", (box.x + 20, box.centery), SOFT, 7)
            pt = self.f_semi.render("Paused", True, TEXT)
            self.screen.blit(pt, (box.x + 34, box.centery - pt.get_height() // 2))
        else:
            nt = self.f_small.render(note, True, SOFT)
            self.screen.blit(nt, (right - nt.get_width(), y + t.get_height() - nt.get_height() - 2))
        # the whole process as segments: done, current (partly filled), still to come
        by, gap = cr.y + HEADER_H - 20, 4
        seg = (right - x - gap * (n - 1)) / n
        for i, (_, status, p) in enumerate(self.stages):
            r = pygame.Rect(round(x + i * (seg + gap)), by, round(seg), 4)
            rounded(self.screen, RAISED, r, 2)
            fill = 1.0 if status == "done" else (p if status == "active" else 0.0)
            if fill > 0:
                rounded(self.screen, ACCENT if status == "active" else mix(ACCENT, PANEL, 0.35),
                        (r.x, r.y, max(4, round(r.w * fill)), r.h), 2)

    def draw_toolbar(self):
        cr = self.canvas_rect
        views = [b for b in self.buttons if b.group == "view"]
        for b in views:
            b.enabled = self.available(b.value)
        zoom_w = 132 if self.done else 0
        seg_w = min(124, (cr.w - 48 - zoom_w - (12 if zoom_w else 0)) // len(views))
        total = seg_w * len(views) + 8 + (12 + zoom_w if zoom_w else 0)
        x = cr.centerx - total // 2
        y = cr.bottom - TOOLBAR_H + 16
        self.draw_segmented(views, pygame.Rect(x, y, seg_w * len(views) + 8, 44), self.view)
        self.b_zoom.visible = self.done
        if self.done:
            self.b_zoom.label = "Zoom out" if self.zoom_target > 1.0 else "Zoom in"
            self.b_zoom.rect = pygame.Rect(x + seg_w * len(views) + 20, y, zoom_w, 44)
            self.draw_button(self.b_zoom)
        if self.active_view() == "edges" and cr.w - total > 330:   # legend for the edge map's colours
            lx = cr.right - 24 - 92
            for i in range(92):
                c = colorsys.hsv_to_rgb(i / 92, 0.55, 0.95)
                pygame.draw.line(self.screen, tuple(int(v * 255) for v in c), (lx + i, y + 26), (lx + i, y + 33))
            lt = self.f_small.render("Hue: stroke direction", True, MUTED)
            self.screen.blit(lt, (cr.right - 24 - lt.get_width(), y + 2))

    def draw_empty(self):
        cr = self.canvas_rect
        r = cr.inflate(-56, -56)
        pulse = 0.5 + 0.5 * math.sin(time.perf_counter() * 1.8)
        col = mix(LINE, ACCENT, 0.2 + 0.3 * pulse)
        dash, gap = 14, 10
        for x0, y0, x1, y1 in ((r.left, r.top, r.right, r.top), (r.right, r.top, r.right, r.bottom),
                               (r.right, r.bottom, r.left, r.bottom), (r.left, r.bottom, r.left, r.top)):
            length = math.hypot(x1 - x0, y1 - y0)
            for k in range(int(length // (dash + gap)) + 1):
                a, b = k * (dash + gap) / length, min(1.0, (k * (dash + gap) + dash) / length)
                pygame.draw.line(self.screen, col, (x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                                 (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b), 2)
        cx, cy = r.center
        halo = pygame.Surface((120, 120), pygame.SRCALPHA)
        pygame.draw.circle(halo, (*ACCENT, 22), (60, 60), 58)
        self.screen.blit(halo, (cx - 60, cy - 170))
        draw_icon(self.screen, "image", (cx, cy - 110), ACCENT, 26, 3)
        t = self.f_display.render("Drop a photo here", True, TEXT)
        self.screen.blit(t, t.get_rect(center=(cx, cy - 32)))
        t = self.f_body.render("Portraits, landscapes, anything. JPG, PNG or WebP.", True, MUTED)
        self.screen.blit(t, t.get_rect(center=(cx, cy + 8)))
        has_sample = os.path.exists(SAMPLE)
        bw1, bw2, gap = 220, 196, 14
        total = bw1 + (gap + bw2 if has_sample else 0)
        self.b_choose.rect = pygame.Rect(cx - total // 2, cy + 52, bw1, 48)
        self.b_choose.visible = True
        self.draw_button(self.b_choose, primary=True)
        self.b_sample.visible = has_sample
        if has_sample:
            self.b_sample.rect = pygame.Rect(cx - total // 2 + bw1 + gap, cy + 52, bw2, 48)
            self.draw_button(self.b_sample)

    # ------------------------------------------------------------ side panel
    def draw_side(self):
        sr = self.side_rect
        rounded(self.screen, PANEL, sr, R_PANEL)
        rounded(self.screen, LINE, sr, R_PANEL, 1)
        x, w = sr.x + 24, sr.w - 48
        y = sr.y + 22
        self.screen.blit(self.f_title.render("Oil Painting Studio", True, TEXT), (x, y))
        y += 40
        if self.path and self.photo:
            name = f"{os.path.basename(self.path)}  \u00b7  {self.job.src_img.width}\u00d7{self.job.src_img.height}"
        else:
            name = "No photo yet"
        self.screen.blit(self.f_small.render(self.ellipsize(name, self.f_small, w), True, MUTED), (x, y))
        y += 34
        pygame.draw.line(self.screen, LINE, (x, y), (x + w, y))
        y += 16

        # everything below the timeline is anchored to the bottom of the panel
        compact = sr.h < 760
        foot_h = 0 if compact else 48
        actions_h = 2 * 46 + 10
        speed_h = 24 + 40
        stats_h = 44 if compact else 64
        lower = stats_h + 18 + speed_h + 20 + actions_h + foot_h + 22
        bottom = sr.bottom - lower
        rows_room = bottom - y - 14 - (0 if compact else 3 * 26) - 12
        rh = max(22, min(32, rows_room // len(STAGE_NAMES)))
        self.draw_timeline(x, y, w, rh, show_groups=not compact)

        y = bottom
        self.draw_stats(x, y, w, stats_h)
        y += stats_h + 18
        self.screen.blit(self.f_label.render("SPEED", True, MUTED), (x, y))
        y += 24
        self.draw_segmented([b for b in self.buttons if b.group == "speed"], pygame.Rect(x, y, w, 40), self.speed)
        y += 40 + 20

        self.b_pause.label, self.b_pause.icon = ("Resume", "play") if self.paused else ("Pause", "pause")
        self.b_pause.enabled = self.task is not None
        self.b_restart.enabled = self.path is not None
        self.b_save.enabled = bool(self.job and self.job.painted) and not self.save_task
        if self.save_task:
            self.b_save.label = f"Saving {int(self.save_job.overall() * 100)}%"
        else:
            self.b_save.label = "Save PNG"
        primary = self.b_save if (self.job and self.job.painted) else self.b_open
        bw = (w - 10) // 2
        for i, b in enumerate((self.b_open, self.b_pause, self.b_restart, self.b_save)):
            b.visible = True
            b.rect = pygame.Rect(x + (i % 2) * (bw + 10), y + (i // 2) * 56, bw, 46)
            self.draw_button(b, primary=b is primary)
        y += actions_h + 16

        if foot_h:
            for line in self.wrap("Keyboard: Tab and Enter, Space to pause, 1\u20135 views, Z zoom, +/\u2212 speed",
                                  self.f_small, w)[:2]:
                self.screen.blit(self.f_small.render(line, True, MUTED), (x, y))
                y += 22

    def draw_timeline(self, x, y, w, rh, show_groups):
        stages = self.stages
        rows = []                                        # (index, centre y)
        for gname, a, b in STAGE_GROUPS:
            if show_groups:
                self.screen.blit(self.f_label.render(gname.upper(), True, MUTED), (x, y + 4))
                y += 26
            for i in range(a, b):
                rows.append((i, y + rh // 2, gname))
                y += rh + (12 if stages[i][1] == "active" else 0)
        nx = x + 10
        for (i, cy, g), nxt in zip(rows, rows[1:]):     # connectors inside each group
            if nxt[2] == g:
                done = stages[i][1] == "done"
                pygame.draw.line(self.screen, mix(ACCENT, PANEL, 0.45) if done else LINE,
                                 (nx, cy + 10), (nx, nxt[1] - 10), 2)
        now = time.perf_counter()
        for i, cy, _ in rows:
            label, status, p = stages[i]
            if status == "done":
                pygame.draw.circle(self.screen, mix(ACCENT, PANEL, 0.45), (nx, cy), 9)
                draw_check(self.screen, TEXT, (nx, cy), 4, 2)
                f, colr = self.f_body, SOFT
            elif status == "active":
                halo = pygame.Surface((40, 40), pygame.SRCALPHA)
                pulse = 0.5 + 0.5 * math.sin(now * 4.0)
                pygame.draw.circle(halo, (*ACCENT, int(40 + 40 * pulse)), (20, 20), 13 + 3 * pulse)
                self.screen.blit(halo, (nx - 20, cy - 20))
                pygame.draw.circle(self.screen, PANEL, (nx, cy), 9)
                pygame.draw.circle(self.screen, ACCENT, (nx, cy), 9, 2)
                pygame.draw.circle(self.screen, ACCENT, (nx, cy), 4)
                f, colr = self.f_semi, TEXT
            else:
                pygame.draw.circle(self.screen, PANEL, (nx, cy), 6)
                pygame.draw.circle(self.screen, LINE, (nx, cy), 6, 2)
                f, colr = self.f_body, MUTED
            t = f.render(label, True, colr)
            self.screen.blit(t, (x + 30, cy - t.get_height() // 2))
            if status == "active":
                if self.paused:
                    pct = self.f_small.render("paused", True, SOFT)
                else:
                    pct = self.f_small.render(f"{int(p * 100)}%", True, ACCENT)
                self.screen.blit(pct, (x + w - pct.get_width(), cy - pct.get_height() // 2))
                bar = pygame.Rect(x + 30, cy + rh // 2 + 2, w - 30, 4)
                rounded(self.screen, RAISED, bar, 2)
                if p > 0:
                    rounded(self.screen, ACCENT, (bar.x, bar.y, max(4, round(bar.w * p)), 4), 2)

    def draw_stats(self, x, y, w, h):
        tw = (w - 10) // 2
        for i, (label, value) in enumerate((("Strokes", f"{self.strokes:,}"), ("Time", f"{self.elapsed():.1f} s"))):
            r = pygame.Rect(x + i * (tw + 10), y, tw, h)
            rounded(self.screen, RAISED, r, R_BUTTON)
            lt = self.f_small.render(label, True, MUTED)
            vt = (self.f_semi if h < 56 else self.f_stat).render(value, True, TEXT)
            if h < 56:                                   # compact: label and value on one line
                self.screen.blit(lt, (r.x + 14, r.centery - lt.get_height() // 2))
                self.screen.blit(vt, (r.right - 14 - vt.get_width(), r.centery - vt.get_height() // 2))
            else:
                self.screen.blit(lt, (r.x + 14, r.y + 8))
                self.screen.blit(vt, (r.x + 14, r.y + 28))

    # ------------------------------------------------------------ controls
    def draw_segmented(self, items, rect, current):
        rounded(self.screen, RAISED, rect, rect.h // 2)
        rounded(self.screen, LINE, rect, rect.h // 2, 1)
        inner = rect.inflate(-8, -8)
        sw = inner.w / len(items)
        for i, b in enumerate(items):
            b.visible = True
            b.rect = pygame.Rect(round(inner.x + i * sw), inner.y, round(sw), inner.h)
            sel = current == b.value and b.enabled
            k = 0.94 + 0.06 * ease_out_back(min(1.0, b.pop))
            r = b.rect.inflate(-round(b.rect.w * (1 - k)), -round(b.rect.h * (1 - k)))
            if sel:
                rounded(self.screen, mix(ACCENT, ACCENT_HI, b.hover), r, r.h // 2)
                fg, f = ON_ACCENT, self.f_semi
            else:
                if b.hover > 0.01:
                    rounded(self.screen, mix(RAISED, HOVER, b.hover), r, r.h // 2)
                fg, f = (TEXT if b.enabled else DISABLED), self.f_body
            t = f.render(b.label, True, fg)
            if t.get_width() > r.w - 8:
                t = self.f_small.render(b.label, True, fg)
            self.screen.blit(t, t.get_rect(center=r.center))
            self.draw_focus(b, r, r.h // 2)

    def draw_button(self, b, primary=False):
        k = 0.95 + 0.05 * ease_out_back(min(1.0, b.pop))
        r = b.rect.inflate(-round(b.rect.w * (1 - k)), -round(b.rect.h * (1 - k)))
        if not b.enabled:
            rounded(self.screen, PANEL, r, R_BUTTON)
            rounded(self.screen, LINE, r, R_BUTTON, 1)
            fg = DISABLED
        elif primary:
            rounded(self.screen, mix(ACCENT, ACCENT_HI, b.hover), r, R_BUTTON)
            fg = ON_ACCENT
        else:
            rounded(self.screen, mix(RAISED, HOVER, b.hover), r, R_BUTTON)
            rounded(self.screen, mix(LINE, MUTED, b.hover * 0.5), r, R_BUTTON, 1)
            fg = TEXT
        f = self.f_semi
        label = f.render(b.label, True, fg)
        key = None
        if b.key:
            key = self.f_key.render(b.key, True, fg if primary and b.enabled else (MUTED if b.enabled else DISABLED))
        icon_w = 22 if b.icon else 0
        need = icon_w + label.get_width() + (key.get_width() + 22 if key else 0) + 28
        if key and need > r.w:
            key = None                                   # not enough room: drop the key hint, keep the words
        content = icon_w + label.get_width()
        cx = r.x + (r.w - (key.get_width() + 18 if key else 0) - content) // 2
        if b.icon:
            draw_icon(self.screen, b.icon, (cx + 8, r.centery), fg, 8, 2)
        self.screen.blit(label, (cx + icon_w, r.centery - label.get_height() // 2))
        if key:
            kr = pygame.Rect(0, 0, key.get_width() + 12, 22)
            kr.midright = (r.right - 10, r.centery)
            rounded(self.screen, mix(ACCENT, ON_ACCENT, 0.25) if primary and b.enabled else PANEL, kr, 6)
            self.screen.blit(key, key.get_rect(center=kr.center))
        self.draw_focus(b, r, R_BUTTON)

    def draw_focus(self, b, r, radius):
        if 0 <= self.focus < len(self.buttons) and self.buttons[self.focus] is b:
            rounded(self.screen, TEXT, r.inflate(8, 8), radius + 4, 2)   # keyboard focus: a ring, not a hover

    def draw_toast(self):
        if not self.toast:
            return
        text, t0 = self.toast
        age = time.perf_counter() - t0
        life = 3.4
        if age > life:
            self.toast = None
            return
        t = self.f_body.render(text, True, TEXT)
        box = pygame.Rect(0, 0, t.get_width() + 40, 46)
        appear = ease_out_cubic(min(1.0, age / 0.25))
        fade = 1.0 if age < life - 0.25 else (life - age) / 0.25       # leaving is quicker than arriving
        area = self.art_rect if self.job else self.canvas_rect
        box.midtop = (area.centerx, area.y + 14 - (1 - appear) * 16)
        surf = pygame.Surface(box.size, pygame.SRCALPHA)
        rounded(surf, (*RAISED, 245), surf.get_rect(), 23)
        rounded(surf, (*LINE, 255), surf.get_rect(), 23, 1)
        surf.blit(t, (20, (46 - t.get_height()) // 2))
        surf.set_alpha(int(255 * max(0.0, min(appear, fade))))
        self.screen.blit(surf, box.topleft)

    @staticmethod
    def wrap(text, f, width):
        words, lines, cur = text.split(" "), [], ""
        for wd in words:
            test = (cur + " " + wd).strip()
            if f.size(test)[0] > width and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = test
        return lines + [cur]

    @staticmethod
    def ellipsize(text, f, width):
        if f.size(text)[0] <= width:
            return text
        while text and f.size(text + "\u2026")[0] > width:
            text = text[:-1]
        return text + "\u2026"

    # ------------------------------------------------------------ input
    def handle(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.VIDEORESIZE:
            self.layout()
        elif e.type == pygame.DROPFILE:
            self.start(e.file)
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for b in self.buttons:
                if b.usable() and b.rect.collidepoint(e.pos):
                    self.focus = -1
                    b.press()
                    break
        elif e.type == pygame.KEYDOWN:
            k = e.key
            if k == pygame.K_TAB:
                usable = [i for i, b in enumerate(self.buttons) if b.usable()]
                if usable:
                    step = -1 if e.mod & pygame.KMOD_SHIFT else 1
                    pos = usable.index(self.focus) if self.focus in usable else (-1 if step > 0 else 0)
                    self.focus = usable[(pos + step) % len(usable)]
            elif k in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.focus >= 0:
                self.buttons[self.focus].press()
            elif k == pygame.K_ESCAPE:
                self.focus = -1
            elif k == pygame.K_o:
                self.open_dialog()
            elif k == pygame.K_SPACE:
                self.toggle_pause()
            elif k == pygame.K_r:
                self.restart()
            elif k == pygame.K_s:
                self.save()
            elif k == pygame.K_z:
                self.toggle_zoom()
            elif pygame.K_1 <= k <= pygame.K_5:
                self.set_view(VIEWS[k - pygame.K_1][0])
            elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.speed = SPEEDS[min(len(SPEEDS) - 1, SPEEDS.index(self.speed) + 1)]
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.speed = SPEEDS[max(0, SPEEDS.index(self.speed) - 1)]
        return True

    # ------------------------------------------------------------ loop
    def step(self, dt):
        if self.job:
            self.job.speed, self.job.paused = self.speed, self.paused
        if self.job:
            self.job.budget = min(0.016, 0.008 + 0.001 * self.speed)   # faster speeds may use more of a frame
        if self.task and not (self.paused and self.stage < 3):
            try:
                next(self.task)
            except StopIteration:
                self.task = None
        if self.save_task and not self.save_task.is_alive():
            self.finish_save()
        self.zoom += (self.zoom_target - self.zoom) * min(1.0, dt * 4.8)
        self.photo_pop = min(1.0, self.photo_pop + dt / 0.45)
        mouse = pygame.mouse.get_pos()
        for b in self.buttons:
            b.pop = min(1.0, b.pop + dt / 0.22)
            target = 1.0 if (b.usable() and b.rect.collidepoint(mouse)) else 0.0
            b.hover += (target - b.hover) * min(1.0, dt * 14)

    def update_cursor(self):
        mouse = pygame.mouse.get_pos()
        if any(b.usable() and b.rect.collidepoint(mouse) for b in self.buttons):
            kind = pygame.SYSTEM_CURSOR_HAND
        elif self.job and self.active_view() == "compare" and self.art_rect.collidepoint(mouse):
            kind = pygame.SYSTEM_CURSOR_SIZEWE
        else:
            kind = pygame.SYSTEM_CURSOR_ARROW
        if kind != self.cursor_kind:
            self.cursor_kind = kind
            try:
                pygame.mouse.set_cursor(kind)
            except pygame.error:
                pass

    def draw(self):
        for b in self.buttons:
            b.visible = False                            # whatever is drawn this frame marks itself visible
        self.screen.fill(BG)
        self.draw_canvas()
        if self.job:
            self.draw_header()
            self.draw_toolbar()
        self.draw_side()
        self.draw_toast()
        self.update_cursor()
        pygame.display.flip()

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for e in pygame.event.get():
                running = self.handle(e) and running
            self.step(dt)
            self.draw()
        pygame.quit()


def export(photo, out=None, long_side=EXPORT_LONG_SIDE):
    """Paint `photo` at full size (long side capped at `long_side`) without a window and save it."""
    job = PaintJob(load_image(photo), (long_side, long_side), visual=False)
    for _ in job.run(budget=1.0):
        pass
    out = out or os.path.splitext(os.path.abspath(photo))[0] + "_painted.png"
    w, h = job.write_png(out)
    print(f"saved {out}  ({w}x{h}, {job.strokes:,} strokes)")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--export":
        export(args[1], args[2] if len(args) > 2 else None)
    else:
        Studio(args[0] if args else None).run()
