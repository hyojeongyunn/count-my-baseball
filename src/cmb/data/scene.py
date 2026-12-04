"""Procedural whole scenes laid out like the target, with exact ground truth.

Synthetic cells place balls of mixed kinds uniformly in one cell. The target differs in its
structure: objects of one kind are grouped (a bucket of baseballs, a bin of pastel balls, a
basket of eggs), and perspective makes balls at the top of the image about a third of the size
of balls at the bottom, small enough that their stitching disappears. A scene here is a full
1024x576 image drawn back to front:

- a backdrop of wall planks, shelves, floor and machinery (tanks, pipes, ladders);
- containers on shelves and on the floor (buckets, barrels, crates, floor piles, conveyor
  belts), each filled with one kind of object, or a mix of kinds;
- ball diameter growing linearly from the top of the image to the bottom;
- container walls, rims and belt rails drawn over the balls behind them, a slight blur and a
  JPEG round trip near the target's quality.

Every pixel is drawn here (no target or external image). The visibility map records which
object owns each pixel; a baseball is in the ground truth if at least VISIBLE_MIN of its disc
is visible, as in the synthetic cells.
"""
import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .synthetic import SIZE_RATIO, VISIBLE_MIN, sprite

KINDS = ("baseball", "tennis_ball", "golf_ball", "softball", "basketball", "plain_ball", "pastel_ball",
         "white_ball", "egg")
# what a container holds: one kind, or a mix of all kinds (with some baseballs in it)
CONTENTS = {"baseball": 0.32, "tennis_ball": 0.08, "golf_ball": 0.05, "softball": 0.05, "basketball": 0.07,
            "plain_ball": 0.08, "pastel_ball": 0.07, "white_ball": 0.06, "egg": 0.07, "mixed": 0.15}
MIXED_BASEBALL = 0.15
OUTLINE = (38, 32, 30)


class Scene:
    def __init__(self, width, height, d_top, d_bottom, rng):
        self.w, self.h = width, height
        self.d_top, self.d_bottom = d_top, d_bottom
        self.rng = rng
        self.canvas = Image.new("RGB", (width, height))
        self.label = np.full((height, width), -1, np.int32)
        self.items = []

    def diameter(self, y):
        t = min(max(y / self.h, 0.0), 1.0)
        return self.d_top + (self.d_bottom - self.d_top) * t

    def occlude(self, paint):
        """Run paint(draw) on the canvas and on a mask; painted pixels hide what is behind them."""
        mask = Image.new("L", (self.w, self.h), 0)
        paint(ImageDraw.Draw(self.canvas), ImageDraw.Draw(mask))
        self.label[np.asarray(mask) > 0] = -1

    def item(self, kind, x, y, shade=1.0):
        dia = self.diameter(y) * SIZE_RATIO[kind] * self.rng.uniform(0.9, 1.1)
        sp = sprite(kind, dia, self.rng, shade=shade)
        x0, y0 = int(round(x - sp.width / 2)), int(round(y - sp.height / 2))
        # the target inks every ball with a dark outline of 1-2 px; the sprite's own rim is thinner
        # than a pixel at these sizes, so a soft dark silhouette slightly larger than the sprite is
        # laid under it (it is part of the ball: it hides what is behind and counts as visible)
        pad = 2
        alpha = Image.new("L", (sp.width + 2 * pad, sp.height + 2 * pad), 0)
        alpha.paste(sp.getchannel("A"), (pad, pad))
        ink = alpha.filter(ImageFilter.GaussianBlur(max(0.6, dia / 18))).point(lambda v: min(255, 2 * v))
        self.canvas.paste(Image.new("RGB", ink.size, OUTLINE), (x0 - pad, y0 - pad), ink)
        self.canvas.paste(sp, (x0, y0), sp)
        full = np.maximum(np.asarray(ink), np.asarray(alpha)) > 127
        ys, xs = np.nonzero(full)
        ys, xs = ys + y0 - pad, xs + x0 - pad
        ok = (ys >= 0) & (ys < self.h) & (xs >= 0) & (xs < self.w)
        self.label[ys[ok], xs[ok]] = len(self.items)
        self.items.append({"kind": kind, "x": float(x0 + sp.width / 2), "y": float(y0 + sp.height / 2),
                           "diameter": float(sp.width), "area": int(full.sum())})

    def kinds(self, n):
        names = list(CONTENTS)
        what = names[self.rng.choice(len(names), p=np.array(list(CONTENTS.values())) / sum(CONTENTS.values()))]
        if what != "mixed":
            return [what] * n
        others = [k for k in KINDS if k != "baseball"]
        return ["baseball" if self.rng.random() < MIXED_BASEBALL else others[self.rng.integers(len(others))]
                for _ in range(n)]

    def heap(self, cx, cy, rx, ry_up, ry_down, shade):
        """Items packed in an ellipse around (cx, cy) (taller above than below), drawn back to front."""
        d = self.diameter(cy)
        s = 0.9 * d
        pts = []
        for i, y in enumerate(np.arange(cy - ry_up, cy + ry_down + 1e-6, s * math.sqrt(3) / 2)):
            for x in np.arange(cx - rx + (i % 2) * s / 2, cx + rx + 1e-6, s):
                ry = ry_up if y < cy else ry_down
                if ((x - cx) / max(rx, 1)) ** 2 + ((y - cy) / max(ry, 1)) ** 2 <= 1:
                    pts.append((x + self.rng.normal(0, 0.1 * d), y + self.rng.normal(0, 0.1 * d)))
        pts.sort(key=lambda p: p[1])
        for (x, y), kind in zip(pts, self.kinds(len(pts))):
            self.item(kind, x, y, shade * self.rng.uniform(0.85, 1.0))


def _shade(rgb, f):
    return tuple(int(max(0, min(255, c * f))) for c in rgb)


def backdrop(scene, shelves):
    """Wall planks, shelf boards at the given heights, floor below the last shelf."""
    rng, w, h = scene.rng, scene.w, scene.h
    yy, xx = np.mgrid[0:h, 0:w]
    wall = np.array([88, 70, 62], np.float32)
    img = wall * (0.9 + 0.1 * ((xx // rng.integers(18, 30)) % 2))[..., None]
    floor_y = int(shelves[-1] + 0.06 * h)
    floor = np.array([150, 120, 86], np.float32)
    img[floor_y:] = floor * (0.92 + 0.08 * ((yy[floor_y:] // 14) % 2))[..., None]
    img += rng.normal(0, 7, (h, w, 1))
    scene.canvas = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    draw = ImageDraw.Draw(scene.canvas)
    for y in shelves:
        t = max(int(0.5 * scene.diameter(y)), 4)
        draw.rectangle([0, y, w, y + t], fill=(160, 112, 64), outline=OUTLINE, width=1)
        for x in range(int(rng.integers(0, 60)), w, int(rng.integers(90, 160))):
            draw.line([(x, y + t), (x, y + 4 * t)], fill=(120, 84, 48), width=max(t // 2, 2))
    return floor_y


def machinery(scene, n):
    """Tanks, pipes and ladders behind the containers (clutter, no occlusion of balls)."""
    rng, draw = scene.rng, ImageDraw.Draw(scene.canvas)
    for _ in range(n):
        x, y = rng.uniform(0, scene.w), rng.uniform(0, scene.h)
        d = scene.diameter(y)
        kind = rng.integers(3)
        if kind == 0:  # tank with rivets
            a, b = rng.uniform(4, 9) * d, rng.uniform(4, 8) * d
            col = (int(rng.integers(90, 130)), int(rng.integers(110, 140)), int(rng.integers(130, 160)))
            draw.rectangle([x, y, x + a, y + b], fill=col, outline=OUTLINE, width=2)
            for rx in np.arange(x + d / 2, x + a, d):
                draw.ellipse([rx - 1.5, y + d / 3 - 1.5, rx + 1.5, y + d / 3 + 1.5], fill=_shade(col, 0.6))
        elif kind == 1:  # pipe
            x2, y2 = x + rng.uniform(-8, 8) * d, y + rng.uniform(-3, 3) * d
            t = max(int(0.6 * d), 3)
            draw.line([(x, y), (x2, y2)], fill=OUTLINE, width=t + 3)
            draw.line([(x, y), (x2, y2)], fill=(150, 156, 162), width=t)
        else:  # ladder
            hgt, wid = rng.uniform(5, 10) * d, 1.4 * d
            for rx in (x, x + wid):
                draw.line([(rx, y), (rx, y + hgt)], fill=(140, 100, 60), width=max(int(d / 4), 2))
            for ry in np.arange(y + d / 2, y + hgt, 0.9 * d):
                draw.line([(x, ry), (x + wid, ry)], fill=(120, 86, 50), width=max(int(d / 6), 1))


def bucket(scene, cx, base_y, width, style="bucket"):
    """A bucket, barrel or crate standing at base_y, filled with one heap of objects."""
    rng = scene.rng
    rx = width / 2
    hgt = width * (0.7 if style != "barrel" else 0.95)
    rim = base_y - hgt
    ry = 0.28 * rx if style != "crate" else 0.0
    body = {"bucket": (112, 142, 168), "barrel": (150, 98, 58), "crate": (170, 128, 80)}[style]
    body = _shade(body, rng.uniform(0.8, 1.1))
    shade = rng.uniform(0.7, 1.0)
    draw = ImageDraw.Draw(scene.canvas)
    if style != "crate":
        draw.ellipse([cx - rx, rim - ry, cx + rx, rim + ry], fill=_shade(body, 0.45), outline=OUTLINE, width=2)
    scene.heap(cx, rim, 0.92 * rx, rng.uniform(0.15, 0.6) * width, max(ry * 0.6, 1), shade)
    bot = 0.75 * rx if style == "bucket" else rx

    def paint(dc, dm):
        poly = [(cx - rx, rim), (cx + rx, rim), (cx + bot, base_y), (cx - bot, base_y)]
        for dd, fill in ((dc, body), (dm, 255)):
            dd.polygon(poly, fill=fill)
            if ry:
                dd.chord([cx - rx, rim - ry, cx + rx, rim + ry], 0, 180, fill=fill)
        dc.polygon(poly, outline=OUTLINE, width=2)
        if ry:
            dc.arc([cx - rx, rim - ry, cx + rx, rim + ry], 0, 180, fill=_shade(body, 1.25), width=max(int(ry / 3), 2))
        if style == "barrel":
            for f in (0.3, 0.7):
                y = rim + f * hgt
                dc.line([(cx - rx, y), (cx + rx, y)], fill=(70, 70, 76), width=max(int(hgt / 14), 2))
        elif style == "crate":
            for f in (0.33, 0.66):
                dc.line([(cx - rx, rim + f * hgt), (cx + rx, rim + f * hgt)], fill=OUTLINE, width=1)
        if style == "bucket":  # handle and a highlight stripe
            dc.arc([cx - 0.85 * rx, rim - 0.2 * hgt, cx + 0.85 * rx, rim + 0.9 * hgt], 20, 160, fill=OUTLINE,
                   width=max(int(rx / 12), 1))
            dc.line([(cx - 0.55 * rx, rim + 0.1 * hgt), (cx - 0.48 * rx, base_y - 0.1 * hgt)],
                    fill=_shade(body, 1.2), width=max(int(rx / 8), 2))
        if rng.random() < 0.5:  # label plate
            a, b = 0.45 * rx, 0.18 * hgt
            py = rim + 0.45 * hgt
            dc.rectangle([cx - a / 2, py, cx + a / 2, py + b], fill=(226, 214, 180), outline=OUTLINE, width=1)
    scene.occlude(paint)


def pile(scene, cx, cy, rx, ry):
    """A loose floor pile: a mound of objects, drawn back to front."""
    scene.heap(cx, cy, rx, ry, ry * 0.5, scene.rng.uniform(0.75, 1.0))


def conveyor(scene, x0, y0, length, slope, bend):
    """A belt along a gently curved line with a row of objects on it and a front rail over them."""
    rng = scene.rng
    xs = np.linspace(x0, x0 + length, 40)
    ys = y0 + slope * (xs - x0) + bend * np.sin(np.linspace(0, math.pi, 40))
    d = scene.diameter(y0)
    t = max(int(1.3 * d), 6)
    draw = ImageDraw.Draw(scene.canvas)
    pts = list(zip(xs, ys))
    draw.line(pts, fill=OUTLINE, width=t + 4, joint="curve")
    draw.line(pts, fill=(84, 96, 110), width=t, joint="curve")
    draw.line(pts, fill=(118, 132, 146), width=max(t // 3, 2), joint="curve")
    kinds = scene.kinds(200)
    s, k, i = 0.0, 0, 0
    seglen = np.hypot(np.diff(xs), np.diff(ys))
    pos = rng.uniform(0, d)
    while k < len(seglen):
        if pos <= s + seglen[k]:
            f = (pos - s) / seglen[k]
            x, y = xs[k] + f * (xs[k + 1] - xs[k]), ys[k] + f * (ys[k + 1] - ys[k])
            scene.item(kinds[i], x, y - 0.35 * scene.diameter(y), rng.uniform(0.85, 1.0))
            i += 1
            pos += scene.diameter(y) * rng.uniform(1.05, 1.7)
        else:
            s += seglen[k]
            k += 1

    def paint(dc, dm):
        rail = [(x, y + 0.45 * t) for x, y in pts]
        for dd, fill in ((dc, (70, 80, 92)), (dm, 255)):
            dd.line(rail, fill=fill, width=max(t // 3, 3), joint="curve")
    scene.occlude(paint)


def degrade(canvas, quality=88):
    canvas = canvas.filter(ImageFilter.GaussianBlur(0.4))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def machine(scene, x, base_y, width):
    """A foreground machine (tank or gearbox) standing at base_y; it hides what is behind it."""
    rng = scene.rng
    hgt = width * rng.uniform(0.6, 1.1)
    col = _shade((int(rng.integers(90, 140)), int(rng.integers(105, 145)), int(rng.integers(120, 165))), 1.0)
    d = scene.diameter(base_y)

    def paint(dc, dm):
        box = [x, base_y - hgt, x + width, base_y]
        for dd, fill in ((dc, col), (dm, 255)):
            dd.rectangle(box, fill=fill)
        dc.rectangle(box, outline=OUTLINE, width=2)
        for ry in (base_y - hgt + d / 2, base_y - d / 2):
            for rx in np.arange(x + d / 2, x + width, d):
                dc.ellipse([rx - 1.5, ry - 1.5, rx + 1.5, ry + 1.5], fill=_shade(col, 0.6))
        if rng.random() < 0.6:  # dial or gear
            r = min(width, hgt) * rng.uniform(0.15, 0.3)
            cx, cy = x + width * rng.uniform(0.3, 0.7), base_y - hgt * rng.uniform(0.3, 0.7)
            dc.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 190, 160), outline=OUTLINE, width=2)
            dc.line([(cx, cy), (cx + 0.8 * r, cy - 0.4 * r)], fill=OUTLINE, width=2)
    scene.occlude(paint)


def debris(scene, y, n):
    """Small non-ball bits near a row's baseline (nuts, chips, sticks): clutter at ball scale."""
    rng, draw = scene.rng, ImageDraw.Draw(scene.canvas)
    for _ in range(n):
        x, yy = rng.uniform(0, scene.w), y + rng.normal(0, 0.6 * scene.diameter(y))
        d = scene.diameter(yy) * rng.uniform(0.3, 0.8)
        col = _shade((int(rng.integers(90, 200)), int(rng.integers(70, 150)), int(rng.integers(40, 110))), 1.0)
        if rng.random() < 0.6:
            draw.ellipse([x - d / 2, yy - d / 3, x + d / 2, yy + d / 3], fill=col, outline=OUTLINE, width=1)
        else:
            a = rng.uniform(0, math.pi)
            draw.line([(x, yy), (x + 1.5 * d * math.cos(a), yy + 1.5 * d * math.sin(a))], fill=col,
                      width=max(int(d / 3), 1))


def make_scene(seed, width=1024, height=576):
    """Draw one scene; returns (jpeg bytes, items with visibility, ground-truth baseballs).

    Containers stand in rows from the top of the image (far, small) to the bottom (near, large);
    each row is drawn after the one behind it, so its containers hide the lower parts of the
    containers and heaps behind.
    """
    rng = np.random.default_rng([seed, 2026])
    scene = Scene(width, height, d_top=rng.uniform(8.0, 10.0), d_bottom=rng.uniform(18, 22), rng=rng)
    rows, y = [], rng.uniform(0.07, 0.1) * height
    while y < 1.08 * height:
        rows.append(y)
        y += rng.uniform(3.4, 5.4) * scene.diameter(y)
    floor_at = rng.uniform(0.4, 0.6) * height
    shelves = [r for r in rows if r < floor_at]
    backdrop(scene, shelves)
    machinery(scene, int(rng.integers(18, 30)))
    for y in rows:
        d = scene.diameter(y)
        on_floor = y >= floor_at
        x = rng.uniform(-3, 0) * d
        while x < width + 2 * d:
            wdt = rng.uniform(2.5, 5.0) * d
            r = rng.random()
            if r < 0.28:
                pass  # gap: machinery behind stays visible
            elif r < 0.36:
                machine(scene, x, y, wdt * rng.uniform(1.2, 2.2))
            elif on_floor and r < 0.5:
                pile(scene, x + wdt / 2, y - rng.uniform(0.5, 1.5) * d, wdt * rng.uniform(0.5, 0.9),
                     rng.uniform(1.0, 2.5) * d)
            elif on_floor and r < 0.58:
                conveyor(scene, x, y, rng.uniform(10, 26) * d, rng.uniform(-0.35, 0.35), rng.uniform(-2.5, 2.5) * d)
            else:
                style = str(rng.choice(["bucket", "bucket", "bucket", "bucket", "crate", "barrel"]))
                bucket(scene, x + wdt / 2, y + rng.uniform(-0.3, 0.3) * d, wdt * (1.3 if style == "barrel" else 1.0),
                       style)
            x += wdt + rng.uniform(-0.6, 1.2) * d
        debris(scene, y, int(rng.integers(10, 30)))
        for _ in range(int(rng.integers(0, 8))):  # loose single balls in front of the row
            yy = y + rng.uniform(0.2, 1.5) * d
            scene.item(scene.kinds(1)[0], rng.uniform(0, width), yy, rng.uniform(0.8, 1.0))
    jpeg = degrade(scene.canvas)
    counts = np.bincount(scene.label[scene.label >= 0].ravel(), minlength=len(scene.items))
    for i, it in enumerate(scene.items):
        it["visible"] = float(counts[i] / max(it["area"], 1))
    gt = [dict(it, index=i) for i, it in enumerate(scene.items)
          if it["kind"] == "baseball" and it["visible"] >= VISIBLE_MIN
          and 0 <= it["x"] < width and 0 <= it["y"] < height]
    return jpeg, scene.items, gt
