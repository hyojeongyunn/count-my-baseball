"""Procedural synthetic cells with exact baseball centres, for measuring the reliable range K.

Every pixel is drawn here: no target or external image is used. Sprites imitate the flat,
outlined illustration style of the target: a shaded disc, a dark outline and class markings
(red stitching for baseballs and softballs, white seams for tennis balls, dimples for golf
balls, black lines for basketballs, plain colour for other balls).

`hard=True` adds what the clean cells lack compared with the target: wider size spread
(perspective), shadowed balls, faint stitching, background clutter, occluders drawn over the
balls (bucket rims, planks), a slight blur and a JPEG round trip at the target's quality (95).
Occluded pixels are removed from the visibility ground truth.
"""
import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DISTRACTORS = ("tennis_ball", "golf_ball", "softball", "basketball", "plain_ball")
# pastel balls, white balls without stitching and eggs appear only in the scenes (cmb.data.scene)
SIZE_RATIO = {"baseball": 1.0, "tennis_ball": 0.95, "golf_ball": 0.75, "softball": 1.2,
              "basketball": 1.6, "plain_ball": 1.0, "pastel_ball": 0.7, "white_ball": 1.0, "egg": 0.9}
SUPER = 8
VISIBLE_MIN = 0.25  # a ball is in the ground truth if at least this fraction of its disc is visible
HEX_AREA = math.sqrt(3) / 2  # area per ball at hexagonal packing, in units of diameter^2


def _shaded_disc(size, rgb, rng):
    """RGBA array of a disc lit from the upper left, with a dark outline."""
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    c = size / 2
    r = np.hypot(xx - c, yy - c) / c
    inside = r <= 1
    light = np.hypot(xx - 0.35 * size, yy - 0.32 * size) / size
    shade = np.clip(1.08 - 0.55 * light, 0.55, 1.08)[..., None]
    out = np.zeros((size, size, 4), np.float32)
    out[..., :3] = np.clip(np.array(rgb, np.float32) * shade, 0, 255)
    edge = (r > 0.92) & inside
    out[edge, :3] = np.array(rgb, np.float32) * 0.28
    out[..., 3] = inside * 255
    return out


def _seam_points(size, side, inset=0.0):
    """Points of a baseball-style seam: an arc of a circle centred outside the ball."""
    c = size / 2
    r = c * 0.92
    cx = c + side * 1.05 * r
    rr = 0.78 * r + inset
    pts = []
    for t in np.linspace(-math.pi, math.pi, 240):
        x, y = cx + rr * math.cos(t), c + rr * math.sin(t)
        if math.hypot(x - c, y - c) < 0.86 * r:
            pts.append((x, y))
    return pts


def _draw_seams(draw, size, color, width, ticks):
    for side in (-1, 1):
        pts = _seam_points(size, side)
        if len(pts) > 1:
            draw.line(pts, fill=color, width=width, joint="curve")
        if ticks:
            for x, y in pts[::10]:
                ang = math.atan2(y - size / 2, x - (size / 2 + side * 1.05 * size / 2 * 0.92))
                dx, dy = math.cos(ang) * width * 1.6, math.sin(ang) * width * 1.6
                draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=color, width=max(width // 2, 1))


def sprite(kind, diameter, rng, shade=1.0, faint=False):
    """RGBA sprite of the given kind and pixel diameter, randomly rotated.

    `shade` < 1 darkens the ball (in shadow); `faint` draws thin, washed-out stitching.
    """
    size = max(int(round(diameter * SUPER)), SUPER * 4)
    if kind == "baseball":
        rgb = (244, 238, 224) if rng.random() < 0.6 else (236, 226, 205)
    elif kind == "tennis_ball":
        rgb = (205, 222, 62)
    elif kind == "golf_ball":
        rgb = (246, 246, 246)
    elif kind == "softball":
        rgb = (238, 222, 70)
    elif kind == "basketball":
        rgb = (222, 112, 40)
    elif kind == "plain_ball":
        rgb = [(205, 45, 45), (45, 90, 200), (60, 160, 70), (140, 60, 170), (240, 150, 40)][rng.integers(5)]
    elif kind == "pastel_ball":
        rgb = [(236, 192, 200), (184, 206, 230), (192, 226, 202), (240, 230, 184), (212, 198, 232)][rng.integers(5)]
    elif kind == "white_ball":
        rgb = (244, 238, 224) if rng.random() < 0.6 else (236, 226, 205)
    elif kind == "egg":
        rgb = (238, 226, 204)
    else:
        raise ValueError(kind)
    rgb = tuple(int(c * shade) for c in rgb)
    img = Image.fromarray(_shaded_disc(size, rgb, rng).astype(np.uint8), "RGBA")
    draw = ImageDraw.Draw(img)
    w = max(size // 30, 2)
    if kind in ("baseball", "softball"):
        red = (196, 32, 36) if not faint else tuple(int(0.45 * a + 0.55 * b) for a, b in zip((196, 32, 36), rgb))
        _draw_seams(draw, size, tuple(int(c * shade) for c in red), max(w // 2, 1) if faint else w, ticks=True)
    elif kind == "tennis_ball":
        _draw_seams(draw, size, (250, 250, 240), w * 2, ticks=False)
    elif kind == "golf_ball":
        step = size / 7
        for gy in np.arange(step, size, step):
            for gx in np.arange(step, size, step):
                if math.hypot(gx - size / 2, gy - size / 2) < size * 0.4:
                    draw.ellipse([gx - w, gy - w, gx + w, gy + w], fill=(200, 200, 205))
    elif kind == "basketball":
        c = size / 2
        draw.line([(c, size * 0.05), (c, size * 0.95)], fill=(30, 20, 15), width=w)
        draw.line([(size * 0.05, c), (size * 0.95, c)], fill=(30, 20, 15), width=w)
        _draw_seams(draw, size, (30, 20, 15), w, ticks=False)
    img = img.rotate(float(rng.uniform(0, 360)), resample=Image.BICUBIC)
    mask = Image.fromarray((_shaded_disc(size, (0, 0, 0), rng)[..., 3]).astype(np.uint8))
    img.putalpha(mask)
    d = max(int(round(diameter)), 4)
    if kind == "egg":  # an oval, not a ball
        return img.resize((d, max(int(round(0.72 * d)), 3)), Image.LANCZOS).rotate(
            float(rng.uniform(0, 180)), resample=Image.BICUBIC, expand=True)
    return img.resize((d, d), Image.LANCZOS)


def background(width, height, rng):
    """Procedural wood, metal or dark backdrop (no target pixels)."""
    kind = rng.integers(3)
    yy, xx = np.mgrid[0:height, 0:width]
    noise = rng.normal(0, 1, (height, width))
    if kind == 0:  # wood planks
        base = np.array([150, 105, 62], np.float32)
        plank = (yy // max(height // rng.integers(3, 7), 6)) % 2
        img = base * (0.85 + 0.12 * plank[..., None]) + 10 * noise[..., None]
    elif kind == 1:  # metal
        base = np.array([108, 122, 132], np.float32)
        img = base * (0.8 + 0.3 * (xx / max(width, 1)))[..., None] + 8 * noise[..., None]
    else:  # dark interior
        base = np.array([62, 50, 42], np.float32)
        img = base + 12 * noise[..., None]
    img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return img.filter(ImageFilter.GaussianBlur(0.8))


def _clutter(canvas, rng, diameter):
    """Muted non-ball shapes behind the balls (boxes, poles, crates)."""
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    for _ in range(int(w * h / (3 * diameter) ** 2)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a, b = rng.uniform(0.5, 3) * diameter, rng.uniform(0.3, 2) * diameter
        col = tuple(int(v) for v in rng.integers(40, 150, 3))
        if rng.random() < 0.5:
            draw.rectangle([x, y, x + a, y + b], fill=col, outline=(25, 20, 18), width=1)
        else:
            draw.line([(x, y), (x + a, y + b)], fill=col, width=max(int(diameter / 5), 1))


def _occluders(canvas, label, rng, diameter):
    """Bucket rims and planks drawn over the balls; covered pixels leave the ground truth."""
    w, h = canvas.size
    occ = Image.new("L", (w, h), 0)
    draws = (ImageDraw.Draw(canvas), ImageDraw.Draw(occ))
    for _ in range(max(1, int(round(w * h / (5 * diameter) ** 2)))):
        if rng.random() < 0.5:  # bucket rim: thick elliptical arc
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            rx, ry = rng.uniform(1.5, 4) * diameter, rng.uniform(0.6, 1.5) * diameter
            start = float(rng.uniform(0, 360))
            for d, col in zip(draws, ((96, 116, 132), 255)):
                d.arc([cx - rx, cy - ry, cx + rx, cy + ry], start, start + 180, fill=col,
                      width=max(int(0.35 * diameter), 2))
        else:  # plank
            x, y = rng.uniform(-diameter, w), rng.uniform(0, h)
            a, b = rng.uniform(2, 6) * diameter, rng.uniform(0.3, 0.7) * diameter
            for d, col in zip(draws, ((132, 92, 55), 255)):
                d.rectangle([x, y, x + a, y + b], fill=col)
    label[np.asarray(occ) > 0] = -1


def _degrade(canvas):
    canvas = canvas.filter(ImageFilter.GaussianBlur(0.5))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=95)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _positions(layout, n, width, height, diameter, rng):
    if layout == "scattered":
        pts, tries = [], 0
        while len(pts) < n and tries < 20000:
            p = rng.uniform([0, 0], [width, height])
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 1.05 * diameter for q in pts):
                pts.append(p)
            tries += 1
        return np.array(pts).reshape(-1, 2)
    if layout == "piled":
        s = 0.86 * diameter
        rows = np.arange(-s, height + s, s * HEX_AREA)
        lattice = [(x + (i % 2) * s / 2, y) for i, y in enumerate(rows) for x in np.arange(-s, width + s, s)]
        lattice = np.array(lattice) + rng.normal(0, 0.12 * diameter, (len(lattice), 2))
        keep = rng.permutation(len(lattice))[:n]
        return lattice[keep]
    raise ValueError(layout)


def cell_scene(n_core, layout, distractor_ratio, diameter, margin, rng, max_tries=60, hard=False):
    """Render a cell (core plus margin) whose core holds exactly n_core visible baseball centres.

    The core side follows the layout density: hexagonal packing for piles, a third of it for
    scattered balls. Returns (image, core_box, balls, gt) with balls as dicts in image pixels.
    """
    density = 1.0 if layout == "piled" else 0.33
    core = int(round(diameter * math.sqrt(max(n_core, 1) * HEX_AREA / density)))
    size = core + 2 * margin
    core_box = (margin, margin, margin + core, margin + core)
    expected = max(n_core, 0.5) * (size / core) ** 2 / max(1 - distractor_ratio, 0.05)
    best = None
    for attempt in range(max_tries):
        n_all = max(int(round(expected * rng.uniform(0.85, 1.15))), 0)
        pts = _positions(layout, n_all, size, size, diameter, rng)
        kinds = ["baseball" if rng.random() >= distractor_ratio else DISTRACTORS[rng.integers(len(DISTRACTORS))]
                 for _ in range(len(pts))]
        order = np.argsort(pts[:, 1]) if len(pts) else []
        canvas = background(size, size, rng)
        if hard:
            _clutter(canvas, rng, diameter)
        label = np.full((size, size), -1, np.int32)
        balls = []
        for idx in order:
            kind = kinds[idx]
            spread = (0.75, 1.25) if hard else (0.9, 1.1)
            dia = diameter * SIZE_RATIO[kind] * rng.uniform(*spread)
            sp = sprite(kind, dia, rng, shade=rng.uniform(0.65, 1.0) if hard else 1.0,
                        faint=hard and kind == "baseball" and rng.random() < 0.35)
            x0, y0 = int(round(pts[idx, 0] - sp.width / 2)), int(round(pts[idx, 1] - sp.height / 2))
            canvas.paste(sp, (x0, y0), sp)
            a = np.asarray(sp)[..., 3] > 127
            ys, xs = np.nonzero(a)
            ys, xs = ys + y0, xs + x0
            ok = (ys >= 0) & (ys < size) & (xs >= 0) & (xs < size)
            label[ys[ok], xs[ok]] = len(balls)
            balls.append({"kind": kind, "x": float(x0 + sp.width / 2), "y": float(y0 + sp.height / 2),
                          "diameter": float(sp.width), "area": int(a.sum())})
        if hard:
            _occluders(canvas, label, rng, diameter)
            canvas = _degrade(canvas)
        counts = np.bincount(label[label >= 0].ravel(), minlength=len(balls))
        for i, b in enumerate(balls):
            b["visible"] = float(counts[i] / max(b["area"], 1))
        gt = sum(b["kind"] == "baseball" and b["visible"] >= VISIBLE_MIN
                 and core_box[0] <= b["x"] < core_box[2] and core_box[1] <= b["y"] < core_box[3] for b in balls)
        if gt == n_core:
            return canvas, core_box, balls, gt
        if best is None or abs(gt - n_core) < abs(best[3] - n_core):
            best = (canvas, core_box, balls, gt)
        expected *= (n_core + 0.5) / (gt + 0.5)
    return best


def exemplar_sheet(diameter, scale, rng, n_pos=4, hard=False):
    """Positive and negative exemplar crops for synthetic cells, drawn like the cells."""
    def crop(kind):
        side = int(round(2 * diameter))
        bg = background(side, side, rng)
        if hard:
            _clutter(bg, rng, diameter)
        sp = sprite(kind, diameter * SIZE_RATIO[kind], rng, shade=rng.uniform(0.65, 1.0) if hard else 1.0,
                    faint=hard and kind == "baseball" and rng.random() < 0.35)
        bg.paste(sp, ((side - sp.width) // 2, (side - sp.height) // 2), sp)
        if hard:
            bg = _degrade(bg)
        return bg.resize((side * scale, side * scale), Image.LANCZOS)
    return [crop("baseball") for _ in range(n_pos)], [crop(k) for k in DISTRACTORS]
