"""Query images for one cell: core plus context margin, enlarged, core outlined.

`Query.to_image` maps normalized points on the query image back to original pixels, so every
answer can be drawn on the target and checked against the core box.
"""
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

OUTLINE = (255, 0, 255)  # magenta: absent from the target and from the synthetic sprites
MAX_SIDE = 1568          # longest side the hosted API accepts without resizing


@dataclass
class Query:
    image: Image.Image
    core: tuple            # core box in original pixels
    context: tuple         # context box in original pixels (may extend past the image)
    scale: float           # query pixels per original pixel

    def to_image(self, x, y):
        """Normalized query coordinates -> original pixel coordinates."""
        cx0, cy0, cx1, cy1 = self.context
        return cx0 + x * (cx1 - cx0), cy0 + y * (cy1 - cy0)

    def png(self):
        buf = io.BytesIO()
        self.image.save(buf, format="PNG")
        return buf.getvalue()


def render(image, core, margin, scale, outline=True, dim=None):
    """Crop core + margin (padded with grey outside the image), enlarge, outline the core.

    `dim` is an optional boolean mask in original pixels; pixels outside it are darkened.
    """
    x0, y0, x1, y1 = core
    context = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    w, h = context[2] - context[0], context[3] - context[1]
    scale = min(scale, MAX_SIDE / max(w, h))
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    canvas.paste(image.crop(context), (0, 0))  # PIL pads out-of-range areas with black
    arr = np.asarray(canvas).copy()
    W, H = image.size
    valid = np.zeros((h, w), bool)
    vy0, vy1 = max(context[1], 0), min(context[3], H)
    vx0, vx1 = max(context[0], 0), min(context[2], W)
    valid[vy0 - context[1]:vy1 - context[1], vx0 - context[0]:vx1 - context[0]] = True
    arr[~valid] = 128
    if dim is not None:
        keep = np.zeros((h, w), bool)
        keep[vy0 - context[1]:vy1 - context[1], vx0 - context[0]:vx1 - context[0]] = dim[vy0:vy1, vx0:vx1]
        arr[valid & ~keep] = (arr[valid & ~keep] * 0.35 + 30).astype(np.uint8)
    out = Image.fromarray(arr).resize((max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)), Image.LANCZOS)
    sx, sy = out.width / w, out.height / h
    if outline:
        lw = max(int(round(scale / 3)), 2)
        ImageDraw.Draw(out).rectangle(
            [margin * sx - lw, margin * sy - lw, (margin + x1 - x0) * sx + lw - 1, (margin + y1 - y0) * sy + lw - 1],
            outline=OUTLINE, width=lw)
    return Query(out, core, context, sx)
