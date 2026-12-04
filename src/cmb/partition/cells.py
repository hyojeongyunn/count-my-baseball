"""Ownership cells: a disjoint grid of core boxes over the located area.

A ball belongs to the cell that contains its centre, so every ball has exactly one owner no
matter how tightly the balls are packed (no cut lines between objects are needed).
"""
import math

HEX_AREA = math.sqrt(3) / 2  # image area per ball at hexagonal packing, in diameter^2


def cell_side(k, spacing):
    """Largest square that holds at most K ball centres at hexagonal packing density."""
    return max(int(round(spacing * math.sqrt(k * HEX_AREA))), 1)


def grid_cells(mask, side, offset=(0, 0)):
    """Core boxes (x0, y0, x1, y1) of a grid shifted by `offset` that touch the mask.

    Boxes are clipped to the image, so together they tile the image exactly once.
    """
    h, w = mask.shape
    ox, oy = offset[0] % side, offset[1] % side
    xs = sorted({0, *range(ox, w, side)} - {w})
    ys = sorted({0, *range(oy, h, side)} - {h})
    boxes = []
    for i, y0 in enumerate(ys):
        y1 = ys[i + 1] if i + 1 < len(ys) else h
        for j, x0 in enumerate(xs):
            x1 = xs[j + 1] if j + 1 < len(xs) else w
            if mask[y0:y1, x0:x1].any():
                boxes.append((x0, y0, x1, y1))
    return boxes


def inside(box, x, y):
    return box[0] <= x < box[2] and box[1] <= y < box[3]
