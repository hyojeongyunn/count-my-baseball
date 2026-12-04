"""Peaks of a score map ("terrain") by 0-dimensional persistence, for the localisation analysis.

The question this answers: can individual instances be read off a dense score map as peaks?
`persistence` returns every local maximum with its birth (height) and death (the level at which
it merges into a higher peak) over superlevel sets, 8-neighbourhood. `plateau_count` picks the
number of peaks that stays constant over the longest interval of persistence thresholds on a
log scale, so no threshold is set by hand. `max_balls` is the geometric bound on how many balls
of a given spacing fit in a region at hexagonal packing; a peak count above it cannot be a count
of balls.
"""
import math

import numpy as np


def persistence(f):
    """Peaks of f as rows (row, col, birth, death), one per local maximum (union-find)."""
    h, w = f.shape
    flat = np.asarray(f, np.float64).ravel()
    order = np.argsort(-flat, kind="stable")
    parent = np.full(h * w, -1)
    peak_of = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    out = []
    for idx in order:
        r, c = divmod(int(idx), w)
        roots = set()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < h and 0 <= cc < w and parent[rr * w + cc] != -1:
                    roots.add(find(rr * w + cc))
        if not roots:
            parent[idx] = idx
            peak_of[idx] = idx
            continue
        main = max(roots, key=lambda x: flat[peak_of[x]])
        parent[idx] = main
        for rt in roots - {main}:
            p = peak_of[rt]
            out.append((p // w, p % w, flat[p], flat[idx]))
            parent[rt] = main
    for rt in {find(i) for i in range(h * w)}:
        p = peak_of[rt]
        out.append((p // w, p % w, flat[p], flat.min()))
    return np.array(out)


def plateau_count(pers):
    """(count, threshold): the peak count stable over the longest log-threshold interval (>= 2)."""
    p = np.sort(np.asarray(pers)[np.asarray(pers) > 0])[::-1]
    if len(p) < 3:
        return len(p), None
    floor = 1e-3 * p[0]
    best, best_len, tau = 0, -1.0, None
    for k in range(2, len(p) + 1):
        lo = max(p[k], floor) if k < len(p) else floor  # k = len(p): every peak is kept
        length = math.log(p[k - 1]) - math.log(lo)
        if length > best_len:
            best, best_len, tau = k, length, math.sqrt(p[k - 1] * lo)
        if k == len(p) or p[k] < floor:
            break
    return best, tau


def peaks(f):
    """Plateau-rule peaks of f: (count, rows of (row, col, birth, death) kept)."""
    pk = persistence(f)
    pers = pk[:, 2] - pk[:, 3]
    n, tau = plateau_count(pers)
    return n, (pk[pers >= tau] if tau is not None else pk[:0])


def max_balls(width, height, spacing):
    """Most ball centres of the given spacing that fit in a width x height region (hexagonal packing)."""
    return int(width * height / (spacing ** 2 * math.sqrt(3) / 2))
