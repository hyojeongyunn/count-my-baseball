"""Baseball map from dense features: prototype cosine, automatic threshold, ball spacing."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def otsu(values, bins=256):
    """Threshold that maximises the between-class variance of a 1-D sample."""
    hist, edges = np.histogram(np.asarray(values, np.float64).ravel(), bins=bins)
    p = hist / hist.sum()
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * mids)
    between = (m0[-1] * w0 - m0) ** 2 / np.clip(w0 * (1 - w0), 1e-12, None)
    return float(mids[np.argmax(between)])


def ball_spacing(grey, mask, rmax=60):
    """Nearest-neighbour peak of the radially averaged autocorrelation inside the mask.

    The profile falls from 1 to its first dip at r0 (the gap between neighbours, ~0.6
    diameters); the first neighbour shell is the highest point in [r0, 2.5 r0], a window that
    stops before the second shell (>= 1.7 diameters at hexagonal packing). The dip is found on
    a 3-tap smoothed profile so single-pixel ripples do not count. In a field of round objects
    this is the centre-to-centre distance of neighbours, about one diameter in a pile.
    Returns (spacing_px, profile).
    """
    if mask.sum() < 4:
        raise ValueError("mask too small to measure spacing")
    g = np.where(mask, grey - grey[mask].mean(), 0.0)
    shape = [2 * s for s in g.shape]
    num = np.fft.irfft2(np.abs(np.fft.rfft2(g, shape)) ** 2, shape)
    den = np.fft.irfft2(np.abs(np.fft.rfft2(mask.astype(float), shape)) ** 2, shape)
    ac = np.fft.fftshift(num / np.clip(den, 1, None))
    cy, cx = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    rr = np.hypot(yy - cy, xx - cx).round().astype(int)
    prof = np.bincount(rr.ravel(), ac.ravel())[:rmax + 1] / np.bincount(rr.ravel())[:rmax + 1]
    prof = prof / prof[0]
    smooth = np.convolve(prof, np.ones(3) / 3, mode="same")
    dips = [i for i in range(2, rmax - 1) if smooth[i] <= smooth[i - 1] and smooth[i] < smooth[i + 1]]
    if not dips:
        raise ValueError("autocorrelation has no dip; no object scale")
    r0 = dips[0]
    hi = min(int(2.5 * r0), rmax)
    return int(r0 + np.argmax(prof[r0:hi + 1])), prof


def prototype(feat, points, px_per_patch):
    """Mean L2-normalised feature at image points (x, y)."""
    gh, gw, _ = feat.shape
    vecs = [feat[min(int(y // px_per_patch), gh - 1), min(int(x // px_per_patch), gw - 1)] for x, y in points]
    if not vecs:
        raise ValueError("no seed points")
    proto = np.mean(vecs, axis=0)
    return proto / np.linalg.norm(proto)


def near(shape, points, half):
    """Boolean mask of the squares of side 2*half around the points (x, y)."""
    m = np.zeros(shape, bool)
    for x, y in points:
        m[max(0, int(y - half)):max(0, int(y + half)), max(0, int(x - half)):max(0, int(x + half))] = True
    return m


def locate(feat, seeds, image_size, px_per_patch, grey, refine_rounds=0, spacing_window=64):
    """Cosine map to the seed prototype, Otsu core mask, spacing, and mask dilated by spacing/2.

    The spacing is measured on the core within `spacing_window` px of the seeds (the objects the
    labeller named baseballs), not on the whole core: where the core also covers heaps of other
    kinds, their brightness differences swamp the ball-scale ripple.
    """
    proto = prototype(feat, seeds, px_per_patch)
    for _ in range(refine_rounds + 1):
        sim = feat @ proto
        thr = otsu(sim)
        above = sim >= thr
        if refine_rounds:
            proto = feat[above].mean(0)
            proto /= np.linalg.norm(proto)
    w, h = image_size
    sim_img = np.asarray(Image.fromarray(sim.astype(np.float32)).resize((w, h), Image.BILINEAR))
    core = sim_img >= thr
    spacing, profile = ball_spacing(grey, core & near(core.shape, seeds, spacing_window))
    mask = ndi.binary_dilation(core, iterations=max(spacing // 2, 1))
    return {"sim": sim, "threshold": thr, "core": core, "mask": mask, "spacing": spacing,
            "profile": profile, "prototype": proto}
