"""Naming single objects: candidate crops, gridded sheets, MLLM labels, seeds and exemplars.

No crop is picked by hand. Seed candidates are the patches closest to k-means centroids of the
dense features (spatially spread); the MLLM names the object at each candidate's centre in
gridded sheets (one question per object, the kind of question MLLMs answer reliably). The same
sheets carry the verifier's questions about counted points.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageDraw

from ..mllm.claude import image_block, text_block
from .calls import transient
from .prompts import LABEL_PROMPT, LABELS, LABELS_SCHEMA
from .query import png

BALL_LABELS = ("tennis_ball", "golf_ball", "softball", "basketball", "other_ball")


def candidates(feat, px_per_patch, k=32, per_cluster=3, min_dist=32, seed=0):
    """Up to k*per_cluster image points (x, y, cluster) near the centroids, >= min_dist apart."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    gh, gw, c = feat.shape
    x = feat.reshape(-1, c)
    z = PCA(n_components=min(64, c), random_state=seed).fit_transform(x)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(z)
    dist = np.linalg.norm(z - km.cluster_centers_[km.labels_], axis=1)
    out = []
    for cl in range(k):
        idx = np.nonzero(km.labels_ == cl)[0]
        picked = []
        for i in idx[np.argsort(dist[idx])]:
            r, cc = divmod(int(i), gw)
            pt = ((cc + 0.5) * px_per_patch, (r + 0.5) * px_per_patch)
            if all(np.hypot(pt[0] - q[0], pt[1] - q[1]) >= min_dist for q in picked):
                picked.append(pt)
            if len(picked) == per_cluster:
                break
        out += [(x_, y_, cl) for x_, y_ in picked]
    return out


def crop(image, x, y, side, scale):
    """Square crop centred on (x, y), grey outside the image, enlarged by `scale`."""
    h = side / 2
    box = tuple(int(round(v)) for v in (x - h, y - h, x + h, y + h))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (128, 128, 128))
    W, H = image.size
    inner = (max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H))
    canvas.paste(image.crop(inner), (inner[0] - box[0], inner[1] - box[1]))
    return canvas.resize((int(round(canvas.width * scale)), int(round(canvas.height * scale))), Image.LANCZOS)


def sheet(tiles, first_index, cols=6):
    """Grid of tiles with an index under each and magenta ticks pointing at each tile centre."""
    t = tiles[0].width
    pad, label_h = 10, 26
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * (t + pad) + pad, rows * (t + pad + label_h) + pad), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (t + pad), pad + r * (t + pad + label_h)
        img.paste(tile, (x0, y0))
        m, tick = t // 2, max(t // 12, 6)
        for a, b in (((x0 + m, y0), (x0 + m, y0 + tick)), ((x0 + m, y0 + t - tick), (x0 + m, y0 + t)),
                     ((x0, y0 + m), (x0 + tick, y0 + m)), ((x0 + t - tick, y0 + m), (x0 + t, y0 + m))):
            draw.line([a, b], fill=(255, 0, 255), width=3)
        draw.text((x0 + m - 8, y0 + t + 4), str(first_index + i), fill=(0, 0, 0), font_size=18)
    return img


def context_tile(image, x, y, spacing, px=240, wide_ratio=6.0, tight_ratio=2.5):
    """A wide view and a close-up of the same location, side by side, both centred on (x, y).

    Ticks on every panel border point at the centre; in the wide view four short marks also
    surround the centre, leaving a gap of 0.6 ball spacings so they never cover the object.
    """
    panels = []
    for ratio in (wide_ratio, tight_ratio):
        side = ratio * spacing
        panels.append(crop(image, x, y, side, px / side).resize((px, px), Image.LANCZOS))
    gap = 8
    out = Image.new("RGB", (2 * px + gap, px), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    m, tick = px // 2, max(px // 12, 6)
    for k, panel in enumerate(panels):
        x0 = k * (px + gap)
        out.paste(panel, (x0, 0))
        for a, b in (((x0 + m, 0), (x0 + m, tick)), ((x0 + m, px - tick), (x0 + m, px)),
                     ((x0, m), (x0 + tick, m)), ((x0 + px - tick, m), (x0 + px, m))):
            draw.line([a, b], fill=(255, 0, 255), width=3)
    r, ln = 0.6 * px / wide_ratio, max(px // 24, 6)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        draw.line([(m + dx * r, m + dy * r), (m + dx * (r + ln), m + dy * (r + ln))], fill=(255, 0, 255), width=2)
    return out


def plain_sheet(tiles, first_index, cols=2):
    """Grid of tiles (any aspect) with an index under each; the tiles carry their own marks."""
    tw, th = tiles[0].size
    pad, label_h = 24, 26
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + label_h) + pad), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (tw + pad), pad + r * (th + pad + label_h)
        img.paste(tile, (x0, y0))
        draw.rectangle([x0 - 5, y0 - 5, x0 + tw + 4, y0 + th + label_h], outline=(150, 150, 150), width=1)
        draw.text((x0 + tw // 2 - 8, y0 + th + 4), str(first_index + i), fill=(0, 0, 0), font_size=18)
    return img


def parse_labels(text, indices):
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        raise ValueError("labels must be a list")
    out = {}
    for item in data["labels"]:
        i, label = item["index"], item["label"]
        if type(i) is not int or i not in indices or i in out or label not in LABELS:
            raise ValueError("bad or repeated label entry")
        out[i] = label
    if set(out) != set(indices):
        raise ValueError("missing label entries")
    return out


def label_tiles(tiles, labeler, cfg, client, budget, sheet_dir, raw_dir, per=24, cols=6, workers=8, log=print,
                prompt=LABEL_PROMPT, make_sheet=None):
    """Label every tile (the object at the tile centre) with one labeller; returns {tile index: label}.

    Sheets are saved once in `sheet_dir` and reused by later labellers. Transient API errors are
    retried with backoff (each attempt in the ledger); an invalid sheet answer leaves its tiles
    unlabelled and is logged, never re-asked. `make_sheet(tiles, first_index, cols)` and `prompt`
    default to the square-crop sheet with centre ticks; `labeler["name"]` (default: the model id)
    names the raw answers.
    """
    make_sheet = make_sheet or sheet
    sheet_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(tiles), per))
    for s in starts:
        path = sheet_dir / f"sheet_{s // per:03d}.png"
        if not path.exists():
            make_sheet(tiles[s:s + per], s, cols=cols).save(path)

    def one(s):
        page = Image.open(sheet_dir / f"sheet_{s // per:03d}.png")
        name = f"{labeler.get('name', labeler['id'])}_{s // per:03d}"
        for attempt in range(5):
            reserved = budget.reserve(labeler, cfg["max_tokens"])
            try:
                text, stop = client.request([image_block(png(page)), text_block(prompt)], LABELS_SCHEMA,
                                            labeler, cfg, raw_dir / f"{name}.json", name)
                break
            except Exception as exc:
                if not transient(exc) or attempt == 4:
                    raise
            finally:
                budget.release(reserved)
            time.sleep(min(120, 15 * 2 ** attempt))
        if stop != "end_turn":
            raise ValueError(stop)
        return parse_labels(text, set(range(s, min(s + per, len(tiles)))))

    labels = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, s): s for s in starts}
        for fut in as_completed(futures):
            try:
                labels.update(fut.result())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                log(f"{labeler['id']} sheet {futures[fut] // per}: invalid ({type(exc).__name__}); tiles unlabelled")
    return labels


def choose(cands, labels, sim, px_per_patch, n_pos=4, n_neg=5, min_dist=24):
    """Positives: baseball-labelled candidates with the highest prototype cosine, spread out.
    Negatives: one candidate per other-ball label, then more by order, up to n_neg."""
    gh, gw = sim.shape

    def score(c):
        return sim[min(int(c[1] // px_per_patch), gh - 1), min(int(c[0] // px_per_patch), gw - 1)]

    pos = []
    for i in sorted((i for i in labels if labels[i] == "baseball"), key=lambda i: -score(cands[i])):
        if all(np.hypot(cands[i][0] - cands[j][0], cands[i][1] - cands[j][1]) >= min_dist for j in pos):
            pos.append(i)
        if len(pos) == n_pos:
            break
    neg, seen = [], set()
    others = [i for i in sorted(labels) if labels[i] in BALL_LABELS]
    for i in others:
        if labels[i] not in seen:
            neg.append(i)
            seen.add(labels[i])
    for i in others:
        if len(neg) >= n_neg:
            break
        if i not in neg:
            neg.append(i)
    return pos, neg[:n_neg]
