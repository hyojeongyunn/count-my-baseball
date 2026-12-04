"""Figure: method overview. One region of the target followed through every step, drawn from
the runs' own artifacts; the layout, arrows and text are in paper/fig/overview.tex.

Usage: python scripts/figures/overview.py outputs/<stamp>_answer [--out paper/fig/overview]
Writes, for the region REGION (description only; no mark is edited):
  name_{0..3}.jpg  the crops the MLLM named, exactly as sent (centre ticks), one per label in
                   NAME_LABELS: of the candidates with that label, the one with the highest
                   prototype cosine
  map.jpg          the DINOv3 prototype cosine map (Blues, the whole image's range) with the
                   Otsu contour (orange) and the seeds inside the region (stars)
  profile.dat      the radially averaged autocorrelation (r, value), for pgfplots
  cells.jpg        the answer pass's cells that were asked (white), outside the mask nearly black;
                   the cell of count.jpg in magenta: the cell inside the region with the most
                   points (ties: lowest id)
  count.jpg        that cell's query as sent (its outline redrawn thicker for print), with the
                   points the MLLM returned
  verify_{0,1}.jpg context views of two candidates of the answer pass whose wide view lies inside
                   the image, each the one marked by the most of the 8 passes (ties: the first
                   from top to bottom): one in the region that the verifier names baseball, and
                   one anywhere that it names another kind of ball (a look-alike)
  answer.jpg       the answer's marks in the region
  data.tex         the labels and numbers the layout prints (\\def macros)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import yaml
from matplotlib import colormaps
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.count import exemplars as ex  # noqa: E402
from cmb.count.ensemble import accept  # noqa: E402
from cmb.partition.render import render  # noqa: E402

REGION = (0, 384, 176, 560)    # bottom left: a barrel and a pile of baseballs beside buckets of
                               # basketballs and tennis balls
S = 3                          # display scale of the region tiles
NAME_LABELS = ("baseball", "tennis_ball", "basketball", "not_ball")
PROPOSAL = (244, 114, 48)      # orange: a counter's points
MARK = (0, 230, 255)           # cyan: the answer's marks
SEED = (0, 213, 255)
OTSU = (232, 89, 12)
PRETTY = {"baseball": "baseball", "tennis_ball": "tennis ball", "basketball": "basketball",
          "golf_ball": "golf ball", "softball": "softball", "other_ball": "other ball", "not_ball": "not a ball"}


def ring(draw, x, y, r, color, w=3):
    draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=(0, 0, 0), width=w + 2)
    draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=w)


def star(draw, x, y, r, color):
    pts = []
    for k in range(10):
        a = np.pi / 2 + k * np.pi / 5
        rr = r if k % 2 == 0 else 0.45 * r
        pts.append((x + rr * np.cos(a), y - rr * np.sin(a)))
    draw.polygon(pts, fill=color, outline=(0, 0, 0), width=2)


def region_crop(image):
    x0, y0, x1, y1 = REGION
    return image.crop(REGION).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)


def to_region(x, y):
    return (x - REGION[0]) * S, (y - REGION[1]) * S


def inside(x, y):
    x0, y0, x1, y1 = REGION
    return x0 <= x < x1 and y0 <= y < y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="paper/fig/overview")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    e = cfg["ensemble"]
    det = json.loads((run / "detections.json").read_text())
    sel = json.loads((Path(e["selection_run"]) / "selection.json").read_text())["selected"]
    image = Image.open(cfg["image"]).convert("RGB")
    W, H = image.size
    loc_dir = Path(e["locate_run"])
    lcfg_loc = yaml.safe_load((loc_dir / "config.yaml").read_text())["locate"]
    loc = json.loads((loc_dir / "locate.json").read_text())
    m = np.load(loc_dir / "mask.npz")
    sim, thr, mask, d, prof = m["sim"], float(m["threshold"]), m["mask"], int(m["spacing"]), m["profile"]
    x0, y0, x1, y1 = REGION
    macros = {}

    # names: the crops as the MLLM saw them
    ppp = int(loc["px_per_patch"])
    cos = lambda c: float(sim[min(int(c["y"] // ppp), sim.shape[0] - 1), min(int(c["x"] // ppp), sim.shape[1] - 1)])  # noqa: E731
    side, tile = lcfg_loc["label_crop_px"], lcfg_loc["label_tile_px"]
    for k, lab in enumerate(NAME_LABELS):
        c = max((c for c in loc["candidates"] if c["label"] == lab), key=cos)
        t = ex.crop(image, c["x"], c["y"], side, tile / side)
        dt = ImageDraw.Draw(t)
        mid, tick = t.width // 2, max(t.width // 12, 6)
        for a, b in (((mid, 0), (mid, tick)), ((mid, t.height - tick), (mid, t.height)),
                     ((0, mid), (tick, mid)), ((t.width - tick, mid), (t.width, mid))):
            dt.line([a, b], fill=(255, 0, 255), width=3)
        t.resize((3 * tile, 3 * tile), Image.NEAREST).save(out / f"name_{k}.jpg", quality=94)
        macros[f"ovName{'ABCD'[k]}"] = PRETTY[lab]
    macros["ovNCands"] = str(len(loc["candidates"]))
    macros["ovNSeeds"] = str(len(loc["seeds"]))

    # the prototype map, at the whole image's colour range
    norm = (sim - sim.min()) / (sim.max() - sim.min())
    rgb = (colormaps["Blues"](norm)[..., :3] * 255).astype(np.uint8)
    up = ppp * S
    reg = rgb[y0 // ppp:y1 // ppp, x0 // ppp:x1 // ppp]
    big = np.kron(reg, np.ones((up, up, 1), np.uint8))
    above = np.kron(sim[y0 // ppp:y1 // ppp, x0 // ppp:x1 // ppp] > thr, np.ones((up, up), bool))
    edge = above & ~ndimage.binary_erosion(above, iterations=3, border_value=1)
    edge |= ~above & ndimage.binary_dilation(above, iterations=1) & ~ndimage.binary_erosion(~above, iterations=1, border_value=1)
    big[edge] = OTSU
    mp = Image.fromarray(big)
    dm = ImageDraw.Draw(mp)
    for sx, sy in loc["seeds"]:
        if inside(sx, sy):
            star(dm, *to_region(sx, sy), 30, SEED)
    mp.save(out / "map.jpg", quality=94)
    macros["ovThr"] = f"{thr:.2f}"

    # the spacing
    smooth = np.convolve(prof, np.ones(3) / 3, mode="same")
    r0 = next(i for i in range(2, len(prof) - 1) if smooth[i] <= smooth[i - 1] and smooth[i] < smooth[i + 1])
    (out / "profile.dat").write_text("r v\n" + "".join(f"{i} {v:.5f}\n" for i, v in enumerate(prof)))
    macros.update(ovRzero=str(r0), ovD=str(d), ovDval=f"{prof[d]:.5f}", ovRzeroVal=f"{prof[r0]:.5f}",
                  ovWinEnd=f"{min(2.5 * r0, len(prof) - 1):g}", ovRmax=str(len(prof) - 1))

    # the answer pass's cells and the cell shown
    ans_pass = e["target_passes"][sel["passes"][0]]
    lpc_dir = Path(ans_pass["run"])
    lcfg = yaml.safe_load((lpc_dir / "config.yaml").read_text())
    trials = json.loads((lpc_dir / "metrics.json").read_text())["trials"]
    rows = [r for r in trials if r["condition"] == ans_pass["condition"] and r["offset"] == ans_pass["offset"]
            and r["trial"] == 0 and r["status"] == "ok"]
    inner = [r for r in rows if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]
    cell = max(inner, key=lambda r: (r["count"], -r["cell"]))
    a = region_crop(image)
    arr = np.asarray(a).astype(float)
    dim = ~np.kron(mask[y0:y1, x0:x1], np.ones((S, S), bool))
    arr[dim] = arr[dim] * 0.1  # outside the area: nearly black, so it reads at print size
    a = Image.fromarray(arr.astype(np.uint8))
    da = ImageDraw.Draw(a)
    for r in rows:
        bx0, by0, bx1, by1 = r["box"]
        if bx1 > x0 and by1 > y0 and bx0 < x1 and by0 < y1:
            p, q = to_region(bx0, by0), to_region(bx1, by1)
            da.rectangle([p, (q[0] - 1, q[1] - 1)], outline=(255, 255, 255), width=2)
    p, q = to_region(*cell["box"][:2]), to_region(*cell["box"][2:])
    da.rectangle([p, q], outline=(255, 0, 255), width=7)
    a.save(out / "cells.jpg", quality=94)
    macros["ovCell"] = str(cell["box"][2] - cell["box"][0])
    for key, v in zip(("ovCellL", "ovCellT", "ovCellR", "ovCellB"), cell["box"]):
        frac = (v - (x0 if key in ("ovCellL", "ovCellR") else y0)) / (x1 - x0 if key in ("ovCellL", "ovCellR") else y1 - y0)
        macros[key] = f"{frac:.4f}"
    macros["ovCellPoints"] = str(cell["count"])

    # the query as sent, with its points
    margin = int(round(lcfg["margin_ratio"] * d))
    qr = render(image, tuple(cell["box"]), margin, lcfg["ball_px"] / d, outline=True)
    qimg = qr.image.copy()
    dq = ImageDraw.Draw(qimg)
    bw = cell["box"][2] - cell["box"][0]
    dq.rectangle([margin * qr.scale - 2, margin * qr.scale - 2, (margin + bw) * qr.scale + 2,
                  (margin + bw) * qr.scale + 2], outline=(255, 0, 255), width=5)
    for pt in cell["points"]:
        ring(dq, (pt["x"] - qr.context[0]) * qr.scale, (pt["y"] - qr.context[1]) * qr.scale,
             0.3 * lcfg["ball_px"], PROPOSAL, 4)
    qimg.save(out / "count.jpg", quality=94)

    # two verifier views
    cands = det["candidates"]
    labels = {v: {int(k): lab for k, lab in dd.items()} for v, dd in det["labels"].items()}
    keep = set(accept(cands, sel, labels))
    count = json.loads((run / "metrics.json").read_text())["answer"]["count"]
    assert len(keep) == count, (len(keep), count)
    verifier = sel["verifier"]
    vlab = det["labels"][verifier]
    passes = set(sel["passes"])
    half = e["wide_ratio"] * d / 2
    order = sorted((i for i, c in enumerate(cands) if passes & set(c["counters"])
                    and half <= c["x"] < W - half and half <= c["y"] < H - half),
                   key=lambda i: (cands[i]["y"], cands[i]["x"]))
    votes = lambda i: -len(cands[i]["counters"])  # noqa: E731
    pick = [min((i for i in order if vlab.get(str(i)) == "baseball" and inside(cands[i]["x"], cands[i]["y"])), key=votes),
            min((i for i in order if vlab.get(str(i)) in ex.BALL_LABELS), key=votes)]
    for k, i in enumerate(pick):
        ex.context_tile(image, cands[i]["x"], cands[i]["y"], d, e["tile_px"], e["wide_ratio"],
                        e["crop_ratio"]).save(out / f"verify_{k}.jpg", quality=94)
        macros[f"ovVerify{'AB'[k]}"] = PRETTY.get(vlab[str(i)], vlab[str(i)])
        macros[f"ovVotes{'AB'[k]}"] = str(len(cands[i]["counters"]))

    # the answer in the region
    ans = region_crop(image)
    dd_ = ImageDraw.Draw(ans)
    n_region = 0
    for i in keep:
        if inside(cands[i]["x"], cands[i]["y"]):
            ring(dd_, *to_region(cands[i]["x"], cands[i]["y"]), 0.36 * d * S, MARK, 3)
            n_region += 1
    ans.save(out / "answer.jpg", quality=94)
    macros["ovRegionMarks"] = str(n_region)
    macros["ovRegion"] = f"{x1 - x0}\\,$\\times$\\,{y1 - y0}"

    (out / "data.tex").write_text(
        "% generated by scripts/figures/overview.py; do not edit\n"
        + "".join(f"\\def\\{k}{{{v}}}\n" for k, v in sorted(macros.items())))
    print(f"cell {cell['cell']} box {cell['box']}: {cell['count']} points; verify {pick} "
          f"({[vlab[str(i)] for i in pick]}); {n_region} marks in the region; r0 {r0}, d {d}")


if __name__ == "__main__":
    main()
