"""Locate -> Partition -> Count on one image (the target or a procedural scene).

`run_locate` builds the seeds, the DINOv3 map, the area, the scale and the exemplars (all
automatic) once; `run_count` asks each counting condition cell by cell on two grid offsets.
"""
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..locate import dino
from ..locate.mask import locate
from ..mllm.claude import ClaudeClient
from ..partition.cells import cell_side, grid_cells
from ..partition.render import render
from ..runlog import Budget, log, make_run, write_cost
from . import exemplars as ex
from .calls import run_jobs
from .prompts import COUNT_SCHEMA, POINTS_SCHEMA
from .query import prefix


def run_locate(cfg, client=None):
    out = make_run(cfg, "locate", inputs=[cfg["image"]])
    image = Image.open(cfg["image"]).convert("RGB")
    lc = cfg["locate"]
    model, mean, std, device = dino.load(lc["dino_model"])
    log(out, f"DINOv3 on {device}")
    feat = dino.dense_features(model, mean, std, device, image, lc["scale"], lc["tile_core"], lc["tile_margin"],
                               log=lambda m: log(out, m))
    patch = model.patch_embed.patch_size
    px = (patch[0] if isinstance(patch, (tuple, list)) else patch) / lc["scale"]
    del model
    np.savez_compressed(out / "features.npz", feat=feat.astype(np.float16), px_per_patch=px)

    cands = ex.candidates(feat, px, lc["clusters"], lc["per_cluster"], lc["candidate_min_dist"], cfg["seed"])
    tiles = [ex.crop(image, x, y, lc["label_crop_px"], lc["label_tile_px"] / lc["label_crop_px"]) for x, y, _ in cands]
    labels = ex.label_tiles(tiles, dict(lc["labeler"], name="label"), cfg, client or ClaudeClient(out / "calls.jsonl"),
                            Budget(out, cfg["budget_usd"]), out / "sheets", out / "raw", per=lc["sheet_size"],
                            workers=1, log=lambda m: log(out, m))
    write_cost(out)
    seeds = [(cands[i][0], cands[i][1]) for i in sorted(labels) if labels[i] == "baseball"]
    labels = {i: labels.get(i) for i in range(len(cands))}  # unlabelled candidates (invalid sheet) stay None
    log(out, f"{len(cands)} candidates; labels {dict((l, list(labels.values()).count(l)) for l in set(labels.values()))}")
    grey = np.asarray(image.convert("L"), np.float32)
    loc = locate(feat, seeds, image.size, px, grey, lc["refine_rounds"])
    spacing = loc["spacing"]
    pos, neg = ex.choose(cands, labels, loc["sim"], px, lc["n_pos"], lc["n_neg"])
    scale = cfg["ball_px"] / spacing
    (out / "exemplars").mkdir()
    for kind, idx in (("pos", pos), ("neg", neg)):
        for j, i in enumerate(idx):
            ex.crop(image, cands[i][0], cands[i][1], 2 * spacing, scale).save(out / "exemplars" / f"{kind}_{j}.png")
    np.savez_compressed(out / "mask.npz", sim=loc["sim"], threshold=loc["threshold"], core=loc["core"],
                        mask=loc["mask"], spacing=spacing, profile=loc["profile"])
    summary = {"px_per_patch": px, "threshold": loc["threshold"], "spacing": spacing,
               "core_coverage": float(loc["core"].mean()), "mask_coverage": float(loc["mask"].mean()),
               "candidates": [{"x": c[0], "y": c[1], "cluster": c[2], "label": labels[i]} for i, c in enumerate(cands)],
               "seeds": seeds, "positives": pos, "negatives": neg,
               "negative_labels": [labels[i] for i in neg]}
    (out / "locate.json").write_text(json.dumps(summary, indent=1))
    overlay(image, loc, seeds, [cands[i][:2] for i in pos], [cands[i][:2] for i in neg]).save(out / "annotated.png")
    log(out, f"threshold {loc['threshold']:.3f}, mask {summary['mask_coverage']:.1%} (core {summary['core_coverage']:.1%}), "
             f"spacing {spacing}px, {len(seeds)} seeds, {len(pos)} positives, negatives {summary['negative_labels']}")
    return out


def overlay(image, loc, seeds, pos, neg):
    rgb = np.asarray(image, np.float32)
    shown = np.where(loc["mask"][..., None], rgb, rgb * 0.35 + 30).astype(np.uint8)
    img = Image.fromarray(shown).resize((image.width * 2, image.height * 2), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    for pts, color, r in ((seeds, (255, 212, 0), 6), (pos, (0, 200, 255), 12), (neg, (255, 60, 60), 12)):
        for x, y in pts:
            draw.ellipse([2 * x - r, 2 * y - r, 2 * x + r, 2 * y + r], outline=color, width=3)
    return img


def load_locate(path):
    path = Path(path)
    m = np.load(path / "mask.npz")
    info = json.loads((path / "locate.json").read_text())
    pos = [Image.open(p).convert("RGB") for p in sorted((path / "exemplars").glob("pos_*.png"))]
    neg = [Image.open(p).convert("RGB") for p in sorted((path / "exemplars").glob("neg_*.png"))]
    return m, info, pos, neg


def aggregate(rows, cells_by_offset):
    """Per condition and offset: per-cell median over valid trials, summed; nothing imputed."""
    out = {}
    keys = sorted({(r["condition"], r["offset"]) for r in rows})
    for cond, off in keys:
        per_cell, picked = {}, {}
        for cid in range(len(cells_by_offset[(cond, off)])):
            trials = [r for r in rows if r["condition"] == cond and r["offset"] == off and r["cell"] == cid]
            ok = [r for r in trials if r["status"] == "ok"]
            if ok:
                med = statistics.median_low([r["count"] for r in ok])
                per_cell[cid] = med
                picked[cid] = next(r for r in ok if r["count"] == med)
        n_cells = len(cells_by_offset[(cond, off)])
        trial_totals = {}
        for r in rows:
            if r["condition"] == cond and r["offset"] == off and r["status"] == "ok":
                trial_totals.setdefault(r["trial"], {})[r["cell"]] = r["count"]
        complete = [sum(t.values()) for t in trial_totals.values() if len(t) == n_cells]
        out[f"{cond}|{off}"] = {
            "condition": cond, "offset": off, "n_cells": n_cells, "n_cells_missing": n_cells - len(per_cell),
            "total_median_cells": sum(per_cell.values()), "complete_trial_totals": complete,
            "per_cell": per_cell, "points": [p for r in picked.values() for p in r["points"]
                                             if p["in_core"] or r["mode"] == "core"]}
    return out


def annotate(image, points, cells, path, color=(255, 30, 30)):
    img = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1 in cells:
        draw.rectangle([2 * x0, 2 * y0, 2 * x1 - 1, 2 * y1 - 1], outline=(255, 212, 0), width=1)
    for p in points:
        x, y = 2 * p["x"], 2 * p["y"]
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=color, width=2)
    img.save(path)


def run_count(cfg, locate_dir, client=None):
    locate_dir = Path(locate_dir)
    out = make_run(dict(cfg, locate_run=str(locate_dir)), "lpc",
                   inputs=[cfg["image"], locate_dir / "mask.npz", locate_dir / "locate.json"])
    image = Image.open(cfg["image"]).convert("RGB")
    m, info, positives, negatives = load_locate(locate_dir)
    mask, spacing = m["mask"], int(m["spacing"])
    margin = int(round(cfg["margin_ratio"] * spacing))
    scale = cfg["ball_px"] / spacing
    budget = Budget(out, cfg["budget_usd"])
    client = client or ClaudeClient(out / "calls.jsonl")
    (out / "queries").mkdir()
    models = {mm["id"]: mm for mm in cfg["models"]}
    cells_by_offset, rows = {}, []

    def save():
        agg = aggregate(rows, cells_by_offset)
        (out / "metrics.json").write_text(json.dumps({"aggregate": agg, "trials": rows, "spacing": spacing,
                                                      "margin": margin, "ground_truth": None}, indent=1))
        (out / "detections.json").write_text(json.dumps(
            {"kind": "mllm_points_per_cell", "points": {k: v["points"] for k, v in agg.items()}}, indent=1))
        return agg, write_cost(out)["usd_known"]

    for cond in cfg["conditions"]:
        name = cond["name"]
        model = models[cond["model"]]
        # K=null asks one question about the whole image (one cell); mask: none puts cells everywhere
        side = cell_side(cond["K"], spacing) if cond["K"] else max(image.size)
        source = cond.get("mask", "dino")  # "dino", "none" or a path to an npz with a "mask" array
        region = mask if source == "dino" else np.ones_like(mask) if source == "none" else np.load(source)["mask"]
        exs = {"none": ((), ()), "pos": (positives, ()), "pos_neg": (positives, negatives)}[cond["exemplars"]]
        shared = prefix(cond["mode"], *exs)
        schema = COUNT_SCHEMA if cond["mode"] == "count" else POINTS_SCHEMA
        jobs = []
        for off_name in cond["offsets"]:
            offset = (0, 0) if off_name == "a" else (side // 2, side // 2)
            boxes = grid_cells(region, side, offset)
            cells_by_offset[(name, off_name)] = boxes
            for cid, box in enumerate(boxes):
                cell_margin = 0 if not cond["K"] else cond.get("margin", margin)
                q = render(image, box, cell_margin, scale, outline=(cond["mode"] == "core"),
                           dim=mask if cond.get("dim") else None)
                if cid < 12:
                    q.image.save(out / "queries" / f"{name}_{off_name}_{cid}.png")
                for t in range(cond["trials"]):
                    jobs.append({"call_id": f"{name}_{off_name}_c{cid}_t{t}", "condition": name, "offset": off_name,
                                 "cell": cid, "trial": t, "mode": cond["mode"], "model": model["id"],
                                 "box": list(box), "shared": shared, "query": q, "schema": schema})
        log(out, f"{name}: K={cond['K']} side={side}px margin={margin}px cells={[len(cells_by_offset[(name, o)]) for o in cond['offsets']]} calls={len(jobs)}")

        def on_result(row):
            rows.append(row)
            if len(rows) % 50 == 0:
                log(out, f"{len(rows)} answers; spent so far ${save()[1]:.2f}")

        reason = run_jobs(client, budget, model, cfg, jobs, out / "raw", cfg["workers"], on_result)
        agg, spent = save()
        log(out, f"{name}: done, spent so far ${spent:.2f}")
        for off_name in cond["offsets"]:
            a = agg.get(f"{name}|{off_name}")
            if a:
                log(out, f"{name} offset {off_name}: total {a['total_median_cells']} "
                         f"(missing cells {a['n_cells_missing']}, trial totals {a['complete_trial_totals']})")
        if reason:
            log(out, f"stopped: {reason}")
            break
    agg, _ = save()
    main = cfg["conditions"][0]["name"]
    a = agg.get(f"{main}|a")
    if a:
        annotate(image, a["points"], cells_by_offset[(main, "a")], out / "annotated.png")
    return out
