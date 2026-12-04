"""Reliable range K: how many baseballs can each model count in one cell?

Synthetic cells with exact centres are rendered exactly like target cells (same enlargement,
margin and outline) and asked under each ownership mode and exemplar condition. The reliable
range K is the largest level whose cells, and all smaller levels, stay within the error bound
fixed in the config before any target run.
"""
import json
import statistics

import numpy as np

from ..data.synthetic import cell_scene, exemplar_sheet
from ..mllm.claude import ClaudeClient
from ..partition.render import render
from ..runlog import Budget, log, make_run, write_cost
from .calls import run_jobs
from .prompts import POINTS_SCHEMA
from .query import prefix


def reliable_range(levels, mae, tol_abs, tol_rel):
    """Largest level L such that every level <= L has MAE <= max(tol_abs, tol_rel * level)."""
    k = None
    for level in sorted(levels):
        if mae.get(level) is None or mae[level] > max(tol_abs, tol_rel * level):
            break
        k = level
    return k


def summarize(rows, cells, cfg):
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["mode"], r["exemplars"]), []).append(r)
    out = []
    for (model, mode, ex), trials in sorted(groups.items()):
        per_level, mae = {}, {}
        for level in cfg["levels"]:
            ok = [t for t in trials if t["level"] == level and t["status"] == "ok"]
            errs = [t["count"] - cells[t["cell"]]["gt"] for t in ok]
            per_level[level] = {
                "n_cells": sum(t["level"] == level for t in trials), "n_valid": len(ok),
                "mae": statistics.mean(abs(e) for e in errs) if errs else None,
                "bias": statistics.mean(errs) if errs else None,
                "exact": sum(e == 0 for e in errs) / len(errs) if errs else None}
            mae[level] = per_level[level]["mae"] if len(ok) == per_level[level]["n_cells"] else None
        out.append({"model": model, "mode": mode, "exemplars": ex, "levels": per_level,
                    "K": reliable_range(cfg["levels"], mae, cfg["tol_abs"], cfg["tol_rel"]),
                    "n_invalid": sum(t["status"] == "invalid" for t in trials)})
    return out


def run(cfg, client=None):
    out = make_run(cfg, "range")
    hard = cfg.get("hard", False)
    d = cfg["diameter"]
    scale = cfg["ball_px"] / d
    margin = int(round(cfg["margin_ratio"] * d))
    (out / "cells").mkdir()
    cells, queries = {}, {}
    for li, layout in enumerate(cfg["layouts"]):
        for level in cfg["levels"]:
            for rep in range(cfg["replicates"]):
                # one generator per cell: adding levels or layouts never changes the other cells
                rng = np.random.default_rng([cfg["seed"], li, level, rep, int(hard)])
                image, core, balls, gt = cell_scene(level, layout, cfg["distractor_ratio"], d, margin, rng, hard=hard)
                cid = f"{layout}_n{level:02d}_r{rep}"
                q = {m: render(image, core, margin, scale, outline=(m == "core")) for m in cfg["modes"]}
                for m, qq in q.items():
                    qq.image.save(out / "cells" / f"{cid}_{m}.png")
                cells[cid] = {"layout": layout, "level": level, "rep": rep, "gt": gt, "core": core,
                              "size": image.size, "balls": balls}
                queries[cid] = q
    positives, negatives = exemplar_sheet(d, int(round(scale)), np.random.default_rng([cfg["seed"], 99, int(hard)]),
                                          hard=hard)
    for i, im in enumerate(positives + negatives):
        im.save(out / "cells" / f"exemplar_{i}.png")
    (out / "cells.json").write_text(json.dumps(cells, indent=1))
    mismatched = [c for c, v in cells.items() if v["gt"] != v["level"]]
    log(out, f"cellk: {len(cells)} cells, {len(mismatched)} off-level {mismatched}")
    budget = Budget(out, cfg["budget_usd"])
    rows = []

    def save():
        (out / "metrics.json").write_text(json.dumps(
            {"groups": summarize(rows, cells, cfg), "trials": rows,
             "rule": {"tol_abs": cfg["tol_abs"], "tol_rel": cfg["tol_rel"]}}, indent=1))
        write_cost(out)

    client = client or ClaudeClient(out / "calls.jsonl")
    for model in cfg["models"]:
        for ex in model.get("exemplars", cfg["exemplars"]):
            for mode in model.get("modes", cfg["modes"]):
                shared = prefix(mode, *((positives, negatives) if ex == "pos_neg" else
                                        (positives, ()) if ex == "pos" else ((), ())))
                jobs = [{"call_id": f"{model['id']}_{ex}_{mode}_{cid}", "model": model["id"], "mode": mode,
                         "exemplars": ex, "cell": cid, "level": cells[cid]["level"],
                         "layout": cells[cid]["layout"], "shared": shared, "query": queries[cid][mode],
                         "schema": POINTS_SCHEMA} for cid in cells]

                def on_result(row):
                    rows.append(row)
                    log(out, f"{row['call_id']}: {row['status']} count={row.get('count')} gt={cells[row['cell']]['gt']}")
                    if len(rows) % 20 == 0:
                        save()

                reason = run_jobs(client, budget, model, cfg, jobs, out / "raw", cfg["workers"], on_result)
                save()
                if reason:
                    log(out, f"stopped: {reason}")
                    return out
    for g in summarize(rows, cells, cfg):
        log(out, f"K {g['model']} {g['exemplars']} {g['mode']}: {g['K']} (invalid {g['n_invalid']})")
    return out


def select(groups, model):
    """The condition used on the target: largest K, ties broken by lower mean MAE up to K."""
    def mean_mae(g):
        vals = [v["mae"] for level, v in g["levels"].items() if int(level) <= g["K"] and v["mae"] is not None]
        return statistics.mean(vals) if vals else float("inf")
    cands = [g for g in groups if g["model"] == model and g["K"] is not None]
    if not cands:
        return None
    return min(cands, key=lambda g: (-g["K"], mean_mae(g)))
