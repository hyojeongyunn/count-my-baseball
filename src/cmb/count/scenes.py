"""The whole pipeline on procedural scenes with exact ground truth, and the choice of the rule.

`run_make` draws each scene (`cmb.data.scene`), then runs Locate and the counting passes on it
exactly as on the target (same code, same config keys, its own automatic seeds, exemplars and
ball spacing). `run_direct` asks the direct questions on each scene. `run_select` builds the
candidates of every scene from the passes, labels them with every verifier view, scores every
rule against the exact ground truth and picks the reported rule by a criterion fixed before any
scene was scored: the highest point-level F1 pooled over all scenes; ties go to fewer passes,
then to no verification. The target is not used.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.scene import make_scene
from ..mllm.claude import ClaudeClient
from ..runlog import Budget, log, make_run, write_cost
from .ensemble import accept, label_views, merge, pass_points, rule_name, rules, score_gt, view_tiles


def run_make(cfg):
    out = make_run(cfg, "scenes")
    index = {}
    from .lpc import run_count, run_locate
    for seed in cfg["scenes"]["seeds"]:
        jpeg, items, gt = make_scene(seed)
        img = out / f"scene_{seed}.jpg"
        img.write_bytes(jpeg)
        (out / f"gt_{seed}.json").write_text(json.dumps({"seed": seed, "items": items, "gt": gt}))
        log(out, f"scene {seed}: {len(items)} objects, {len(gt)} visible baseballs")
        scfg = {k: v for k, v in cfg.items() if k != "scenes"}
        scfg["image"] = str(img)
        loc = run_locate(scfg)
        lpc = run_count(scfg, loc)
        index[str(seed)] = {"image": str(img), "gt": str(out / f"gt_{seed}.json"), "locate": str(loc),
                            "lpc": str(lpc), "n_gt": len(gt)}
        (out / "scenes.json").write_text(json.dumps(index, indent=1))
        log(out, f"scene {seed}: locate {loc}, lpc {lpc}")
    return out


def run_direct(cfg, client_factory=None):
    """The target's direct questions on every scene, now with an exact answer.

    Each scene gets one direct-question run (`cmb.mllm.runner.run`, prompts, models and trials
    from `cfg["direct"]`) whose metrics carry the scene's visible-baseball count as `ground_truth`.
    `runs.json` maps each scene seed to its run.
    """
    from ..mllm.runner import run as ask
    out = make_run(cfg, "direct_scenes")
    index = json.loads((Path(cfg["scenes_run"]) / "scenes.json").read_text())
    runs = {}
    for seed, sc in index.items():
        e0 = ask(dict(cfg["direct"], image=sc["image"], ground_truth=sc["n_gt"], output_root=str(out)),
                 client_factory=client_factory)
        runs[seed] = {"e0": str(e0), "n_gt": sc["n_gt"]}
        (out / "runs.json").write_text(json.dumps(runs, indent=1))
        log(out, f"scene {seed}: {sc['n_gt']} visible baseballs, direct questions in {e0}")
    return out


def run_select(cfg, client=None):
    e = cfg["ensemble"]
    out = make_run(cfg, "select")
    index = json.loads((Path(e["scenes_run"]) / "scenes.json").read_text())
    client = client or ClaudeClient(out / "calls.jsonl")
    budget = Budget(out, e["budget_usd"])
    family = rules(e["groups"], [v["name"] for v in e["verifiers"]])
    totals = {rule_name(r): [0, 0, 0] for r in family}
    per_scene = {}
    for seed, sc in index.items():
        image = Image.open(sc["image"]).convert("RGB")
        d = int(np.load(Path(sc["locate"]) / "mask.npz")["spacing"])
        g = json.loads(Path(sc["gt"]).read_text())
        gt = g["gt"]
        ignore = [it for it in g["items"] if it["kind"] == "baseball" and 0 < it["visible"] < 0.25]
        pts, missing = pass_points(sc["lpc"], e["scene_passes"])
        clusters = merge(pts, e["radius_ratio"] * d, e["dup_ratio"] * d)
        log(out, f"scene {seed}: spacing {d}px, {len(gt)} baseballs, {len(pts)} points -> {len(clusters)} candidates; "
                 f"cells without a valid answer {missing}")
        tiles = view_tiles(image, clusters, d, e, {v["view"] for v in e["verifiers"]})
        labels = label_views(tiles, cfg, e, out, client, budget, tag=f"scene{seed}_")
        rows = {}
        for r in family:
            keep = accept(clusters, r, labels)
            tp, fp, fn = score_gt([clusters[k] for k in keep], gt, ignore)
            rows[rule_name(r)] = {"count": len(keep), "tp": tp, "fp": fp, "fn": fn}
            t = totals[rule_name(r)]
            t[0], t[1], t[2] = t[0] + tp, t[1] + fp, t[2] + fn
        per_scene[seed] = {"n_gt": len(gt), "spacing": d, "n_candidates": len(clusters), "rules": rows,
                           "labels": {k: {str(i): l for i, l in v.items()} for k, v in labels.items()},
                           "candidates": clusters}
        (out / "per_scene.json").write_text(json.dumps(per_scene))
    results = []
    for r in family:
        tp, fp, fn = totals[rule_name(r)]
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        n_gt = sum(s["n_gt"] for s in per_scene.values())
        count = sum(s["rules"][rule_name(r)]["count"] for s in per_scene.values())
        results.append(dict(r, name=rule_name(r), tp=tp, fp=fp, fn=fn, precision=p, recall=rc, f1=f1,
                            count=count, n_gt=n_gt, count_error=(count - n_gt) / n_gt if n_gt else None,
                            per_scene={k: s["rules"][rule_name(r)] for k, s in per_scene.items()}))
    results.sort(key=lambda x: (-round(x["f1"], 6), len(x["passes"]), x["verifier"] is not None))
    best = results[0]
    (out / "selection.json").write_text(json.dumps(
        {"rule": "max pooled point F1 over all scenes; ties -> fewer passes, then no verification",
         "selected": {k: best[k] for k in ("group", "passes", "min_votes", "verifier")},
         "selected_scores": best, "results": results}, indent=1))
    lines = ["| rule | precision | recall | F1 | count / truth |", "|---|---|---|---|---|"]
    lines += [f"| {x['name']} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} | "
              f"{x['count']} / {x['n_gt']} |" for x in results]
    (out / "selection.md").write_text("\n".join(lines) + "\n")
    write_cost(out)
    log(out, f"selected: {best['name']} (F1 {best['f1']:.3f}, P {best['precision']:.3f}, R {best['recall']:.3f}, "
             f"count {best['count']} vs {best['n_gt']})")
    return out

