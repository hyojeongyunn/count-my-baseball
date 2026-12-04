"""Tables and in-text numbers of the paper, from the runs listed in paper/runs.yaml.

Usage: python scripts/figures/make_tables.py [--runs paper/runs.yaml] [--out paper]
Writes <out>/tab/{direct_scenes,target_methods,rules,verifiers,cost}.tex and <out>/numbers.tex
(\\newcommand macros the text uses for its numbers). Nothing in them is typed in by hand.
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from cmb.count.ensemble import gt_pairs  # noqa: E402
from cmb.partition.cells import cell_side  # noqa: E402

MODELS = {"claude-opus-5-5": "Opus", "claude-haiku-5-5": "Haiku"}
STYLES = [("plain", "Direct question"), ("structured_reasoning", "Direct, region by region"),
          ("point_listing", "Direct, list points")]
# The reported rules: the first protocol's two rules, the best rule without a verifier, the best
# ensemble rule and the selected rule (in this order), with readable pass, vote and verifier names.
RULES = ["opus2 1/2", "opus4 4/4", "opus2 1/2 | opus_tight", "opus2 1/2 | opus_context",
         "all8 6/8 | opus_context", "opus_ex | opus_context"]
GROUPS = {"opus": "Opus", "opus_ex": "Opus-ex", "opus2": "Opus, Opus-ex", "opus4": "4 Opus",
          "haiku": "Haiku", "haiku_ex": "Haiku-ex", "haiku2": "Haiku, Haiku-ex", "haiku4": "4 Haiku",
          "all8": "all 8"}
VERIFIERS = {None: "--", "opus_tight": "Opus, tight", "opus_context": "Opus, context",
             "haiku_tight": "Haiku, tight", "haiku_context": "Haiku, context"}
LOOKALIKES = ["white_ball", "egg", "golf_ball", "pastel_ball"]
BINS = (("small (<12 px)", 0, 12), ("medium (12-16 px)", 12, 16), ("large (>16 px)", 16, 1e9))
LPC_ROWS = [  # (condition suffix, label); the model prefix (opus_/haiku_) is added per model
    ("whole_count", "Mask and ask (dimmed image), count"), ("lvlmcount", "LVLM-Count style (sub-image counts)"),
    ("main", "LPC (selected K)"), ("pos_neg", "LPC + pos/neg exemplars"), ("nomask", "LPC, no DINOv3 mask"),
    ("k3", "LPC, cells K=3"), ("k24", "LPC, cells K=24"), ("k48", "LPC, cells K=48")]


def load(path):
    return json.loads(Path(path).read_text())


def cost(run):
    rows = [json.loads(s) for s in (Path(run) / "calls.jsonl").read_text().splitlines() if s.strip()]
    return sum(r["usd"] or 0 for r in rows), len(rows), rows


def collect(e0, lpcs):
    """Target answers per method and model: every trial, or per-offset totals when cells are missing."""
    rows = []
    groups = {(g["model"], g["style"]): g for g in load(Path(e0) / "metrics.json")["groups"]}
    for style, label in STYLES:
        for model in MODELS:
            if (model, style) in groups:
                rows.append({"label": label, "model": model, "values": groups[(model, style)]["counts"],
                             "offset_totals": None})
    aggs = {}
    for run in lpcs:
        aggs.update(load(Path(run) / "metrics.json")["aggregate"])
    for suffix, label in LPC_ROWS:
        for model in MODELS:
            offs = [a for a in aggs.values() if a["condition"] == ("opus_" if "opus" in model else "haiku_") + suffix]
            if offs:
                totals = {a["offset"]: a["total_median_cells"] for a in offs}
                trials = [t for a in offs for t in a["complete_trial_totals"]]
                rows.append({"label": label, "model": model, "values": trials or list(totals.values()),
                             "offset_totals": totals})
    return rows


def diagnose(run):
    """Verifier acceptance on the scenes: verifier -> size bin -> [accepted, total] on true
    baseballs, and verifier -> object kind -> [accepted, total] on other candidates (nearest
    object within 0.6 of its diameter, else background)."""
    cfg = yaml.safe_load((Path(run) / "config.yaml").read_text())
    index = load(Path(cfg["ensemble"]["scenes_run"]) / "scenes.json")
    pos = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    neg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for seed, s in load(Path(run) / "per_scene.json").items():
        g = load(index[seed]["gt"])
        cands, items = s["candidates"], g["items"]
        hit = dict(gt_pairs(cands, g["gt"]))
        xy = np.array([[it["x"], it["y"]] for it in items])
        for k, c in enumerate(cands):
            if k in hit:
                dia = g["gt"][hit[k]]["diameter"]
                key, table = next(b[0] for b in BINS if b[1] <= dia < b[2]), pos
            else:
                dist = np.hypot(*(xy - [c["x"], c["y"]]).T)
                j = int(np.argmin(dist))
                kind = items[j]["kind"] if dist[j] <= 0.6 * items[j]["diameter"] else "background"
                key, table = ("baseball, hidden or repeated" if kind == "baseball" else kind), neg
            for v, lab in s["labels"].items():
                table[v][key][0] += lab.get(str(k)) == "baseball"
                table[v][key][1] += 1
    return pos, neg


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def table(spec, head, body, foot=()):
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *body]
    lines += ["\\midrule", *foot] if foot else []
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", ""])


def direct_scenes(runs, nums):
    """Direct answers vs the true count on each scene, beside one LPC pass and the answer rule."""
    e0 = Path(runs["direct_scenes"])
    idx = load(e0 / "runs.json")
    seeds = sorted(idx, key=int)
    truth = {s: idx[s]["n_gt"] for s in seeds}
    groups = {s: {(g["model"], g["style"]): g for g in load(Path(idx[s]["e0"]) / "metrics.json")["groups"]}
              for s in seeds}
    for s in seeds:
        assert load(Path(idx[s]["e0"]) / "metrics.json")["ground_truth"] == truth[s]
    body = []
    for style, label in STYLES:
        for model, mname in MODELS.items():
            gs = [groups[s][(model, style)] for s in seeds]
            meds = [statistics.median(g["counts"]) for g in gs]
            err = statistics.mean(abs(c - truth[s]) / truth[s] for s, g in zip(seeds, gs) for c in g["counts"])
            spread = statistics.mean((max(g["counts"]) - min(g["counts"])) / truth[s] for s, g in zip(seeds, gs))
            valid = sum(g["n_valid"] for g in gs), sum(g["n_attempted"] for g in gs)
            mark = "" if valid[0] == valid[1] else f"$^{{{valid[0]}/{valid[1]}}}$"
            body.append(f"{label} & {mname}{mark} & " + " & ".join(f"{m:g}" for m in meds)
                        + f" & {100 * err:.0f} & {100 * spread:.0f} \\\\")
            if style == "plain":
                nums[f"directScene{mname}Err"] = f"{100 * err:.0f}"
                c0 = groups[seeds[0]][(model, style)]["counts"]
                nums[f"sceneZero{mname}Plain"] = f"{min(c0)}--{max(c0)}"
            if style != "point_listing":
                nums.setdefault("spreadMin", 100 * spread)
                nums["spreadMin"] = min(nums["spreadMin"], 100 * spread)
                nums["spreadMax"] = max(nums.get("spreadMax", 0), 100 * spread)
            nums[f"err{mname}{style.title().replace('_', '')}"] = f"{100 * err:.0f}"
            if style == "point_listing":
                nums[f"pointsScene{mname}Max"] = max(max(g["counts"]) for g in gs)
    scenes = load(Path(runs["scenes"]) / "scenes.json")
    sel = load(Path(runs["selection"]) / "selection.json")
    by = {r["name"]: r for r in sel["results"]}
    one = []
    for cond, mname in (("opus_pos_neg", "Opus"), ("haiku_pos_neg", "Haiku")):
        counts = [load(Path(scenes[s]["lpc"]) / "metrics.json")["aggregate"][f"{cond}|a"]["total_median_cells"]
                  for s in seeds]
        err = statistics.mean(abs(c - truth[s]) / truth[s] for s, c in zip(seeds, counts))
        one.append(f"LPC, one pass & {mname} & " + " & ".join(map(str, counts)) + f" & {100 * err:.0f} & -- \\\\")
        nums[f"lpcScene{mname}Err"] = f"{100 * err:.0f}"
    ans = by[sel["results"][0]["name"]]
    counts = [ans["per_scene"][s]["count"] for s in seeds]
    err = statistics.mean(abs(c - truth[s]) / truth[s] for s, c in zip(seeds, counts))
    one.append("\\textbf{LPC + verify (ours)} & Opus & " + " & ".join(map(str, counts))
               + f" & {100 * err:.0f} & -- \\\\")
    nums["oursSceneErr"] = f"{100 * err:.0f}"
    head = ["& & \\multicolumn{3}{c}{scene} & \\multicolumn{2}{c}{\\% of true} \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}",
            "Method & Model & " + " & ".join(seeds) + " & $|$err$|$ & range \\\\",
            "\\midrule",
            "True count & & " + " & ".join(str(truth[s]) for s in seeds) + " & & \\\\"]
    for s in seeds:
        nums[f"sceneTrue{'ABC'[int(s)]}"] = truth[s]
    return table("@{}llrrrrr@{}", head, body + ["\\midrule"] + one[:-1], one[-1:])


def target_methods(runs, nums):
    rows = collect(runs["direct_target"], [runs["count_opus"], runs["count_haiku"]])
    keep = ["Direct question", "Direct, region by region", "Direct, list points",
            "Mask and ask (dimmed image), count", "LVLM-Count style (sub-image counts)",
            "LPC (selected K)", "LPC + pos/neg exemplars"]
    names = {"Mask and ask (dimmed image), count": "Mask and ask, count",
             "LVLM-Count style (sub-image counts)": "LVLM-Count style \\cite{qharabagh_2026_lvlmcount}"}
    cell = {}
    for r in rows:
        v = r["values"]
        cell[(r["label"], r["model"])] = (f"{statistics.median(v):g} [{min(v)}--{max(v)}]" if len(v) > 1
                                          else f"{v[0]}")
    body = []
    for label in keep:
        body.append(names.get(label, label) + " & " + " & ".join(cell.get((label, m), "--") for m in MODELS) + " \\\\")
    for r in rows:
        if r["label"] == "Direct question":
            nums[f"directTarget{MODELS[r['model']]}"] = f"{min(r['values'])}--{max(r['values'])}"
        if r["label"] == "LPC (selected K)":
            nums[f"lpcTarget{MODELS[r['model']]}"] = f"{min(r['values'])}--{max(r['values'])}"
    ans = load(Path(runs["answer"]) / "metrics.json")["answer"]
    foot = [f"\\textbf{{LPC + verify (ours)}} & \\textbf{{{ans['count']}}} & -- \\\\"]
    head = ["Method & Opus 5.5 & Haiku 5.5 \\\\"]
    return table("@{}lrr@{}", head, body, foot)


def rules(runs, nums):
    sel = load(Path(runs["selection"]) / "selection.json")
    by = {r["name"]: r for r in sel["results"]}
    fam = load(Path(runs["answer"]) / "metrics.json")["family"]
    body = []
    for name in RULES:
        r = by[name]
        n = len(r["passes"])
        votes = f"{r['min_votes']}/{n}" if n > 1 else "--"
        cells = [GROUPS[r["group"]], votes, VERIFIERS[r["verifier"]], f"{r['precision']:.3f}",
                 f"{r['recall']:.3f}", f"{r['f1']:.3f}", str(fam[name])]
        if name == sel["results"][0]["name"]:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        body.append(" & ".join(cells) + " \\\\")
    s0 = sel["results"][0]
    assert s0["name"] == RULES[-1]
    nums.update(selP=f"{s0['precision']:.3f}", selR=f"{s0['recall']:.3f}", selF=f"{s0['f1']:.3f}",
                nSceneTrue=s0["n_gt"], nRules=len(sel["results"]),
                protoP=f"{by['opus2 1/2']['precision']:.3f}", protoF=f"{by['opus2 1/2']['f1']:.3f}",
                protoR=f"{by['opus2 1/2']['recall']:.3f}",
                tightF=f"{by['opus2 1/2 | opus_tight']['f1']:.3f}", ensF=f"{by['all8 6/8 | opus_context']['f1']:.3f}",
                ensTarget=fam["all8 6/8 | opus_context"], nofilterF=f"{by['opus4 4/4']['f1']:.3f}")
    near = [r for r in sel["results"] if r["f1"] >= s0["f1"] - 0.01]
    nums.update(nearN=len(near), nearMin=min(fam[r["name"]] for r in near), nearMax=max(fam[r["name"]] for r in near),
                estHits=round(fam[s0["name"]] * s0["precision"]),
                estTrue=round(fam[s0["name"]] * s0["precision"] / s0["recall"]),
                haikuTargetMin=min(fam[g] for g in ("haiku", "haiku_ex")),
                haikuTargetMax=max(fam[g] for g in ("haiku", "haiku_ex")),
                opusTargetMin=min(fam[g] for g in ("opus", "opus_ex")), opusTargetMax=max(fam[g] for g in ("opus", "opus_ex")))
    return table("@{}lllrrrr@{}", ["Passes & Votes & Verifier & P & R & F1 & Target \\\\"], body)


def verifiers(runs, nums):
    pos, neg = diagnose(runs["selection"])
    body = []
    for v in ["opus_tight", "opus_context", "haiku_tight", "haiku_context"]:
        rec = [pos[v][b[0]] for b in BINS]
        acc = [neg[v][k] for k in LOOKALIKES]
        body.append(f"{VERIFIERS[v]} & " + " & ".join(f"{a / t:.2f}" for a, t in rec) + " & "
                    + " & ".join(f"{a / t:.2f}" for a, t in acc) + " \\\\")
    n_pos = [pos["opus_tight"][b[0]][1] for b in BINS]
    n_neg = [neg["opus_tight"][k][1] for k in LOOKALIKES]
    head = ["& \\multicolumn{3}{c}{baseballs kept $\\uparrow$} & \\multicolumn{4}{c}{look-alikes kept $\\downarrow$} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}",
            "Verifier & $<$12 & 12--16 & $>$16\\,px & white & egg & golf & pastel \\\\",
            "& \\scriptsize " + " & \\scriptsize ".join(f"({n})" for n in n_pos + n_neg) + " \\\\"]
    rec = {v: sum(pos[v][b[0]][0] for b in BINS) / sum(pos[v][b[0]][1] for b in BINS) for v in pos}
    nums.update(verRecallMin=f"{100 * min(rec.values()):.0f}", verRecallMax=f"{100 * max(rec.values()):.0f}",
                ctxWhite=f"{neg['opus_context']['white_ball'][0] / neg['opus_context']['white_ball'][1]:.2f}",
                tightWhite=f"{neg['opus_tight']['white_ball'][0] / neg['opus_tight']['white_ball'][1]:.2f}")
    return table("@{}lrrrrrrr@{}", head, body)


def costs(runs, nums):
    stages = []
    scenes = load(Path(runs["scenes"]) / "scenes.json")
    e0s = load(Path(runs["direct_scenes"]) / "runs.json")
    groups = [
        ("Direct questions (target, scenes)", [runs["direct_target"]] + [e0s[s]["e0"] for s in e0s]),
        ("Locate, target (seed labels)", [runs["locate"]]),
        ("Per-cell splits for $K$", [runs["range"], runs["range_clean"]]),
        ("Target passes and ablations", [runs["count_opus"], runs["count_haiku"]]),
        ("Scene split: Locate and 8 passes", [p for s in scenes.values() for p in (s["locate"], s["lpc"])]),
        ("Scene verifier labels (4 verifiers)", [runs["selection"]]),
        ("Target verifier labels (4 verifiers)", [runs["answer"]]),
    ]
    used = set()
    for label, rs in groups:
        usd, n = 0.0, 0
        for r in rs:
            c, k, _ = cost(r)
            usd, n = usd + c, n + k
            used.add(Path(r).name)
        stages.append((label, n, usd))
    total_usd, total_n = 0.0, 0
    for f in sorted(Path("outputs").rglob("calls.jsonl")):
        c, k, _ = cost(f.parent)
        total_usd, total_n = total_usd + c, total_n + k
    rest = (total_usd - sum(s[2] for s in stages), total_n - sum(s[1] for s in stages))
    body = [f"{label} & {n:,} & {usd:.2f} \\\\" for label, n, usd in stages]
    body.append(f"First protocol, superseded runs and pilots & {rest[1]:,} & {rest[0]:.2f} \\\\")
    # The answer alone: Locate, the one counting pass of the answer rule, and the context labels of
    # that pass's candidates only (an estimate: the run labelled the candidates of all 8 passes).
    cfg = yaml.safe_load((Path(runs["answer"]) / "config.yaml").read_text())
    sel = load(Path(cfg["ensemble"]["selection_run"]) / "selection.json")["selected"]
    p = cfg["ensemble"]["target_passes"][sel["passes"][0]]
    prefix = f"{p['condition']}_{p['offset']}_"
    _, _, lpc_rows = cost(p["run"])
    pass_rows = [r for r in lpc_rows if r["call_id"].startswith(prefix)]
    det = load(Path(runs["answer"]) / "detections.json")
    n_cand = sum(bool(set(sel["passes"]) & set(c["counters"])) for c in det["candidates"])
    _, _, ver_rows = cost(runs["answer"])
    vr = [r for r in ver_rows if r["call_id"].startswith(sel["verifier"] + "_")]
    sheets = math.ceil(n_cand / cfg["ensemble"]["context_sheet_size"])
    loc_usd, loc_n, _ = cost(runs["locate"])
    ans_usd = loc_usd + sum(r["usd"] for r in pass_rows) + sheets * statistics.mean(r["usd"] for r in vr)
    ans_n = loc_n + len(pass_rows) + sheets
    foot = [f"Total, all runs & {total_n:,} & {total_usd:.2f} \\\\",
            f"\\textit{{The answer alone (estimate)}} & {ans_n:,} & {ans_usd:.2f} \\\\"]
    nums.update(totalUSD=f"{total_usd:.0f}", answerUSD=f"{ans_usd:.2f}", answerCalls=f"{ans_n:,}",
                answerPassCalls=len(pass_rows), answerCandidates=n_cand,
                answerPassSeconds=f"{statistics.median(r['seconds'] for r in pass_rows):.0f}")
    return table("@{}lrr@{}", ["Stage & Calls & USD \\\\"], body, foot)


def locate_eval(runs, nums):
    """The Locate step scored on the scenes: area, baseballs inside it, scale and seeds."""
    from cmb.partition.cells import grid_cells
    scenes = load(Path(runs["scenes"]) / "scenes.json")
    body, rec_core, rec_mask, ratios, seeds_ok, seeds_n, others_core, areas = [], [], [], [], 0, 0, [], []
    for seed in sorted(scenes, key=int):
        sc = scenes[seed]
        g = load(sc["gt"])
        m = np.load(Path(sc["locate"]) / "mask.npz")
        loc = load(Path(sc["locate"]) / "locate.json")
        core, mask, d = m["core"], m["mask"], int(m["spacing"])
        h, w = core.shape

        def inside(a, x, y):
            xi, yi = int(round(x)), int(round(y))
            return 0 <= xi < w and 0 <= yi < h and bool(a[yi, xi])
        gt = g["gt"]
        rc = sum(inside(core, b["x"], b["y"]) for b in gt) / len(gt)
        rm = sum(inside(mask, b["x"], b["y"]) for b in gt) / len(gt)
        oth = [it for it in g["items"] if it["kind"] != "baseball" and it["visible"] >= 0.25]
        oc = sum(inside(core, it["x"], it["y"]) for it in oth) / len(oth)
        dia = float(np.median([b["diameter"] for b in gt]))
        xyd = np.array([[b["x"], b["y"], b["diameter"]] for b in gt])
        ok = 0
        for sx, sy in loc["seeds"]:
            dist = np.hypot(xyd[:, 0] - sx, xyd[:, 1] - sy)
            j = int(dist.argmin())
            ok += dist[j] <= 0.6 * xyd[j, 2]
        rec_core.append(rc)
        rec_mask.append(rm)
        ratios.append(d / dia)
        seeds_ok += ok
        seeds_n += len(loc["seeds"])
        others_core.append(oc)
        areas.append(float(mask.mean()))
        body.append(f"Scene {seed} & {100 * core.mean():.0f}/{100 * mask.mean():.0f} & {100 * rc:.1f}/{100 * rm:.1f} & "
                    f"{100 * oc:.0f} & {d}/{dia:g} & {ok}/{len(loc['seeds'])} \\\\")
    tm = np.load(Path(runs["locate"]) / "mask.npz")
    tl = load(Path(runs["locate"]) / "locate.json")
    foot = [f"Target & {100 * tm['core'].mean():.0f}/{100 * tm['mask'].mean():.0f} & -- & -- & {int(tm['spacing'])}/-- & "
            f"--/{len(tl['seeds'])} \\\\"]
    from cmb.count.cellk import select
    k_opus = select(load(Path(runs["range"]) / "metrics.json")["groups"], "claude-opus-5-5")["K"]
    side = cell_side(k_opus, int(tm["spacing"]))
    asked = len(grid_cells(tm["mask"], side))
    full = len(grid_cells(np.ones_like(tm["mask"]), side))
    nums.update(locRecallCoreMin=f"{100 * min(rec_core):.1f}", locRecallCoreMax=f"{100 * max(rec_core):.1f}",
                locRecallMaskMin=f"{100 * min(rec_mask):.1f}", locRecallMaskMax=f"{100 * max(rec_mask):.1f}",
                locScaleMin=f"{min(ratios):.2f}", locScaleMax=f"{max(ratios):.2f}",
                locSeedsOk=seeds_ok, locSeedsN=seeds_n,
                locMaskAreaMin=f"{100 * min(areas):.0f}", locMaskAreaMax=f"{100 * max(areas):.0f}",
                locOthersCoreMin=f"{100 * min(others_core):.0f}", locOthersCoreMax=f"{100 * max(others_core):.0f}",
                targetCellsAsked=asked, targetCellsFull=full)
    head = ["& area (\\%) & baseballs (\\%) & others (\\%) & $d$ / diam. & seeds \\\\",
            "& core/mask & core/mask & in core & (px) & on ball \\\\"]
    return table("@{}lccccc@{}", head, body, foot)


def seed_ablation(runs, nums):
    """Where the seeds come from, on the scenes: Locate rerun from each scene's stored features
    with the seeds named baseball (ours), every candidate named a ball, every candidate, and the
    three candidates of each single k-means cluster (no naming). Scored like tab/locate."""
    from PIL import Image
    from cmb.locate.mask import locate
    scenes = load(Path(runs["scenes"]) / "scenes.json")
    acc = {}
    for seed in sorted(scenes, key=int):
        sc = scenes[seed]
        loc = load(Path(sc["locate"]) / "locate.json")
        z = np.load(Path(sc["locate"]) / "features.npz")
        feat, px = z["feat"].astype(np.float32), float(z["px_per_patch"])
        img = Image.open(sc["image"]).convert("RGB")
        grey = np.asarray(img.convert("L"), np.float32)
        gt = load(sc["gt"])["gt"]
        dia = float(np.median([b["diameter"] for b in gt]))
        cands = loc["candidates"]
        clusters = {}
        for c in cands:
            clusters.setdefault(c["cluster"], []).append((c["x"], c["y"]))
        sources = {"named baseball (ours)": [[(c["x"], c["y"]) for c in cands if c["label"] == "baseball"]],
                   "named any ball": [[(c["x"], c["y"]) for c in cands if c["label"] != "not_ball"]],
                   "all candidates": [[(c["x"], c["y"]) for c in cands]],
                   "one cluster, unnamed": list(clusters.values())}
        for name, seed_sets in sources.items():
            for pts in seed_sets:
                try:
                    out = locate(feat, pts, img.size, px, grey)
                except ValueError:  # no autocorrelation dip: no scale at all
                    acc.setdefault(name, []).append(None)
                    continue
                h, w = out["core"].shape
                at = lambda a, b: bool(a[min(h - 1, int(round(b["y"]))), min(w - 1, int(round(b["x"])))])  # noqa: E731
                acc.setdefault(name, []).append((np.mean([at(out["core"], b) for b in gt]), out["mask"].mean(),
                                                 out["spacing"] / dia))
    body = []
    for name, rows in acc.items():
        ok = [r for r in rows if r is not None]
        med = lambda i: float(np.median([r[i] for r in ok]))  # noqa: E731
        fail = len(rows) - len(ok)
        label = {"named baseball (ours)": "named baseball (ours)", "named any ball": "named any ball",
                 "all candidates": "all candidates", "one cluster, unnamed": "one cluster"}[name]
        body.append(f"{label} & {len(rows)} & {100 * med(0):.0f} & {100 * med(1):.0f} & "
                    f"{med(2):.2f} [{min(r[2] for r in ok):.2f}--{max(r[2] for r in ok):.2f}] & {fail} \\\\")
        key = {"named baseball (ours)": "Named", "named any ball": "Balls", "all candidates": "All",
               "one cluster, unnamed": "Cluster"}[name]
        nums[f"seed{key}Core"] = f"{100 * med(0):.0f}"
        nums[f"seed{key}Area"] = f"{100 * med(1):.0f}"
        nums[f"seed{key}Scale"] = f"{med(2):.1f}"
        nums[f"seed{key}ScaleMax"] = f"{max(r[2] for r in ok):.1f}"
        nums[f"seed{key}NoScale"] = fail
        nums[f"seed{key}Runs"] = len(rows)
    head = ["Seeds & runs & baseballs & mask & $d$ / diam. & no \\\\",
            "& & in core (\\%) & area (\\%) & median [range] & scale \\\\"]
    return table("@{}lrrrcr@{}", head, body)


def extra(runs, nums):
    """Numbers the text cites that no table shows."""
    from PIL import Image
    from cmb.locate.mask import ball_spacing
    # the scale in the top and bottom quarter of the target (perspective)
    m = np.load(Path(runs["locate"]) / "mask.npz")
    grey = np.asarray(Image.open(yaml.safe_load((Path(runs["locate"]) / "config.yaml").read_text())["image"])
                      .convert("L"), np.float32)
    core, h = m["core"], m["core"].shape[0]
    bands = []
    for k in range(4):
        band = np.zeros_like(core)
        band[k * h // 4:(k + 1) * h // 4] = core[k * h // 4:(k + 1) * h // 4]
        bands.append(ball_spacing(grey, band)[0])
    prof = m["profile"]
    smooth = np.convolve(prof, np.ones(3) / 3, mode="same")
    r0 = next(i for i in range(2, len(prof) - 1) if smooth[i] <= smooth[i - 1] and smooth[i] < smooth[i + 1])
    nums.update(dBandTop=bands[0], dBandBottom=bands[-1], rZero=r0)
    # cells of the answer's pass that hold more than K balls: scenes (ground truth) and target (points)
    from cmb.count.cellk import select
    k = select(load(Path(runs["range"]) / "metrics.json")["groups"], "claude-opus-5-5")["K"]
    tcfg = yaml.safe_load((Path(runs["answer"]) / "config.yaml").read_text())
    sel = load(Path(runs["selection"]) / "selection.json")["selected"]
    p = tcfg["ensemble"]["target_passes"][sel["passes"][0]]
    rows = [r for r in load(Path(p["run"]) / "metrics.json")["trials"]
            if r["condition"] == p["condition"] and r["offset"] == p["offset"] and r["status"] == "ok"]
    counts = np.array([r["count"] for r in rows])
    top = np.array([r["box"][1] < h // 4 for r in rows])
    nums.update(overCellsTarget=int((counts > k).sum()), overCellsTargetTop=int(((counts > k) & top).sum()),
                cellsTarget=len(rows), overPointsShare=f"{100 * counts[counts > k].sum() / counts.sum():.0f}")
    scenes = load(Path(runs["scenes"]) / "scenes.json")
    over_b = all_b = 0
    for s, sc in scenes.items():
        gt = load(sc["gt"])["gt"]
        boxes = [r["box"] for r in load(Path(sc["lpc"]) / "metrics.json")["trials"]
                 if r["condition"] == p["condition"] and r["offset"] == p["offset"]]
        per = {}
        for b in gt:
            j = next((i for i, (x0, y0, x1, y1) in enumerate(boxes) if x0 <= b["x"] < x1 and y0 <= b["y"] < y1), None)
            per[j] = per.get(j, 0) + 1
        over_b += sum(n for j, n in per.items() if j is not None and n > k)
        all_b += len(gt)
    nums["overBallsScenes"] = f"{100 * over_b / all_b:.0f}"
    # target counts by method (median over offsets/trials) for the text
    vals = {(r["label"], r["model"]): r["values"] for r in collect(runs["direct_target"], [runs["count_opus"], runs["count_haiku"]])}
    offs = {(r["label"], r["model"]): r["offset_totals"] for r in collect(runs["direct_target"], [runs["count_opus"], runs["count_haiku"]])}
    o, hk = "claude-opus-5-5", "claude-haiku-5-5"
    grid = [abs(a - b) / max(a, b) for (lab, mod), t in offs.items() if lab == "LPC (selected K)" for a, b in [t.values()]]
    med = {mod: statistics.median(vals[("LPC (selected K)", mod)]) for mod in (o, hk)}
    rng = lambda lab, mod: f"{min(offs[(lab, mod)].values())}--{max(offs[(lab, mod)].values())}"  # noqa: E731
    nums.update(gridAgree=f"{100 * max(grid):.0f}", modelGap=f"{100 * (med[o] - med[hk]) / med[hk]:.0f}",
                haikuKThree=rng("LPC, cells K=3", hk), haikuKFortyEight=rng("LPC, cells K=48", hk),
                opusKSix=rng("LPC (selected K)", o), opusKTwentyFour=rng("LPC, cells K=24", o),
                haikuMain=rng("LPC (selected K)", hk), haikuNoMask=rng("LPC, no DINOv3 mask", hk))
    # scene numbers the text cites
    sl = load(Path(runs["selection"]) / "selection.json")
    by = {r["name"]: r for r in sl["results"]}
    fam = load(Path(runs["answer"]) / "metrics.json")["family"]
    nums.update(allAgreeP=f"{by['opus4 4/4']['precision']:.2f}", ctxSameF=f"{by['opus2 1/2 | opus_context']['f1']:.3f}",
                vTwoProto=fam["opus2 1/2"], vTwoTight=fam["opus2 1/2 | opus_tight"])
    pos, _ = diagnose(runs["selection"])
    nums["verSmallMin"] = f"{100 * min(pos[v][BINS[0][0]][0] / pos[v][BINS[0][0]][1] for v in pos):.0f}"


def tex_escape(text):
    out = text.replace("\\", "\\textbackslash{}")
    for a, b in (("{", "\\{"), ("}", "\\}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"),
                 ("$", "\\$"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        out = out.replace(a, b)
    return out.replace("\\textbackslash\\{\\}", "\\textbackslash{}")


def prompts():
    """The prompts as sent, taken from the code (the appendix quotes them verbatim)."""
    from cmb.count.prompts import (CELL, CONTEXT_LABEL_PROMPT, COORDS, DEFINITION, LABEL_PROMPT, NEGATIVE_INTRO,
                                   POSITIVE_INTRO, QUERY_INTRO)
    from cmb.mllm.prompts import PROMPTS
    items = [("Direct question, plain", PROMPTS["plain"]),
             ("Direct question, region by region", PROMPTS["structured_reasoning"]),
             ("Direct question, list of points", PROMPTS["point_listing"]),
             ("Cell query", " ".join([CELL["core"], DEFINITION, COORDS])),
             ("Exemplar and query headers", f"{POSITIVE_INTRO} [images] {NEGATIVE_INTRO} [images] {QUERY_INTRO} [image]"),
             ("Verifier, tight view (also seed labels)", LABEL_PROMPT),
             ("Verifier, context view", CONTEXT_LABEL_PROMPT)]
    lines = ["% generated by scripts/figures/make_tables.py from the prompt constants in src/cmb"]
    for title, text in items:
        lines += [f"\\paragraph{{{title}.}}", "{\\small\\ttfamily\\raggedright " + tex_escape(text) + "\\par}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="paper/runs.yaml")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    runs = yaml.safe_load(Path(args.runs).read_text())
    out = Path(args.out)
    (out / "tab").mkdir(parents=True, exist_ok=True)
    nums = {}
    for name, fn in (("locate", locate_eval), ("seeds", seed_ablation), ("direct_scenes", direct_scenes), ("target_methods", target_methods), ("rules", rules),
                     ("verifiers", verifiers), ("cost", costs)):
        (out / "tab" / f"{name}.tex").write_text(f"% generated by scripts/figures/make_tables.py from {args.runs}\n"
                                                 + fn(runs, nums))
    plain = [c for g in load(Path(runs["direct_target"]) / "metrics.json")["groups"] if g["style"] == "plain"
             for c in g["counts"]]
    for v in load(Path(runs["direct_scenes"]) / "runs.json").values():
        plain += [c for g in load(Path(v["e0"]) / "metrics.json")["groups"] if g["style"] == "plain" for c in g["counts"]]
    nums.update(plainN=len(plain), plainTen=sum(c % 10 == 0 for c in plain), plainFifty=sum(c % 50 == 0 for c in plain))
    (out / "tab" / "prompts.tex").write_text(prompts() + "\n")
    from terrain import stats as terrain_stats
    ts = terrain_stats(runs["probe"], runs["locate"])
    piles = [ts[r][k] for r in ("pile", "mixed") for k in ("text", "prototype")]
    nums.update(terrainBound=ts["pile"]["bound"], terrainPileText=ts["pile"]["text"],
                terrainPileProto=ts["pile"]["prototype"],
                terrainPileSpacing=ts["pile"]["spacing"], terrainMixedBound=ts["mixed"]["bound"],
                terrainMixedSpacing=ts["mixed"]["spacing"],
                terrainPilesMin=min(piles), terrainPilesMax=max(piles),
                terrainExcessMin=f"{min(ts[r][k] / ts[r]['bound'] for r in ('pile', 'mixed') for k in ('text', 'prototype')):.0f}",
                terrainExcessMax=f"{max(ts[r][k] / ts[r]['bound'] for r in ('pile', 'mixed') for k in ('text', 'prototype')):.0f}",
                terrainBucketsProto=ts["buckets"]["prototype"], terrainBucketsBound=ts["buckets"]["bound"],
                terrainBucketsSpacing=ts["buckets"]["spacing"],
                terrainDinoMin=min(ts[r]["dino"] for r in ts), terrainDinoMax=max(ts[r]["dino"] for r in ts),
                terrainTextPosMax=f"{100 * max(ts[r]['text_positive'] for r in ts):.0f}",
                terrainBucketsText=ts["buckets"]["text"])
    extra(runs, nums)
    t = load(Path(runs["answer"]) / "metrics.json")
    first = load(Path(runs["first_protocol"]) / "metrics.json")
    loc = load(Path(runs["locate"]) / "locate.json")
    hard = load(Path(runs["range"]) / "metrics.json")
    from cmb.count.cellk import select
    ks = {MODELS[m]: select(hard["groups"], m)["K"] for m in MODELS}
    clean = load(Path(runs["range_clean"]) / "metrics.json")
    for m, mname in MODELS.items():
        g = select(hard["groups"], m)
        gc = next(x for x in clean["groups"] if (x["model"], x["mode"], x["exemplars"]) == (m, g["mode"], g["exemplars"]))
        nums[f"maeForty{mname}Hard"] = f"{g['levels']['40']['mae']:.1f}"
        nums[f"maeForty{mname}Clean"] = f"{gc['levels']['40']['mae']:.1f}"
        nums[f"biasEighty{mname}Hard"] = f"{g['levels']['80']['bias']:.0f}"
        nums[f"K{mname}Clean"] = gc["K"]
    nums.update(answerCount=t["answer"]["count"], spacing=loc["spacing"], nSeeds=len(loc["seeds"]), nSeedCands=len(loc["candidates"]),
                maskPct=f"{100 * loc['mask_coverage']:.0f}", corePct=f"{100 * loc['core_coverage']:.0f}",
                vOneCount=first["answer"]["count"], vOneVerCount=first["family"]["opus+opus_ex | verified by claude-opus-5-5"],
                KOpus=ks["Opus"], KHaiku=ks["Haiku"], cellOpus=cell_side(ks["Opus"], loc["spacing"]),
                cellHaiku=cell_side(ks["Haiku"], loc["spacing"]))
    # marks per region of the comparison figure (scripts/figures/target_compare.py)
    from target_compare import REGIONS
    from cmb.count.ensemble import accept
    tcfg = yaml.safe_load((Path(runs["answer"]) / "config.yaml").read_text())
    det = load(Path(runs["answer"]) / "detections.json")
    labels = {v: {int(k): lab for k, lab in d.items()} for v, d in det["labels"].items()}
    passes = {g["name"]: g["passes"] for g in tcfg["ensemble"]["groups"]}
    sel = load(Path(runs["selection"]) / "selection.json")["selected"]
    for tag, rule in (("Ans", sel), ("Proto", {"passes": passes["opus2"], "min_votes": 1, "verifier": None}),
                      ("Tight", {"passes": passes["opus2"], "min_votes": 1, "verifier": "opus_tight"})):
        keep = [det["candidates"][k] for k in accept(det["candidates"], rule, labels)]
        for rtag, (_, (x0, y0, x1, y1)) in zip(("TopLeft", "Bin"), REGIONS):
            nums[f"region{rtag}{tag}"] = sum(x0 <= c["x"] < x1 and y0 <= c["y"] < y1 for c in keep)
    # agreement between the answer's pass and the same condition on the other grid, among the
    # candidates the answer keeps: on the target and on each scene
    def agree(cands, labs):
        kept = [c for k, c in enumerate(cands) if set(sel["passes"]) & set(c["counters"])
                and labs[sel["verifier"]].get(k) == "baseball"]
        other = sel["passes"][0] + "_b"
        return sum(other in c["counters"] for c in kept) / len(kept)
    nums["agreeTarget"] = f"{100 * agree(det['candidates'], labels):.0f}"
    per = load(Path(runs["selection"]) / "per_scene.json")
    sc = [agree(v["candidates"], {n: {int(k): lab for k, lab in d.items()} for n, d in v["labels"].items()})
          for v in per.values()]
    nums.update(agreeScenesMin=f"{100 * min(sc):.0f}", agreeScenesMax=f"{100 * max(sc):.0f}")
    lines = ["% generated by scripts/figures/make_tables.py; do not edit"]
    nums.update(spreadMin=f"{nums['spreadMin']:.0f}", spreadMax=f"{nums['spreadMax']:.0f}")
    lines += [macro(k, v) for k, v in sorted(nums.items())]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
