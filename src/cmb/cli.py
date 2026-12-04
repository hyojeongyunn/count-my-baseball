"""Command line: python -m cmb <command> --config configs/<file>.yaml"""
import argparse
import importlib

import yaml

COMMANDS = {  # name: (module, function, help)
    "direct": ("mllm.runner", "run", "Ask each MLLM directly how many baseballs the image holds"),
    "range": ("count.cellk", "run", "Measure each model's reliable per-cell range K on synthetic cells"),
    "locate": ("count.lpc", "run_locate", "Seeds, map, area, scale and exemplars of the image"),
    "count": ("count.lpc", "run_count", "Count the image cell by cell (needs --locate)"),
    "gdino": ("locate.gdino", "run", "GroundingDINO area for the LVLM-Count-style baseline"),
    "scenes": ("count.scenes", "run_make", "Draw procedural scenes with exact ground truth, then locate and count them"),
    "direct-scenes": ("count.scenes", "run_direct", "Ask the direct questions on the scenes"),
    "select": ("count.scenes", "run_select", "Score every propose -> verify rule on the scenes and choose one"),
    "answer": ("count.ensemble", "run_target", "Apply the chosen rule to the target: the count and its marks"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m cmb")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, _, text) in COMMANDS.items():
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--config", required=True)
        if name == "count":
            sub.add_argument("--locate", required=True, help="output directory of a locate run")
            sub.add_argument("--model", help="run only the conditions of this model id")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    module, function, _ = COMMANDS[args.command]
    run = getattr(importlib.import_module(f"cmb.{module}"), function)
    if args.command != "count":
        return run(config)
    if args.model:
        config["conditions"] = [c for c in config["conditions"] if c["model"] == args.model]
        config["models"] = [m for m in config["models"] if m["id"] == args.model]
        if not config["conditions"]:
            raise SystemExit(f"no conditions for {args.model}")
    return run(config, args.locate)
