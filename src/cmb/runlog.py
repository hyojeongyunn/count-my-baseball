"""Run directories with provenance, a cost ledger summary and a hosted-spend guard."""
import hashlib
import importlib.metadata
import json
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .mllm.claude import PRICES, rates


def provenance(paths=()):
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    info = {"git_hash": git_hash, "git_dirty": dirty,
            "input_sha256": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
            "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(Path("src/cmb").rglob("*.py"))},
            "usd_per_million_tokens": PRICES, "package_versions": {}}
    for package in ("anthropic", "torch", "timm", "transformers", "numpy", "scikit-learn", "pillow", "pyyaml"):
        try:
            info["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return info


def make_run(config, name, inputs=()):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = Path(config.get("output_root", "outputs")) / f"{stamp}_{name}"
    out.mkdir(parents=True)
    (out / "raw").mkdir()
    (out / "calls.jsonl").touch()
    resolved = dict(config, **provenance(inputs))
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    return out


def log(out, message):
    with (out / "log.txt").open("a") as f:
        f.write(message + "\n")
    print(message, flush=True)


def calls(out):
    return [json.loads(s) for s in (out / "calls.jsonl").read_text().splitlines() if s.strip()]


def write_cost(out):
    rows = calls(out)
    by_model = {}
    for r in rows:
        by_model[r["model"]] = by_model.get(r["model"], 0) + (r["usd"] or 0)
    payload = {"usd_known": sum(r["usd"] or 0 for r in rows), "usd_by_model": by_model,
               "unknown_cost_calls": sum(r["usd"] is None for r in rows), "n_calls": len(rows),
               "calls": rows}
    (out / "cost.json").write_text(json.dumps(payload, indent=2))
    return payload


class Budget:
    """Reserve a worst-case cost before each hosted call; refuse calls that could exceed the cap."""

    def __init__(self, out, cap_usd, spent_before=0.0):
        self.out, self.cap, self.spent_before = out, cap_usd, spent_before
        self.reserved = 0.0
        self.lock = threading.Lock()

    def reserve(self, model, max_tokens, input_tokens=10000):
        price = rates(model)
        amount = (max_tokens * price["output_tokens"] + input_tokens * price["input_tokens"]) / 1e6
        with self.lock:
            rows = calls(self.out)
            # A received response without a cost is a ledger bug: stop. Failed requests (no
            # response) carry no usage and are counted in cost.json as unknown_cost_calls.
            if any(r["usd"] is None and r.get("status") == "received" for r in rows):
                raise RuntimeError("A received call has unknown cost; stopping")
            spent = self.spent_before + sum(r["usd"] or 0 for r in rows)
            if spent + self.reserved + amount > self.cap:
                raise RuntimeError(f"Budget cap USD {self.cap} reached (spent {spent:.3f})")
            self.reserved += amount
        return amount

    def release(self, amount):
        with self.lock:
            self.reserved -= amount
