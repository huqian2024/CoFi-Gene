#!/usr/bin/env python3
"""Merge per-seed ``run_robustness.py`` summaries into one seed-averaged summary.

    python scripts/merge_robustness_summaries.py \
        --inputs runs/final/robust_v2/summary_seed4{2,3,4}.json \
        --out runs/final/robust_v2/summary_3seed.json

Why this exists
---------------
``run_robustness.py`` writes one summary per invocation, and the sweep is run once per
seed, so each file holds **one seed**. ``make_figures.py --kind robustness`` reads
Format A -- ``table[metric][channel][model][ratio]`` -- and would otherwise draw a single
seed under a "three seeds" caption.

This script keeps Format A and replaces every value by the **mean across the input
files**, adding ``std`` / ``n`` / ``seeds`` / ``missing`` blocks. A combination that is
not present in *every* input is listed in ``missing`` and omitted from ``table``, so the
figure cannot invent a point.

Safety
------
Files that disagree about the dataset hash, the model revision, the masking protocol or
the budget are refused instead of being averaged: those are different experiments, and a
mean of two semantics is not a result (the same rule ``cofi_gene.aggregate`` enforces for
the upstream matrix).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(ROOT / "src"))

from cofi_gene.manifest import utc_timestamp  # noqa: E402

#: Settings that must agree in every input file (they define the experiment).
IDENTITY_KEYS = ("model_implementation", "lr_schedule", "record_budget",
                 "mask_other_view", "misalign_cross_view")


def load_summaries(paths) -> list[dict]:
    payloads = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "table" not in payload:
            raise ValueError(f"{path} has no 'table'; not a run_robustness summary")
        payloads.append(payload)
    if not payloads:
        raise ValueError("at least one --inputs file is required")
    return payloads


def check_identity(payloads) -> dict:
    """Refuse to average different experiments."""
    reference = payloads[0].get("settings") or {}
    dataset = (payloads[0].get("dataset") or {}).get("sha256")
    for index, payload in enumerate(payloads[1:], 1):
        settings = payload.get("settings") or {}
        for key in IDENTITY_KEYS:
            if settings.get(key) != reference.get(key):
                raise ValueError(
                    f"input #{index} disagrees on {key!r}: "
                    f"{settings.get(key)!r} vs {reference.get(key)!r}; "
                    "these are different experiments and must not be averaged")
        other_dataset = (payload.get("dataset") or {}).get("sha256")
        if other_dataset != dataset:
            raise ValueError(f"input #{index} was produced on another dataset "
                             f"({other_dataset} vs {dataset})")
    return reference


def merge(payloads) -> dict:
    settings = check_identity(payloads)
    seeds = [int((payload.get("settings") or {}).get("seed", index))
             for index, payload in enumerate(payloads)]
    metrics = set()
    for payload in payloads:
        metrics |= set(payload["table"])
    table: dict = {}
    std: dict = {}
    counts: dict = {}
    missing: list[dict] = []
    for metric in sorted(metrics):
        table[metric], std[metric], counts[metric] = {}, {}, {}
        channels = set()
        for payload in payloads:
            channels |= set(payload["table"].get(metric) or {})
        for channel in sorted(channels):
            table[metric][channel], std[metric][channel] = {}, {}
            counts[metric][channel] = {}
            models = set()
            for payload in payloads:
                models |= set((payload["table"].get(metric) or {}).get(channel) or {})
            for model in sorted(models):
                ratios = set()
                for payload in payloads:
                    block = (payload["table"].get(metric) or {}).get(channel) or {}
                    ratios |= set((block.get(model) or {}))
                for ratio in sorted(ratios):
                    values = []
                    for payload in payloads:
                        block = (payload["table"].get(metric) or {}).get(channel) or {}
                        value = (block.get(model) or {}).get(ratio)
                        if value is None:
                            break
                        values.append(float(value))
                    if len(values) != len(payloads):
                        missing.append({"metric": metric, "channel": channel,
                                        "model": model, "ratio": ratio,
                                        "found": len(values), "expected": len(payloads)})
                        continue
                    table[metric][channel].setdefault(model, {})[ratio] = float(
                        statistics.fmean(values))
                    std[metric][channel].setdefault(model, {})[ratio] = float(
                        statistics.stdev(values)) if len(values) > 1 else 0.0
                    counts[metric][channel].setdefault(model, {})[ratio] = len(values)
    return {
        "created_at": utc_timestamp(),
        "merged_from": len(payloads),
        "seeds": seeds,
        "settings": dict(settings, seeds=seeds),
        "dataset": payloads[0].get("dataset"),
        "table": table,
        "std": std,
        "n": counts,
        "missing": missing,
        "note": ("values are the mean across the merged seeds; 'std' is the sample "
                 "standard deviation; a combination missing in any input is listed in "
                 "'missing' and omitted from 'table'"),
    }


def render_markdown(summary: dict) -> str:
    lines = ["# Robustness sweep, merged across seeds", "",
             f"- merged_from: {summary['merged_from']} files, seeds {summary['seeds']}",
             "- model_implementation: "
             f"{summary['settings'].get('model_implementation', 'legacy')}",
             f"- lr_schedule: {summary['settings'].get('lr_schedule')}", ""]
    for metric, channels in summary["table"].items():
        for channel, models in channels.items():
            ratios = sorted({ratio for values in models.values() for ratio in values})
            lines.append(f"## {metric} / channel {channel} "
                         f"(mean over {summary['merged_from']} seeds)")
            lines.append("")
            lines.append("| model | " + " | ".join(f"drop {ratio}" for ratio in ratios) + " |")
            lines.append("| --- | " + " | ".join("---" for _ in ratios) + " |")
            for model in sorted(models):
                cells = []
                for ratio in ratios:
                    mean = models[model].get(ratio)
                    spread = summary["std"][metric][channel][model].get(ratio)
                    cells.append("—" if mean is None else
                                 (f"{mean:.4f}" if spread is None
                                  else f"{mean:.4f} ± {spread:.4f}"))
                lines.append(f"| {model} | " + " | ".join(cells) + " |")
            lines.append("")
    if summary["missing"]:
        lines.append(f"**{len(summary['missing'])} combination(s) omitted** (not in every "
                     "input): " + ", ".join(
                         f"{item['model']}@{item['ratio']}" for item in summary["missing"]))
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="per-seed summary_seed*.json files (one per seed)")
    parser.add_argument("--out", required=True, help="output .json path")
    args = parser.parse_args(argv)

    summary = merge(load_summaries(args.inputs))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"[merge] {len(summary['merged_from'])} files, seeds={summary['seeds']} -> {out}")
    if summary["missing"]:
        print(f"[merge] {len(summary['missing'])} combination(s) omitted (see 'missing')")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())


