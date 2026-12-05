#!/usr/bin/env python3
"""Week 8: assemble the four deliverable tables from run files (no hand-typed numbers).

    python scripts/make_report_tables.py \\
        --baselines runs/m5_1/baselines/real_v1_1_baselines.json \\
        --stage5 runs/m5_1/stage5 --stage4 runs/m5_1/stage4 \\
        --downstream runs/m6 --out-dir runs/report/tables

Outputs (in ``--out-dir``):

* ``tables.json`` -- every block plus provenance (inputs, git commit, missing sections)
* ``tables.md``   -- the same tables as Markdown, ready to paste into the report
* ``downstream_table.json`` -- the exact shape ``scripts/make_figures.py --kind downstream``
  reads, so figure 1b is generated from the same numbers as the table

Design rules (``AGENTS.md`` §6/§10):

* every number comes from a run artifact; a missing input is reported as
  ``missing`` instead of being silently dropped from the table;
* the upstream table is the three-seed aggregate (mean ± sample std) with the
  same-seed paired deltas, the robustness table is split by removal ratio (0% and
  50% are different conditions), and the downstream table always carries the
  frequency baseline and the target-permutation control next to the models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(ROOT / "src"))

from cofi_gene.aggregate import aggregate, load_records  # noqa: E402
from cofi_gene.manifest import git_commit, utc_timestamp, write_json_atomic  # noqa: E402

__all__ = ["baselines_table", "downstream_table", "render_markdown", "robustness_table",
           "upstream_table"]


def _mean_std(values) -> dict:
    import statistics

    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "std": None}
    return {"n": len(values), "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def baselines_table(path) -> dict:
    """Non-neural baselines (``scripts/run_baselines.py`` summary)."""
    if not path:
        return {"status": "missing", "note": "no --baselines input given"}
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "note": f"{path} does not exist"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results") or {}
    channels: dict = {}
    for channel, per_name in results.items():
        channels[channel] = {name: entry.get("average_precision")
                             for name, entry in per_name.items()}
    return {"status": "ok", "source": str(path), "channels": channels}


def upstream_table(runs_dir) -> dict:
    """B0–B7 × channel, three-seed mean ± sample std plus same-seed paired deltas."""
    if not runs_dir:
        return {"status": "missing", "note": "no --stage5 input given"}
    records, skipped = load_records(runs_dir)
    if not records:
        return {"status": "missing", "note": f"no metrics.json under {runs_dir}",
                "skipped": skipped}
    summary = aggregate(records)
    models = {model: {channel: {"n": entry["n"], "mean": entry["mean"],
                                "std": entry["std"]}
                      for channel, entry in per_channel.items()}
              for model, per_channel in summary["models"].items()}
    comparisons = {name: {channel: {"mean": entry["mean"], "std": entry["std"],
                                    "n": entry["n"],
                                    "consistent_sign": entry["consistent_sign"]}
                          for channel, entry in per_channel.items()}
                   for name, per_channel in summary["comparisons"].items()}
    return {"status": "ok", "source": str(runs_dir), "models": models,
            "comparisons": comparisons,
            "n_runs": summary["runs"]["n"], "seeds": summary["runs"]["seeds"],
            "budget": summary["budget"], "blocking": summary["integrity"]["blocking"],
            "skipped": skipped}


def robustness_table(runs_dir) -> dict:
    """Edge-removal curve: one block per ratio (a ratio is a condition, not a seed)."""
    if not runs_dir:
        return {"status": "missing", "note": "no --stage4 input given"}
    records, skipped = load_records(runs_dir)
    if not records:
        return {"status": "missing", "note": f"no metrics.json under {runs_dir}",
                "skipped": skipped}
    summary = aggregate(records)
    ratios: dict = {}
    for _name, block in (summary.get("conditions") or {}).items():
        fraction = block["condition"].get("edge_drop_fraction")
        key = "unknown" if fraction is None else f"{float(fraction):.2f}"
        ratios[key] = {
            "n_runs": block["n_runs"],
            "models": {model: {channel: {"n": entry["n"], "mean": entry["mean"],
                                         "std": entry["std"]}
                               for channel, entry in per_channel.items()}
                       for model, per_channel in block["models"].items()},
        }
    return {"status": "ok", "source": str(runs_dir), "ratios": ratios,
            "blocking": summary["integrity"]["blocking"], "skipped": skipped}


def downstream_table(runs_dir) -> tuple:
    """Per-model downstream metrics over seeds, plus the two mandatory comparators.

    Returns ``(report_block, figure_payload)``. ``figure_payload`` is the
    ``{"metric", "models": {name: {mean, std, n}}}`` shape that
    ``make_figures --kind downstream`` consumes, so table and figure cannot diverge.
    """
    if not runs_dir:
        return {"status": "missing", "note": "no --downstream input given"}, {}
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return {"status": "missing", "note": f"{runs_dir} does not exist"}, {}
    payloads = []
    skipped = []
    for path in sorted(runs_dir.rglob("metrics.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append({"path": str(path), "reason": type(exc).__name__})
            continue
        if not isinstance(payload, dict) or "test" not in payload:
            skipped.append({"path": str(path), "reason": "not a downstream record"})
            continue
        if payload.get("metric") != "macro_target_ap":
            skipped.append({"path": str(path), "reason": "other primary metric"})
            continue
        payloads.append(payload)
    if not payloads:
        return {"status": "missing",
                "note": f"no downstream metrics.json under {runs_dir}",
                "skipped": skipped}, {}
    per_model: dict = {}
    modes: set = set()
    implementations: set = set()
    for payload in payloads:
        model = str(payload.get("model") or "unknown")
        # plain_mlp and frequency_residual are *different estimators*, and a legacy
        # vs. source-specific checkpoint is a different representation: pooling
        # either pair under one model name would present two rules as replicates.
        mode = str(payload.get("downstream_mode") or "plain_mlp")
        implementation = str(payload.get("target_implementation") or "legacy")
        modes.add(mode)
        implementations.add(implementation)
        entry = per_model.setdefault((model, mode, implementation),
                                     {"macro_target_ap": [], "target_context_ap": [],
                                      "overall_ap": [], "seeds": []})
        test = payload["test"]
        entry["macro_target_ap"].append(test.get("macro_target_ap"))
        entry["target_context_ap"].append(test.get("target_context_ap"))
        entry["overall_ap"].append(test.get("overall_ap"))
        entry["seeds"].append(str(payload.get("seed")))
    mixed_modes = len(modes) > 1
    mixed_implementations = len(implementations) > 1
    models_block = {}
    for (model, mode, implementation), entry in per_model.items():
        label = model
        if mixed_modes or mode != "plain_mlp":
            label += f"@{mode}"
        if mixed_implementations:
            label += f"[{implementation}]"
        models_block[label] = {"macro_target_ap": _mean_std(entry["macro_target_ap"]),
                               "target_context_ap": _mean_std(entry["target_context_ap"]),
                               "overall_ap": _mean_std(entry["overall_ap"]),
                               "seeds": sorted(entry["seeds"]),
                               "downstream_mode": mode,
                               "implementation": implementation}
    frequency = None
    permuted = None
    prior = None
    for payload in payloads:
        baselines = payload.get("baselines") or {}
        if frequency is None and baselines.get("frequency"):
            frequency = baselines["frequency"].get("test")
        if permuted is None and baselines.get("permuted_target"):
            permuted = baselines["permuted_target"].get("test")
        if prior is None and payload.get("prior"):
            prior = payload["prior"]
    first = payloads[0]
    report = {"status": "ok", "source": str(runs_dir), "n_runs": len(payloads),
              "metric": "macro_target_ap", "dataset": first.get("dataset"),
              "target_split": first.get("target_split"),
              # Mixed estimators are kept apart *and* flagged, never averaged.
              "downstream_modes": sorted(modes),
              "target_implementations": sorted(implementations),
              "blocking": bool(mixed_modes or mixed_implementations),
              "models": models_block,
              "baselines": {"frequency": frequency, "permuted_target": permuted},
              "prior": prior,
              "skipped": skipped}
    figure = {"metric": "macro_target_ap",
              "models": {model: {"mean": entry["macro_target_ap"]["mean"],
                                 "std": entry["macro_target_ap"]["std"],
                                 "n": entry["macro_target_ap"]["n"]}
                         for model, entry in models_block.items()}}
    return report, figure


def render_markdown(tables: dict) -> str:
    """The four report tables, with an explicit note for every missing input."""
    lines = ["# 交付表格（由 run 产物生成，未手抄）", "",
             f"- created_at: {tables['created_at']}",
             f"- git_commit: {tables['git_commit']}", ""]

    baselines = tables["baselines"]
    lines += ["## 表 1 非神经网络基线（encode 图上的 AP）", ""]
    if baselines["status"] == "ok":
        channels = sorted(baselines["channels"])
        lines.append("| 基线 | " + " | ".join(f"channel {c}" for c in channels) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in channels) + " |")
        names = sorted({name for per_channel in baselines["channels"].values()
                        for name in per_channel})
        for name in names:
            cells = []
            for channel in channels:
                value = baselines["channels"][channel].get(name)
                cells.append("—" if value is None else f"{value:.4f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    else:
        lines.append(f"> missing: {baselines.get('note')}")
    lines.append("")

    upstream = tables["upstream"]
    lines += ["## 表 2 上游 B0–B7（三种子 mean ± 样本 std）", ""]
    if upstream["status"] == "ok":
        channels = sorted({channel for per_model in upstream["models"].values()
                           for channel in per_model})
        lines.append("| 模型 | " + " | ".join(f"{c} AP" for c in channels) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in channels) + " |")
        for model in sorted(upstream["models"]):
            cells = []
            for channel in channels:
                entry = upstream["models"][model].get(channel)
                cells.append("—" if entry is None else
                             f"{entry['mean']:.4f} ± {entry['std']:.4f} (n={entry['n']})")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines += ["", f"预算饱和：{upstream['budget']['n_saturated']}/"
                      f"{upstream['budget']['n_runs']}",
                  "", "| 配对 | 通道 | ΔAP（同 seed 先差再平均） | 方向 |",
                  "| --- | --- | --- | --- |"]
        for name in sorted(upstream["comparisons"]):
            for channel in sorted(upstream["comparisons"][name]):
                entry = upstream["comparisons"][name][channel]
                flag = "一致" if entry["consistent_sign"] else "方向翻转"
                lines.append(f"| {name} | {channel} | "
                             f"{entry['mean']:+.4f} ± {entry['std']:.4f} "
                             f"(n={entry['n']}) | {flag} |")
    else:
        lines.append(f"> missing: {upstream.get('note')}")
    lines.append("")

    robustness = tables["robustness"]
    lines += ["## 表 3 缺边鲁棒性（按删边比例分块）", ""]
    if robustness["status"] == "ok":
        for ratio in sorted(robustness["ratios"]):
            block = robustness["ratios"][ratio]
            lines += [f"### 删边比例 {ratio}（{block['n_runs']} 格）", ""]
            channels = sorted({channel for per_model in block["models"].values()
                               for channel in per_model})
            lines.append("| 模型 | " + " | ".join(f"{c} AP" for c in channels) + " |")
            lines.append("| --- | " + " | ".join("---" for _ in channels) + " |")
            for model in sorted(block["models"]):
                cells = []
                for channel in channels:
                    entry = block["models"][model].get(channel)
                    cells.append("—" if entry is None else
                                 f"{entry['mean']:.4f} ± {entry['std']:.4f}")
                lines.append(f"| {model} | " + " | ".join(cells) + " |")
            lines.append("")
    else:
        lines.append(f"> missing: {robustness.get('note')}")
    lines.append("")

    downstream = tables["downstream"]
    lines += ["## 表 4 下游 DE（未见扰动目标，主指标 = 每目标 macro AP）", ""]
    if downstream["status"] == "ok":
        lines.append("| 目标端表示 | 每目标 AP | 目标×细胞系 AP | 整体 AP | seeds |")
        lines.append("| --- | --- | --- | --- | --- |")
        for model in sorted(downstream["models"]):
            entry = downstream["models"][model]
            cells = []
            for key in ("macro_target_ap", "target_context_ap", "overall_ap"):
                value = entry[key]
                cells.append("—" if value["mean"] is None else
                             f"{value['mean']:.4f} ± {value['std']:.4f} "
                             f"(n={value['n']})")
            lines.append(f"| {model} | " + " | ".join(cells) +
                         f" | {', '.join(entry['seeds'])} |")
        frequency = (downstream["baselines"] or {}).get("frequency")
        if frequency:
            lines.append(f"| frequency baseline | {frequency['macro_target_ap']:.4f} | "
                         f"{frequency['target_context_ap']:.4f} | "
                         f"{frequency['overall_ap']:.4f} | — |")
        permuted = (downstream["baselines"] or {}).get("permuted_target")
        if permuted:
            lines.append(f"| permuted target（对照） | "
                         f"{permuted['macro_target_ap']:.4f} | — | — | — |")
        lines += ["", "频率基线与置换对照必须与模型同表出现，否则无法判断表示是否有用。"]
    else:
        lines.append(f"> missing: {downstream.get('note')}")
    lines.append("")

    lines += ["## 输入清单与缺失项", "",
              f"- 已使用：{', '.join(tables['sources']) or '（无）'}",
              f"- 缺失：{', '.join(tables['missing']) or '（无）'}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baselines", default=None,
                        help="run_baselines.py summary JSON")
    parser.add_argument("--stage5", default=None,
                        help="directory holding the three-seed B0-B7 runs")
    parser.add_argument("--stage4", default=None,
                        help="directory holding the edge-removal runs")
    parser.add_argument("--downstream", default=None,
                        help="directory holding the downstream runs (runs/m6/**)")
    parser.add_argument("--out-dir", default="runs/report/tables")
    args = parser.parse_args(argv)

    if not any((args.baselines, args.stage5, args.stage4, args.downstream)):
        parser.error("give at least one of --baselines/--stage5/--stage4/--downstream")

    tables: dict = {
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "baselines": baselines_table(args.baselines),
        "upstream": upstream_table(args.stage5),
        "robustness": robustness_table(args.stage4),
    }
    tables["downstream"], figure_payload = downstream_table(args.downstream)
    tables["sources"] = [block["source"] for name, block in tables.items()
                         if isinstance(block, dict) and block.get("source")]
    tables["missing"] = [name for name in
                         ("baselines", "upstream", "robustness", "downstream")
                         if tables[name]["status"] != "ok"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_dir / "tables.json", tables)
    (out_dir / "tables.md").write_text(render_markdown(tables), encoding="utf-8")
    if figure_payload.get("models"):
        write_json_atomic(out_dir / "downstream_table.json", figure_payload)
    print(f"[tables] wrote {out_dir / 'tables.json'} and tables.md")
    if tables["missing"]:
        print(f"[tables] missing sections: {tables['missing']}")
        for name in tables["missing"]:
            print(f"[tables]   {name}: {tables[name].get('note')}")
    return 0 if not tables["missing"] else 2


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())


