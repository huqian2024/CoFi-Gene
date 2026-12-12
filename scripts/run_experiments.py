#!/usr/bin/env python3
"""M5.1 staged experiment matrix (Stage 0-5): dry-run, resume, skip finished cells.

Expands one declarative stage into concrete cells, runs one training (or one
frozen evaluation) per cell, skips cells that already finished, can re-run only
failed cells, and writes a stage summary next to the runs. The server owner must
never guess which protocol produced a number, so every run name encodes it.

  0  environment + dataset audit only (no training); non-zero exit on FAIL
  1  B0-B7, Protocol A (cross_view_transfer), uniform negatives, 0% drop
  2  B1/B2/B4/B5, Protocol B (dual_view_strict_holdout), 0% drop
  3  frozen stage-1 checkpoints evaluated on a hard-negative dataset
  4  B1/B2/B4/B5/B6/B7, supervision-aware removal, 0% and 50%
  5  B0-B7, locked protocol, seeds 42/43/44 (model seed; split fixed)

    python scripts/run_experiments.py --stage 0 --dataset data/processed/real_v1_1
    python scripts/run_experiments.py --stage 1 --dataset ... --device cuda --resume
    python scripts/run_experiments.py --stage 3 --dataset data/processed/real_v1_1_deg \\
        --frozen-from runs/m5_1/stage1
    python scripts/run_experiments.py --stage 4 --dataset ... --only-models b1 b5

``--resume`` skips a cell only when ``metrics.json`` is present, parses, and
records ``status == "complete"``.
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

from cofi_gene.config import (LR_SCHEDULES, MODEL_IMPLEMENTATIONS,  # noqa: E402
                              SOURCE_IMPLEMENTATION_MODELS)
from cofi_gene.perturbation import EDGE_REMOVAL_MODES  # noqa: E402
from cofi_gene.protocols import VISIBILITY_PROTOCOLS  # noqa: E402

ALL_MODELS = ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")

#: Declarative description of every stage. ``kind`` is "audit"/"train"/"evaluate".
STAGES: dict[int, dict] = {
    0: {"title": "environment and dataset audit", "kind": "audit", "models": ()},
    1: {"title": "post-fix baseline results (Protocol A, uniform negatives)",
        "kind": "train", "models": ALL_MODELS,
        "protocol": "cross_view_transfer", "mode": "adjacency",
        "ratios": (0.0,), "seeds": (42,)},
    2: {"title": "strict dual-view holdout diagnosis (Protocol B)",
        "kind": "train", "models": ("b1", "b2", "b4", "b5"),
        "protocol": "dual_view_strict_holdout", "mode": "adjacency",
        "ratios": (0.0,), "seeds": (42,)},
    3: {"title": "hard-negative diagnosis on frozen stage-1 checkpoints",
        "kind": "evaluate", "models": ALL_MODELS,
        "protocol": "cross_view_transfer", "mode": "adjacency",
        "ratios": (0.0,), "seeds": (42,), "frozen_from_stage": 1},
    4: {"title": "supervision-aware edge removal (0% and 50%)",
        "kind": "train", "models": ("b1", "b2", "b4", "b5", "b6", "b7"),
        "protocol": "cross_view_transfer", "mode": "supervision_aware",
        "ratios": (0.0, 0.5), "seeds": (42,)},
    5: {"title": "three model seeds under the locked protocol",
        "kind": "train", "models": ALL_MODELS,
        "protocol": "cross_view_transfer", "mode": "adjacency",
        "ratios": (0.0,), "seeds": (42, 43, 44)},
}

_PROTOCOL_ABBR = {"cross_view_transfer": "xfer", "dual_view_strict_holdout": "strict"}
_MODE_ABBR = {"adjacency": "adj", "supervision_aware": "sup"}
#: Run-name marker for a non-legacy model revision. Legacy keeps the old name
#: (``s1_b6_xfer_drop00_adj_seed42``), so no recorded run is renamed.
_IMPLEMENTATION_ABBR = {"legacy": "", "source_specific_v2": "v2"}


def run_name_for(stage: int, model: str, ratio: float, seed: int, protocol: str,
                 mode: str, implementation: str = "legacy") -> str:
    """Deterministic, self-describing run name (protocol, mode, revision visible)."""
    percent = int(round(float(ratio) * 100))
    if implementation not in _IMPLEMENTATION_ABBR:
        raise ValueError(f"unknown model implementation {implementation!r}")
    suffix = _IMPLEMENTATION_ABBR[implementation]
    return (f"s{stage}_{model}_{_PROTOCOL_ABBR[protocol]}_drop{percent:02d}"
            f"_{_MODE_ABBR[mode]}_seed{int(seed)}" + (f"_{suffix}" if suffix else ""))


def plan(stage: int, models=None, ratios=None, seeds=None,
         implementation: str = "legacy") -> list[dict]:
    """Expand one stage into cells, applying the optional filters."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}, got {stage!r}")
    if implementation not in _IMPLEMENTATION_ABBR:
        raise ValueError(f"unknown model implementation {implementation!r}")
    spec = STAGES[stage]
    if spec["kind"] == "audit":
        return [{"stage": stage, "kind": "audit", "model": None, "ratio": None,
                 "seed": None, "protocol": None, "mode": None,
                 "implementation": implementation,
                 "run_name": f"s{stage}_audit"}]
    selected_models = tuple(models or spec["models"])
    unknown = [model for model in selected_models if model not in ALL_MODELS]
    if unknown:
        raise ValueError(f"unknown model(s) {unknown}; available: {ALL_MODELS}")
    not_in_stage = [model for model in selected_models if model not in spec["models"]]
    if not_in_stage:
        raise ValueError(f"stage {stage} only runs {spec['models']}; got {not_in_stage}")
    selected_ratios = tuple(float(value) for value in (ratios or spec["ratios"]))
    for ratio in selected_ratios:
        if not 0.0 <= ratio < 1.0:
            raise ValueError(f"ratio must be in [0, 1), got {ratio}")
        if ratio not in spec["ratios"]:
            raise ValueError(f"stage {stage} only runs ratios {spec['ratios']}, "
                             f"got {ratio}")
    selected_seeds = tuple(int(value) for value in (seeds or spec["seeds"]))
    if implementation != "legacy":
        unsupported = [model for model in selected_models
                       if model not in SOURCE_IMPLEMENTATION_MODELS]
        if unsupported:
            raise ValueError(f"model.implementation={implementation!r} only applies to "
                             f"{SOURCE_IMPLEMENTATION_MODELS}; stage {stage} also runs "
                             f"{unsupported}")
    cells = []
    for model in selected_models:
        for ratio in selected_ratios:
            for seed in selected_seeds:
                cells.append({
                    "stage": stage, "kind": spec["kind"], "model": model,
                    "ratio": ratio, "seed": seed, "protocol": spec["protocol"],
                    "mode": spec["mode"], "implementation": implementation,
                    "run_name": run_name_for(stage, model, ratio, seed,
                                             spec["protocol"], spec["mode"],
                                             implementation),
                })
    return cells


def is_complete(run_dir: Path) -> bool:
    """A cell finished only if metrics.json parses and says ``status=complete``."""
    metrics = Path(run_dir) / "metrics.json"
    if not metrics.exists():
        return False
    try:
        payload = json.loads(metrics.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return payload.get("status") == "complete"


def _read_json(path: Path) -> dict | None:
    """Parse ``path`` or return ``None`` (a truncated file must not break a stage)."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


#: Artifacts a finished *training* cell must have left behind.
TRAIN_ARTIFACTS = ("model.pt", "config.json")


def _verdict(complete: bool, reason: str, **evidence) -> dict:
    return {"complete": bool(complete), "reason": reason, "evidence": evidence}


def _same_float(first, second, tolerance: float = 1e-12) -> bool:
    try:
        return abs(float(first) - float(second)) <= tolerance
    except (TypeError, ValueError):
        return False


def _check_train_cell(run_dir: Path, cell: dict, expectation: dict) -> dict:
    """A training cell is reusable when its record and artifacts describe *it*."""
    payload = _read_json(run_dir / "metrics.json")
    if payload is None:
        return _verdict(False, "missing: no parsable metrics.json")
    status = payload.get("status")
    if status != "complete":
        return _verdict(False, f"incomplete: status={status!r}")
    expected_model = expectation.get("model") or cell.get("model")
    model = (payload.get("model") or {}).get("name")
    if expected_model and model != expected_model:
        return _verdict(False, f"other model: {model!r} != {expected_model!r}")
    # Same model *number* under another implementation revision is another run.
    implementation = (payload.get("model") or {}).get("implementation") or "legacy"
    expected_implementation = expectation.get("implementation") or "legacy"
    if implementation != expected_implementation:
        return _verdict(False, f"other implementation: {implementation!r} != "
                               f"{expected_implementation!r}")
    config = payload.get("config") or {}
    runtime = config.get("runtime") or {}
    data = config.get("data") or {}
    expected_seed = expectation.get("seed", cell.get("seed"))
    if expected_seed is not None and runtime.get("seed") is not None \
            and int(runtime["seed"]) != int(expected_seed):
        return _verdict(False, f"other seed: {runtime['seed']} != {expected_seed}")
    expected_ratio = expectation.get("ratio", cell.get("ratio"))
    if expected_ratio is not None and data.get("edge_drop_fraction") is not None \
            and not _same_float(data["edge_drop_fraction"], expected_ratio):
        return _verdict(False, "other edge_drop_fraction: "
                               f"{data['edge_drop_fraction']} != {expected_ratio}")
    dataset = payload.get("dataset") or {}
    recorded_dir = dataset.get("processed_dir")
    if not recorded_dir or not dataset.get("dataset_sha256"):
        return _verdict(False, "legacy: record has no data identity (directory+sha256)")
    expected_dir = expectation.get("dataset_dir") or data.get("processed_dir")
    if expected_dir and Path(str(recorded_dir)) != Path(str(expected_dir)):
        return _verdict(False, f"other dataset: {recorded_dir} != {expected_dir}")
    missing = [name for name in TRAIN_ARTIFACTS if not (run_dir / name).exists()]
    if missing:
        return _verdict(False, f"missing artifact(s): {missing}")
    audit_mode = expectation.get("audit_mode") or "strict"
    audit = payload.get("audit")
    if audit_mode == "off":
        if audit is not None:
            return _verdict(False, "record has an audit block although audit_mode=off")
    elif not isinstance(audit, dict):
        return _verdict(False, "legacy: record has no audit block")
    elif audit.get("status") != "PASS":
        return _verdict(False, f"audit status {audit.get('status')!r}")
    return _verdict(True, "complete", model=model, dataset=str(recorded_dir),
                    dataset_sha256=dataset.get("dataset_sha256"))


def _check_frozen_cell(run_dir: Path, cell: dict, expectation: dict) -> dict:
    """A frozen-evaluation cell is reusable when ``eval.json`` names *this* cell.

    The evaluated dataset may legitimately differ from the training dataset (Stage
    3 scores stage-1 weights on a hard-negative build), so only the directory is
    compared -- never a whole-NPZ hash equality requirement.
    """
    payload = _read_json(run_dir / "eval.json")
    if payload is None:
        return _verdict(False, "missing: no parsable eval.json")
    expected_model = expectation.get("model") or cell.get("model")
    if expected_model and payload.get("model") != expected_model:
        return _verdict(False, f"other model: {payload.get('model')!r} != "
                               f"{expected_model!r}")
    # ``eval.json`` records the revision it rebuilt; a legacy stage-3 invocation must
    # not silently count a source-specific checkpoint as its own cell.
    implementation = payload.get("implementation") or "legacy"
    expected_implementation = expectation.get("implementation") or "legacy"
    if implementation != expected_implementation:
        return _verdict(False, f"other implementation: {implementation!r} != "
                               f"{expected_implementation!r}")
    expected_split = expectation.get("split") or "test"
    if payload.get("split") != expected_split:
        return _verdict(False, f"other split: {payload.get('split')!r} != "
                               f"{expected_split!r}")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return _verdict(False, "no per-channel metrics in eval.json")
    for channel, entry in metrics.items():
        if not isinstance(entry, dict):
            return _verdict(False, f"channel {channel}: metrics is not an object")
        if entry.get("status") != "N/A" and entry.get("average_precision") is None:
            return _verdict(False, f"channel {channel}: no average_precision")
    dataset = payload.get("dataset") or {}
    recorded_dir = dataset.get("processed_dir")
    if not recorded_dir:
        return _verdict(False, "legacy: eval.json has no data identity")
    expected_dir = expectation.get("dataset_dir")
    if expected_dir and Path(str(recorded_dir)) != Path(str(expected_dir)):
        return _verdict(False, f"other dataset: {recorded_dir} != {expected_dir}")
    checkpoint = payload.get("checkpoint")
    if not checkpoint:
        return _verdict(False, "no checkpoint recorded")
    if not Path(str(checkpoint)).exists():
        return _verdict(False, f"checkpoint missing: {checkpoint}")
    return _verdict(True, "complete", model=payload.get("model"),
                    dataset=str(recorded_dir))


def check_cell_completion(run_dir: Path, cell: dict | None = None,
                          expectation: dict | None = None) -> dict:
    """Decide whether a cell may be reused, and say *why* when it may not.

    ``metrics.json`` merely saying ``status == "complete"`` is not enough: the
    record has to belong to this cell (model, seed, ratio, dataset, split, audit
    mode) and every artifact it names has to exist. Records written before the data
    identity was recorded are readable but explicitly **not** reusable.
    """
    run_dir = Path(run_dir)
    cell = cell or {}
    expectation = expectation or {}
    kind = cell.get("kind") or ("evaluate" if (run_dir / "eval.json").exists()
                                else "train")
    if kind == "evaluate":
        return _check_frozen_cell(run_dir, cell, expectation)
    return _check_train_cell(run_dir, cell, expectation)


def is_complete(run_dir: Path, cell: dict | None = None,
                expectation: dict | None = None) -> bool:
    """Thin boolean wrapper around :func:`check_cell_completion`."""
    return check_cell_completion(run_dir, cell, expectation)["complete"]


def collect_metrics(out_dir: Path, cells: list[dict],
                    expectation: dict | None = None) -> list[dict]:
    """Read each cell's record and summarise whether it can be counted.

    A cell that wrote something but failed verification is reported as
    ``incomplete`` with its reason, so a summary never hides a broken cell or lets
    it pass as a finished one.
    """
    rows = []
    for cell in cells:
        run_dir = Path(out_dir) / cell["run_name"]
        row = {key: cell.get(key) for key in ("model", "ratio", "seed", "run_name")}
        verdict = check_cell_completion(run_dir, cell, expectation)
        if cell["kind"] == "evaluate":
            payload = _read_json(run_dir / "eval.json")
            metrics = (payload or {}).get("metrics") or {}
        else:
            payload = _read_json(run_dir / "metrics.json")
            metrics = (payload or {}).get("test") or {}
        if verdict["complete"]:
            row["status"] = "complete"
        else:
            row["status"] = "missing" if payload is None else "incomplete"
        row["reason"] = verdict["reason"]
        # The dataset identity actually used by the cell (see ticket A): a summary
        # that names one directory while the cell recorded another must be visible.
        row["dataset_dir"] = ((payload or {}).get("dataset") or {}).get("processed_dir")
        row["channels"] = {channel: entry.get("average_precision")
                           for channel, entry in metrics.items()
                           if isinstance(entry, dict)}
        row["auroc"] = {channel: entry.get("roc_auc")
                        for channel, entry in metrics.items()
                        if isinstance(entry, dict)}
        rows.append(row)
    return rows


def _ratio_label(ratio) -> str:
    """Column suffix for a removal ratio (``0.5`` -> ``drop50``)."""
    if ratio is None:
        return "no-ratio"
    return f"drop{int(round(float(ratio) * 100)):02d}"


def observation_diagnostics(rows: list[dict]) -> dict:
    """Report repeated ``(model, ratio, seed, channel)`` observations.

    One cell trains once, so seeing the same key twice means two runs claim to be
    the same observation. Averaging them would fake a replicate; the first row is
    kept and the repeat is listed here instead.
    """
    seen: set[tuple] = set()
    duplicates: list[str] = []
    for row in rows:
        if row["status"] != "complete":
            continue
        for channel, value in (row.get("channels") or {}).items():
            if value is None:
                continue
            seed = row.get("seed")
            # A row without a seed cannot be told apart from a replicate, so it is
            # counted as its own observation instead of being dropped as a duplicate.
            key = (row.get("model"), row.get("ratio"),
                   seed if seed is not None else ("row", len(seen)), channel)
            if key in seen:
                duplicates.append(f"{key[0]}/{channel}/{_ratio_label(key[1])}/"
                                  f"seed{seed}")
                continue
            seen.add(key)
    return {"duplicate_observations": duplicates}


def summarise(rows: list[dict]) -> dict:
    """Group by model, channel and removal ratio; seeds are the replicates.

    Stage 4 trains the same model at 0% and 50% removal, so the ratio is part of
    the observation key: averaging across ratios would present two different
    conditions as "replicates" of one. A stage with a single ratio keeps the plain
    ``channel`` column (Stage 1/2/3/5 tables are unchanged).
    """
    ratios = {row.get("ratio") for row in rows if row["status"] == "complete"}
    multi_ratio = len(ratios - {None}) > 1
    table: dict = {}
    for row in rows:
        if row["status"] != "complete":
            continue
        column = None if not multi_ratio else _ratio_label(row.get("ratio"))
        for channel, value in (row.get("channels") or {}).items():
            if value is None:
                continue
            key = channel if column is None else f"{channel}@{column}"
            seeds = table.setdefault(row["model"], {}).setdefault(key, {})
            seed = row.get("seed")
            # Rows without a seed (legacy summaries) are separate observations; rows
            # with the same seed are the same cell and must not be averaged twice.
            sort_key = (0, int(seed)) if seed is not None else (1, len(seeds))
            if sort_key in seeds:      # duplicate observation, reported separately
                continue
            seeds[sort_key] = float(value)
    summary = {}
    for model, per_key in table.items():
        summary[model] = {}
        for key, seeds in per_key.items():
            values = [seeds[sort_key] for sort_key in sorted(seeds)]
            summary[model][key] = {
                "n": len(values),
                "mean_ap": statistics.fmean(values),
                "std_ap": statistics.stdev(values) if len(values) > 1 else 0.0,
                "values": values,
            }
    return summary


def render_markdown(summary: dict, stage: int, rows: list[dict]) -> str:
    spec = STAGES[stage]
    lines = [f"# M5.1 stage {stage}: {spec['title']}", "",
             f"- protocol: {spec.get('protocol')} | edge removal: {spec.get('mode')}",
             f"- cells: {len(rows)} "
             f"({sum(1 for row in rows if row['status'] == 'complete')} complete)",
             "- columns: `channel` unless the stage runs several removal ratios, "
             "in which case each ratio gets its own column (`A@drop00`, `A@drop50`)",
             ""]
    channels = sorted({channel for per_model in summary.values()
                       for channel in per_model})
    if channels:
        lines.append("| model | " + " | ".join(f"{channel} mean AP" for channel in channels)
                     + " |")
        lines.append("| --- | " + " | ".join("---" for _ in channels) + " |")
        for model in sorted(summary):
            cells = []
            for channel in channels:
                entry = summary[model].get(channel)
                cells.append("—" if entry is None else
                             f"{entry['mean_ap']:.4f} ± {entry['std_ap']:.4f} "
                             f"(n={entry['n']})")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
    duplicates = observation_diagnostics(rows)["duplicate_observations"]
    if duplicates:
        lines += ["", f"Duplicate observation keys ({len(duplicates)}): "
                      + ", ".join(duplicates)]
    incomplete_cells = [row for row in rows if row["status"] != "complete" and row.get("run_name")]
    if incomplete_cells:
        described = [f"{row['run_name']} ({row.get('reason') or 'not reuseable'})"
                     for row in incomplete_cells]
        lines += ["", f"Missing/incomplete cells ({len(described)}): "
                      + ", ".join(described)]
    return "\n".join(lines) + "\n"


def _write_summary(out_dir: Path, stage: int, rows: list[dict], settings: dict) -> dict:
    summary = summarise(rows)
    payload = {"stage": stage, "title": STAGES[stage]["title"], "settings": settings,
               "rows": rows, "summary": summary,
               "diagnostics": observation_diagnostics(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"stage{stage}_summary"
    (out_dir / f"{name}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (out_dir / f"{name}.md").write_text(render_markdown(summary, stage, rows),
                                        encoding="utf-8")
    return payload


def _run_audit(dataset_dir: str, protocol: str, edge_removal_mode: str,
               out_dir: Path) -> int:
    """Stage 0: environment/dataset audit only, non-zero exit on FAIL."""
    from cofi_gene.audit import audit_dataset, render_markdown
    from cofi_gene.audit import write_report as write_audit_report
    from cofi_gene.dataset import CoFiDataset

    dataset = CoFiDataset.load(dataset_dir)
    report = audit_dataset(dataset, dataset_dir=dataset_dir, protocol=protocol,
                           edge_removal_mode=edge_removal_mode)
    json_path = out_dir / "audit.json"
    write_audit_report(report, json_path)
    (out_dir / "audit.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"[stage0] status={report['status']} failed={report['failed_ids']} "
          f"warnings={report['warning_ids']} -> {json_path}")
    return 0 if report["status"] == "PASS" else 1


def _train_cell(cell: dict, args, dataset, out_dir: Path, dataset_dir: str) -> None:
    from cofi_gene.config import load_config
    from cofi_gene.train import train_link_prediction

    overrides = {
        "data": {"processed_dir": dataset_dir,
                 "visibility_protocol": cell["protocol"],
                 "edge_removal_mode": cell["mode"],
                 "edge_drop_fraction": cell["ratio"]},
        "runtime": {"seed": cell["seed"], "out_dir": str(out_dir),
                    "run_name": cell["run_name"], "device": args.device},
    }
    implementation = cell.get("implementation") or "legacy"
    if implementation != "legacy":
        # Only the opt-in revision is written; legacy configs stay byte-identical.
        overrides["model"] = {"implementation": implementation}
    optim_override: dict = {}
    if args.epochs is not None:
        optim_override["epochs"] = int(args.epochs)
    if getattr(args, "lr_schedule", None) is not None:
        optim_override["lr_schedule"] = args.lr_schedule
    if getattr(args, "record_budget", False):
        optim_override["record_budget"] = True
    if optim_override:
        overrides["optim"] = optim_override
    config = load_config(Path(args.config_dir) / f"{cell['model']}.yaml", overrides)
    train_link_prediction(dataset, config, device=args.device, out_dir=out_dir,
                          audit_mode=args.audit)


def _evaluate_cell(cell: dict, args, dataset, out_dir: Path, frozen_root: Path,
                   dataset_dir: str) -> None:
    """Stage 3: score a frozen stage-1 checkpoint, no training."""
    from cofi_gene.evaluate import evaluate_checkpoint
    from cofi_gene.manifest import sha256_file, write_json_atomic

    frozen_stage = STAGES[cell["stage"]]["frozen_from_stage"]
    frozen_name = run_name_for(frozen_stage, cell["model"], cell["ratio"], cell["seed"],
                               cell["protocol"], cell["mode"],
                               cell.get("implementation") or "legacy")
    checkpoint = frozen_root / frozen_name / "model.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"missing frozen checkpoint {checkpoint}; run stage {frozen_stage} first "
            "or pass --frozen-from")
    result = evaluate_checkpoint(dataset, checkpoint, split=args.split,
                                 device=args.device, protocol=cell["protocol"],
                                 edge_removal_mode=cell["mode"],
                                 edge_drop_fraction=cell["ratio"])
    npz = Path(dataset_dir) / "dataset.npz"
    result["dataset"] = {"processed_dir": dataset_dir,
                         "dataset_sha256": sha256_file(npz) if npz.exists() else None}
    run_dir = out_dir / cell["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / "eval.json", result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, required=True, choices=sorted(STAGES))
    parser.add_argument("--dataset", required=True, help="processed dataset directory")
    parser.add_argument("--config-dir", default=str(ROOT / "configs"))
    parser.add_argument("--out-dir", default=None, help="default: runs/m5_1/stage<stage>")
    parser.add_argument("--device", default="cpu", help="e.g. cpu / cuda")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override optim.epochs (smoke runs only)")
    parser.add_argument("--only-models", nargs="+", default=None)
    parser.add_argument("--only-ratios", nargs="+", type=float, default=None)
    parser.add_argument("--only-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--frozen-from", default=None,
                        help="stage output dir holding frozen checkpoints "
                             "(default runs/m5_1/stage1)")
    parser.add_argument("--split", choices=("val", "test"), default="test",
                        help="split scored by stage 3 (default test)")
    parser.add_argument("--audit", choices=("strict", "warn", "off"), default="strict")
    parser.add_argument("--model-implementation", choices=MODEL_IMPLEMENTATIONS,
                        default="legacy",
                        help="model semantics for the cells: 'legacy' (default), "
                             "'source_specific_v2' (B4-B7 per-source read-out) or "
                             "'selective_v3' (adds a 'v2'/'v3' run-name suffix)")
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default=None,
                        help="optim.lr_schedule override ('none' | 'cosine'), so the "
                             "final matrix shares one budget across models")
    parser.add_argument("--record-budget", action="store_true",
                        help="write the budget audit block (saturated / epochs_used) "
                             "into every metrics.json of the stage")
    parser.add_argument("--resume", action="store_true",
                        help="skip cells whose metrics.json is complete")
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop the stage at the first failing cell")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the expanded plan and exit")
    args = parser.parse_args(argv)

    cells = plan(args.stage, args.only_models, args.only_ratios, args.only_seeds,
                 implementation=args.model_implementation)
    out_dir = Path(args.out_dir or (ROOT / "runs" / "m5_1" / f"stage{args.stage}"))
    if args.dry_run:
        print(json.dumps({"stage": args.stage, "out_dir": str(out_dir),
                          "cells": cells}, indent=2, sort_keys=True))
        return 0

    spec = STAGES[args.stage]
    if spec["kind"] == "audit":
        return _run_audit(args.dataset, spec.get("protocol") or "cross_view_transfer",
                          spec.get("mode") or "adjacency", out_dir)

    from cofi_gene.dataset import CoFiDataset

    # Resolve the dataset directory exactly once: loading, the resolved config
    # (audit + hash) and every recorded cell must all name this same directory.
    dataset_dir = str(args.dataset)
    dataset = CoFiDataset.load(dataset_dir)
    frozen_root = Path(args.frozen_from or (ROOT / "runs" / "m5_1" / "stage1"))
    settings = {"dataset": dataset_dir, "device": args.device,
                "epochs_override": args.epochs, "audit": args.audit,
                "protocol": spec["protocol"], "edge_removal_mode": spec["mode"],
                "ratios": sorted({cell["ratio"] for cell in cells}),
                "seeds": sorted({cell["seed"] for cell in cells}),
                "model_implementation": args.model_implementation,
                "split": args.split,
                "lr_schedule": args.lr_schedule,
                "record_budget": bool(args.record_budget)}
    failures: list[dict] = []
    expectation = {"dataset_dir": dataset_dir, "split": args.split,
                   "audit_mode": args.audit,
                   "implementation": args.model_implementation}
    # Only opt-in budget settings enter the resume identity, so a directory recorded
    # with the historical constant-lr budget stays resumable.
    if args.lr_schedule is not None:
        expectation["lr_schedule"] = args.lr_schedule
    if args.record_budget:
        expectation["record_budget"] = True
    for index, cell in enumerate(cells, 1):
        run_dir = out_dir / cell["run_name"]
        if args.resume:
            verdict = check_cell_completion(run_dir, cell, expectation)
            if verdict["complete"]:
                print(f"[stage{args.stage}] skip complete: {cell['run_name']}",
                      flush=True)
                continue
            if (run_dir / "metrics.json").exists() or (run_dir / "eval.json").exists():
                print(f"[stage{args.stage}] not reused ({verdict['reason']}): "
                      f"{cell['run_name']}", flush=True)
        print(f"[stage{args.stage}] {index}/{len(cells)} {cell['run_name']}", flush=True)
        try:
            if cell["kind"] == "evaluate":
                _evaluate_cell(cell, args, dataset, out_dir, frozen_root, dataset_dir)
            else:
                _train_cell(cell, args, dataset, out_dir, dataset_dir)
        except Exception as exc:  # keep going so one bad cell does not lose the stage
            failures.append({"cell": cell["run_name"],
                             "error": f"{type(exc).__name__}: {exc}"})
            print(f"[stage{args.stage}] FAILED {cell['run_name']}: {exc}", flush=True)
            if args.fail_fast:
                break
        _write_summary(out_dir, args.stage, collect_metrics(out_dir, cells, expectation),
                       settings)
    rows = collect_metrics(out_dir, cells, expectation)
    _write_summary(out_dir, args.stage, rows, settings)
    complete = sum(1 for row in rows if row["status"] == "complete")
    print(f"[stage{args.stage}] {complete}/{len(rows)} complete; summary -> "
          f"{out_dir / f'stage{args.stage}_summary.json'}")
    if failures:
        print(f"[stage{args.stage}] failures: {json.dumps(failures)}")
        return 1
    return 0 if complete == len(rows) else 1


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())




