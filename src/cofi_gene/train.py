"""Upstream link-prediction trainer for B0-B7 (M2/M3/M4) with a reproducible CLI.

    python -m cofi_gene.train --config configs/b5.yaml --seed 42

Deliberate protocol choices (all recorded in the run JSON):

- Negatives come from the processed dataset, so every model B0-B7 is scored on the
  *same* negative sample; no model gets an easier negative draw.
- Validation decides early stopping; the test split is scored once, with the
  best-validation checkpoint, and never used for tuning.
- Every run writes config, seed, dataset hash, git commit, package versions and
  the full metric history.
- Week 5 (M5) protocol perturbations (missing encoder edges, cross-view masking,
  gene-correspondence shuffle) are optional config keys. When any of them is
  active the run records a ``perturbation`` block; when none is, the run JSON is
  byte-identical to the earlier weeks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

from .audit import audit_dataset, require_pass
from .audit import summarise as audit_summarise
from .audit import write_report as write_audit_report
from .config import (ATTENTION_CANDIDATE_MODES, LR_SCHEDULES, MODEL_IMPLEMENTATIONS,
                     SELECTIVE_IMPLEMENTATION, dump_config, load_config,
                     resolved_config_hash)
from .dataset import CoFiDataset
from .manifest import (git_commit, runtime_versions, sha256_file, utc_timestamp,
                        write_json_atomic)
from .metrics import binary_summary
from .perturbation import (EDGE_REMOVAL_MODES, apply_data_perturbations,
                           cross_view_permutation, permutation_fingerprint)
from .protocols import VISIBILITY_PROTOCOLS

__all__ = ["set_seed", "train_link_prediction", "evaluate_split", "scheduled_lr", "main"]

SPLITS = ("train", "val", "test")


def set_seed(seed: int) -> None:
    """Seed python/numpy/torch identically for every model."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is optional for data-only work
        pass


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError("training needs torch: pip install -e '.[train]'") from exc
    return torch


def _resolve_device(requested: str):
    torch = _require_torch()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {requested!r} requested but CUDA is not available")
    return torch.device(requested)


def _edge_tensor(array, device):
    torch = _require_torch()
    array = np.asarray(array, dtype=np.int64)
    if array.ndim != 2 or array.shape[0] != 2:
        raise ValueError(f"edge array must be [2, E], got {array.shape}")
    return torch.as_tensor(array, dtype=torch.long, device=device)


def evaluate_split(model, x, adjacencies, dataset: CoFiDataset, split: str) -> dict:
    """AUPRC/AUROC per channel on one split, computed with the numpy metrics."""
    torch = _require_torch()
    model.eval()
    result = {}
    with torch.no_grad():
        embeddings = model(x, adjacencies)
        for channel in model.channels:
            part = dataset.channel(channel)
            positives = _edge_tensor(getattr(part, split), x.device)
            negatives = _edge_tensor(getattr(part, f"neg_{split}"), x.device)
            embeddings_channel = embeddings[channel]
            positive_scores = model.score_edges(embeddings_channel, positives,
                                                channel=channel).cpu().numpy()
            negative_scores = model.score_edges(embeddings_channel, negatives,
                                                channel=channel).cpu().numpy()
            scores = np.concatenate([positive_scores, negative_scores])
            labels = np.concatenate([np.ones(positive_scores.size), np.zeros(negative_scores.size)])
            summary = binary_summary(scores, labels)
            summary["n_positives"] = int(positive_scores.size)
            summary["n_negatives"] = int(negative_scores.size)
            result[channel] = summary
    model.train()
    return result


def _negative_strategy(dataset: CoFiDataset) -> dict | None:
    """Negative-sampling strategy recorded at build time (``dataset.meta``)."""
    recorded = dataset.meta.get("negative_sampling") or {}
    if not recorded:
        return None
    return {name: entry.get("strategy") for name, entry in recorded.items()}


def _mean_primary(metrics: dict, key: str = "average_precision") -> float:
    values = [channel[key] for channel in metrics.values() if key in channel]
    if not values:
        raise ValueError(f"no channel reported {key!r}")
    return float(np.mean(values))


def scheduled_lr(base_lr: float, schedule: str, epoch: int, epochs: int) -> float:
    """Learning rate for a 1-based ``epoch`` under ``schedule``.

    ``none`` returns ``base_lr`` unchanged, which is what every historical run did
    (the trainer only assigns it when the schedule is not ``none``, so the constant-lr
    path keeps its exact arithmetic). ``cosine`` anneals to 0 at ``epochs``: a cell
    that stops at the epoch cap is then a converged cell rather than an arbitrary
    snapshot, which is what the midterm budget audit asked for (17 of 24 Stage 5
    cells had their best epoch at the 200-epoch cap).
    """
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"lr schedule must be one of {LR_SCHEDULES}, got {schedule!r}")
    if schedule == "none":
        return float(base_lr)
    span = max(1, int(epochs) - 1)
    progress = min(1.0, max(0.0, (int(epoch) - 1) / span))
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _dataset_directory(config: dict) -> str | None:
    """Directory the run reads its arrays from, or ``None`` for in-memory callers.

    ``runtime.dataset_dir`` wins when a caller sets it explicitly (it is not a
    config-file key, so it never changes a recorded config hash); otherwise the
    resolved ``data.processed_dir`` is the identity. Both the M5.1 audit (A06) and
    the recorded ``dataset_sha256`` read this one value, so a batch entry point
    cannot audit one directory and hash another.
    """
    runtime = config.get("runtime") or {}
    configured = runtime.get("dataset_dir") or (config.get("data") or {}).get(
        "processed_dir")
    return str(configured) if configured else None


def train_link_prediction(dataset: CoFiDataset, config: dict, device: str | None = None,
                          out_dir: str | Path | None = None,
                          evaluate_test: bool = True,
                          audit_mode: str = "strict",
                          audit_roundtrip: bool = False) -> dict:
    """Full training loop; returns the metrics/provenance record written to disk.

    ``evaluate_test=False`` skips the final test-split scoring. It exists so that a
    Week 3 *smoke* run can be honest about never touching the test split; the
    default (``True``) is the unchanged Week 2 behaviour.

    ``audit_mode`` controls the M5.1 pre-flight gate: ``"strict"`` (default) runs
    :func:`cofi_gene.audit.audit_dataset` and aborts on any FAIL, ``"warn"``
    records the failures and continues, ``"off"`` skips the audit entirely.
    """
    torch = _require_torch()
    from torch.nn import functional as F

    from .models import build_adjacencies, build_model

    runtime = config["runtime"]
    optim_cfg = config["optim"]
    model_cfg = config["model"]
    seed = int(runtime["seed"])
    set_seed(seed)
    device_obj = _resolve_device(device or runtime["device"])

    if audit_mode not in ("strict", "warn", "off"):
        raise ValueError("audit_mode must be 'strict', 'warn' or 'off'")
    dataset.validate()
    audit_report = None
    dataset_dir = _dataset_directory(config)
    if audit_mode != "off":
        audit_report = audit_dataset(
            dataset, dataset_dir=dataset_dir, config=config,
            include_roundtrip=audit_roundtrip)
        if audit_mode == "strict":
            require_pass(audit_report)   # key errors must stop the run here
    # Week 5/5.1: visibility protocol + optional edge removal. They only shrink
    # what the encoder may see (``encode_edges``) plus, for the strict protocol or
    # supervision-aware removal, the training positives; val/test positives and
    # the negative sample never change.
    dataset, perturbation = apply_data_perturbations(dataset, config)
    if perturbation["changed"]:
        dataset.validate()   # the perturbed graph must still pass every leakage guard
    misalign = bool((config.get("data") or {}).get("misalign_cross_view", False))
    # Model semantics (Task A): absent key = the legacy revision every run before
    # 2026-12-05 used, so old configs rebuild byte-identically.
    implementation = model_cfg.get("implementation", "legacy")
    model = build_model(model_cfg["name"], feature_dim=dataset.num_features,
                        hidden_dim=int(model_cfg["hidden_dim"]),
                        num_layers=int(model_cfg["num_layers"]),
                        dropout=float(model_cfg["dropout"]),
                        fusion_dim=int(model_cfg["fusion_dim"]),
                        edge_head=model_cfg["edge_head"],
                        # B5 only; absent keys keep the module defaults so the
                        # B0-B4 resolved configs (and their run names) are unchanged.
                        attention_heads=int(model_cfg.get("attention_heads", 4)),
                        attention_dropout=model_cfg.get("attention_dropout"),
                        attention_residual=bool(model_cfg.get("attention_residual", False)),
                        # B6/B7 only; absent keys keep the module defaults.
                        feedback_alpha=float(model_cfg.get("feedback_alpha", 0.1)),
                        feedback_margin=float(model_cfg.get("feedback_margin", 0.5)),
                        # selective_v3 only (2026-12-08): both default off, and both
                        # are refused for legacy/v2 rather than silently ignored.
                        export_gate=bool(model_cfg.get("export_gate", False)),
                        attention_candidates=str(model_cfg.get("attention_candidates",
                                                               "two")),
                        implementation=implementation,
                        ).to(device_obj)
    if misalign:
        # Week 5 (M5) control: break the A/B gene correspondence in fusion only.
        permutation = cross_view_permutation(dataset.num_nodes, seed)
        model.set_cross_view_permutation(permutation)
        perturbation["misalign_cross_view"] = True
        perturbation["cross_view"] = {
            "channel": model.cross_view_channel,
            "permutation_sha256": permutation_fingerprint(permutation),
        }

    x = torch.as_tensor(dataset.X, dtype=torch.float32, device=device_obj)
    encode_edges, encode_weights = {}, {}
    for channel in model.channels:
        part = dataset.channel(channel)
        encode_edges[channel] = _edge_tensor(part.encode_edges, device_obj)
        encode_weights[channel] = torch.as_tensor(part.encode_weights, dtype=torch.float32,
                                                  device=device_obj)
    adjacencies = build_adjacencies(encode_edges, encode_weights, dataset.num_nodes)
    # B6/B7 additionally need the *masked training graph* itself (edge_index +
    # channel weights) to score and reweight it. This is `encode_edges`, i.e. the
    # graph the encoder is allowed to see -- never part.train/val/test, which are
    # supervision positives (CoFiDataset.validate() already guarantees the held-out
    # positives are absent from encode_edges).
    if getattr(model, "uses_feedback", False):
        model.set_encoding_graphs(encode_edges, encode_weights, dataset.num_nodes)

    # A parameter-free model (B0 with ``feature_dim == fusion_dim``: identity plus
    # the default dot head) has nothing to optimise, and ``torch.optim.Adam``
    # raises on an empty parameter list. Score it once and record zero steps so a
    # budget table cannot report this cell as "training reached the epoch cap".
    trainable_parameters = [parameter for parameter in model.parameters()
                            if parameter.requires_grad]
    optimizer = None
    if trainable_parameters:
        optimizer = torch.optim.Adam(trainable_parameters, lr=float(optim_cfg["lr"]),
                                     weight_decay=float(optim_cfg["weight_decay"]))
    epochs = int(optim_cfg["epochs"])
    eval_every = max(1, int(optim_cfg["eval_every"]))
    patience = int(optim_cfg["early_stop_patience"])
    grad_clip = float(optim_cfg["grad_clip"])
    # 2026-12-08 budget knobs. ``none``/``0``/``False`` are the historical values,
    # so a config without these keys trains and records exactly as before.
    schedule = str(optim_cfg.get("lr_schedule", "none"))
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"optim.lr_schedule must be one of {LR_SCHEDULES}, "
                         f"got {schedule!r}")
    base_lr = float(optim_cfg["lr"])
    export_weight = float(optim_cfg.get("export_loss_weight", 0.0))
    record_budget = bool(optim_cfg.get("record_budget", False))
    if export_weight < 0.0:
        raise ValueError("optim.export_loss_weight must be >= 0")
    if export_weight > 0.0 and not bool(getattr(model, "has_export_gate", False)):
        raise ValueError(
            "optim.export_loss_weight scores the export vector against the training "
            "edges, so it needs an export gate: set model.export_gate: true with "
            f"model.implementation={SELECTIVE_IMPLEMENTATION!r}")

    history: list[dict] = []
    best = {"epoch": 0, "val_ap": float("-inf"), "state": None}
    stale = 0
    optimizer_steps = 0
    # Publish the destination early: a previous attempt may have left a complete
    # record here, and a crash from now on must not be read as "this cell is still
    # finished" (ticket E). The artifacts are written *after* the loop, and the
    # completion record last.
    target_dir = Path(out_dir or runtime["out_dir"])
    run_name = runtime.get("run_name") or (
        f"{model_cfg['name']}_seed{seed}_{resolved_config_hash(config)}")
    run_dir = target_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / "metrics.json",
                      {"run_name": run_name, "status": "running",
                       "started_at": utc_timestamp()})

    if optimizer is None:
        model.eval()
        best["val_ap"] = _mean_primary(evaluate_split(model, x, adjacencies, dataset,
                                                     "val"))
    else:
        for epoch in range(1, epochs + 1):
            if schedule != "none":
                current_lr = scheduled_lr(base_lr, schedule, epoch, epochs)
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
            model.train()
            optimizer.zero_grad()
            if export_weight > 0.0:
                # One pass that also returns the export vector: same arithmetic as
                # forward(), no second encoding and no second dropout draw.
                embeddings, export = model.forward_with_export(x, adjacencies)
            else:
                embeddings, export = model(x, adjacencies), None
            loss_sum = 0.0
            edges_by_channel = {}
            for channel in model.channels:
                part = dataset.channel(channel)
                positives = _edge_tensor(part.train, device_obj)
                negatives = _edge_tensor(part.neg_train, device_obj)
                edges_by_channel[channel] = (positives, negatives)
                logits = torch.cat([
                    model.score_edges(embeddings[channel], positives, channel=channel),
                    model.score_edges(embeddings[channel], negatives, channel=channel)])
                labels = torch.cat([torch.ones(positives.shape[1], device=device_obj),
                                    torch.zeros(negatives.shape[1], device=device_obj)])
                loss_sum = loss_sum + F.binary_cross_entropy_with_logits(logits, labels)
            loss = loss_sum / len(model.channels)
            if export is not None:
                # Auxiliary term (selective_v3 + optim.export_loss_weight): the
                # *exported* vector must also explain the observed training edges of
                # every channel. This is the only gradient the zero-initialised
                # view-selection gate receives, and it reads ``part.train`` /
                # ``neg_train`` only -- never a validation or test edge.
                aux_sum = 0.0
                for channel, (positives, negatives) in edges_by_channel.items():
                    export_logits = torch.cat([
                        model.score_edges(export, positives, channel=channel),
                        model.score_edges(export, negatives, channel=channel)])
                    export_labels = torch.cat([
                        torch.ones(positives.shape[1], device=device_obj),
                        torch.zeros(negatives.shape[1], device=device_obj)])
                    aux_sum = aux_sum + F.binary_cross_entropy_with_logits(
                        export_logits, export_labels)
                loss = loss + export_weight * (aux_sum / len(model.channels))
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer_steps = epoch

            record = {"epoch": epoch, "train_loss": float(loss.detach())}
            if schedule != "none":
                # Only under an explicit schedule, so a constant-lr run keeps its
                # historical history block byte for byte.
                record["lr"] = float(optimizer.param_groups[0]["lr"])
            if epoch % eval_every == 0 or epoch == epochs:
                val_metrics = evaluate_split(model, x, adjacencies, dataset, "val")
                record["val"] = val_metrics
                val_ap = _mean_primary(val_metrics)
                record["val_mean_ap"] = val_ap
                if val_ap > best["val_ap"]:
                    best = {"epoch": epoch, "val_ap": val_ap,
                            "state": {key: value.detach().clone()
                                      for key, value in model.state_dict().items()}}
                    stale = 0
                else:
                    stale += 1
            history.append(record)
            if stale * eval_every >= patience:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    val_metrics = evaluate_split(model, x, adjacencies, dataset, "val")
    test_metrics = (evaluate_split(model, x, adjacencies, dataset, "test")
                    if evaluate_test else None)
    active_perturbation = bool(perturbation["changed"] or misalign)
    # Budget audit block: only when the run opted in (``optim.record_budget``, a
    # non-default ``lr_schedule`` or the export auxiliary loss). ``saturated`` is the
    # flag the midterm report was missing: best epoch == the epoch cap means the
    # budget, not the mechanism, may be the binding constraint.
    budget_block = None
    if record_budget or schedule != "none" or export_weight > 0.0:
        budget_block = {
            "lr_schedule": schedule,
            "base_lr": base_lr,
            "epochs": epochs,
            "epochs_used": int(optimizer_steps),
            "best_epoch": int(best["epoch"]),
            "saturated": bool(optimizer_steps and best["epoch"] >= epochs),
            "final_lr": (None if optimizer is None
                         else float(optimizer.param_groups[0]["lr"])),
            "export_loss_weight": float(export_weight),
        }

    processed = dataset_dir
    npz_path = Path(processed) / "dataset.npz" if processed else None
    meta_path = Path(processed) / "dataset.json" if processed else None
    record = {
        "run_name": run_name,
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "versions": runtime_versions(),
        "config": config,
        "model": {
            "name": model_cfg["name"],
            "channels": list(model.channels),
            "parameter_count": model.parameter_count(),
            # B0 without a projection has zero; a budget table must not treat the
            # resulting "best epoch = 0" as a saturated training budget.
            "trainable_parameters": sum(parameter.numel()
                                        for parameter in trainable_parameters),
            "output_dim": model.output_dim,
            "fusion_kind": model.fusion_kind,
            "edge_heads": ("per_channel" if model.channel_heads is not None
                           else "shared"),
            # Which semantics produced this state_dict. ``legacy`` is recorded too:
            # a checkpoint is only reusable where the revision matches.
            "implementation": model.implementation,
            # selective_v3 only, so v2/legacy metrics.json stay byte-identical.
            **({"selective": {
                "export_gate": bool(getattr(model, "has_export_gate", False)),
                "attention_candidates": getattr(model, "attention_candidates", "two")}}
               if model.implementation == SELECTIVE_IMPLEMENTATION else {}),
            **({"source_specific": True,
                "source_readout": model.readout is not None,
                **({"attention_residual": bool(model.fusion.residual)}
                   if hasattr(model.fusion, "residual") else {})}
               if model.source_specific else {}),
            # Only B6/B7 record these, so B0-B5 metrics.json stay byte-identical.
            **({"uses_feedback": True,
                "feedback": {"alpha": model.feedback.alpha,
                             "margin": model.feedback.margin,
                             "base_model": model.base_name}}
               if getattr(model, "uses_feedback", False) else {}),
        },
        "dataset": {
            "processed_dir": str(processed) if processed else None,
            "dataset_sha256": (sha256_file(npz_path)
                               if npz_path is not None and npz_path.exists() else None),
            # node order, feature identity and target splits live in dataset.json,
            # so its hash pins the part of the identity the NPZ bytes cannot show
            "dataset_json_sha256": (sha256_file(meta_path)
                                    if meta_path is not None and meta_path.exists()
                                    else None),
            "num_nodes": dataset.num_nodes,
            "num_features": dataset.num_features,
            "meta": dataset.meta,
        },
        "best_epoch": best["epoch"],
        "best_val_mean_ap": best["val_ap"],
        # 0 for a parameter-free model: nothing was optimised (see ticket C).
        "optimizer_steps": optimizer_steps,
        # Written only when the run opted in, so every historical metrics.json keeps
        # its exact key set.
        **({"budget": budget_block} if budget_block is not None else {}),
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
        "notes": [
            (("test split scored once with the best-validation checkpoint"
              if optimizer_steps else
              "no trainable parameters (e.g. B0 with feature_dim == fusion_dim and "
              "a dot head): scored once without optimisation, 0 optimizer steps")
             if evaluate_test else
             "test split NOT scored: smoke run launched with evaluate_test=False"),
            "negatives reused from the dataset build so all models see the same draw",
            (f"M5.1 dataset audit: status={audit_report['status']} "
             f"({audit_report['counts']['failed']} failed, "
             f"{audit_report['counts']['warnings']} warning)"
             if audit_report is not None else "M5.1 dataset audit skipped (audit_mode=off)"),
        ],
        "status": "complete",
        "finished_at": utc_timestamp(),
        "protocol": {
            "visibility_protocol": perturbation["visibility_protocol"],
            "edge_removal_mode": perturbation["edge_removal_mode"],
            "drop_channels": perturbation["drop_channels"],
            "edge_drop_fraction": perturbation["edge_drop_fraction"],
            "negative_strategy": _negative_strategy(dataset),
            "changed": active_perturbation,
        },
        "audit": audit_summarise(audit_report) if audit_report is not None else None,
    }
    if active_perturbation:
        record["perturbation"] = perturbation
        record["notes"].append(
            "protocol perturbation applied on top of the unchanged dataset.npz "
            f"(edge_drop_fraction={perturbation['edge_drop_fraction']}, "
            f"mask_other_view={perturbation['mask_other_view']}, "
            f"misalign_cross_view={misalign}); val/test positives and the negative "
            "sample are unchanged")
    if budget_block is not None:
        record["notes"].append(
            "budget audit: "
            f"lr_schedule={budget_block['lr_schedule']} "
            f"epochs_used={budget_block['epochs_used']} "
            f"best_epoch={budget_block['best_epoch']} "
            f"saturated={budget_block['saturated']}"
            + (f"; the training loss includes optim.export_loss_weight="
               f"{budget_block['export_loss_weight']} on the exported vector "
               "(selective_v3 export gate)" if export_weight > 0.0 else ""))
    # Publish order matters: every artifact the completion record names is written
    # first, and the record itself is written last through an atomic replace. A
    # crash therefore leaves either the "running" marker or a stale-but-consistent
    # older record, never a "complete" claim about missing/partial files (E).
    if audit_report is not None:
        write_audit_report(audit_report, run_dir / "audit.json")
    dump_config(config, run_dir / "config.json")
    weights_path = run_dir / "model.pt"
    temporary_weights = run_dir / ".model.pt.tmp"
    torch.save({"state_dict": model.state_dict(), "config": config,
                "model_name": model_cfg["name"], "seed": seed}, temporary_weights)
    temporary_weights.replace(weights_path)
    write_json_atomic(run_dir / "metrics.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m cofi_gene.train --config ... --seed ...``."""
    parser = argparse.ArgumentParser(
        prog="cofi_gene.train",
        description="Train one upstream model (B0-B7) on a processed CoFi-Gene dataset.")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--seed", type=int, default=None, help="override runtime.seed")
    parser.add_argument("--dataset", default=None, help="override data.processed_dir")
    parser.add_argument("--device", default=None, help="override runtime.device (cpu/cuda)")
    parser.add_argument("--out-dir", default=None, help="override runtime.out_dir")
    parser.add_argument("--run-name", default=None, help="override runtime.run_name")
    parser.add_argument("--epochs", type=int, default=None, help="override optim.epochs")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate config and dataset, print a summary, then exit")
    parser.add_argument("--skip-test", action="store_true",
                        help="do not score the test split at all (Week 3 smoke runs)")
    parser.add_argument("--edge-drop-fraction", type=float, default=None,
                        help="Week 5 (M5): drop this fraction of the encoder "
                             "(training) edges, e.g. 0.1 / 0.3 / 0.5")
    parser.add_argument("--mask-other-view", action="store_true",
                        help="Week 5 (M5): also hide each view's held-out pairs in "
                             "the other view (D-016 'both views masked')")
    parser.add_argument("--misalign-cross-view", action="store_true",
                        help="Week 5 (M5): break the A/B gene correspondence inside "
                             "fusion (experiment 3 control)")
    parser.add_argument("--visibility-protocol", choices=VISIBILITY_PROTOCOLS, default=None,
                        help="M5.1: cross-view visibility protocol "
                             "(default cross_view_transfer; mask_other_view maps to "
                             "dual_view_strict_holdout)")
    parser.add_argument("--edge-removal-mode", choices=EDGE_REMOVAL_MODES, default=None,
                        help="M5.1: 'adjacency' (M5 Mode 1, supervision kept) or "
                             "'supervision_aware' (Mode 2, training positives removed too)")
    parser.add_argument("--drop-channels", nargs="+", default=None, metavar="CHANNEL",
                        help="M5.1: only damage these channels (default: all channels)")
    parser.add_argument("--audit", choices=("strict", "warn", "off"), default="strict",
                        help="M5.1: pre-flight dataset audit; 'strict' aborts on any FAIL")
    parser.add_argument("--model-implementation", choices=MODEL_IMPLEMENTATIONS,
                        default=None,
                        help="model semantics: 'legacy' (default), "
                             "'source_specific_v2' (per-source B4-B7 read-out, "
                             "B6/B7 fuse before the feedback update) or "
                             "'selective_v3' (v2 + opt-in export_gate / "
                             "attention_candidates)")
    parser.add_argument("--export-gate", action="store_true",
                        help="selective_v3: per-gene view selection on the exported "
                             "vector (needs --model-implementation selective_v3)")
    parser.add_argument("--attention-candidates", choices=ATTENTION_CANDIDATE_MODES,
                        default=None,
                        help="selective_v3: attention candidate set; 'two' (default) "
                             "or 'bank' (own/cross/mean/diff, B5/B6 only)")
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default=None,
                        help="optim.lr_schedule override: 'none' (constant, default) "
                             "or 'cosine' (anneal to 0 over optim.epochs)")
    parser.add_argument("--export-loss-weight", type=float, default=None,
                        help="optim.export_loss_weight override: weight of the "
                             "auxiliary BCE on the exported vector (needs "
                             "--export-gate); 0 keeps the gate at the identity")
    parser.add_argument("--record-budget", action="store_true",
                        help="write the budget audit block (epochs_used / saturated / "
                             "final_lr) into metrics.json")
    parser.add_argument("--audit-roundtrip", action="store_true",
                        help="M5.1: also verify save/load stability (slower on big data)")
    args = parser.parse_args(argv)

    overrides: dict = {}
    if args.seed is not None:
        overrides.setdefault("runtime", {})["seed"] = args.seed
    if args.device is not None:
        overrides.setdefault("runtime", {})["device"] = args.device
    if args.out_dir is not None:
        overrides.setdefault("runtime", {})["out_dir"] = args.out_dir
    if args.run_name is not None:
        overrides.setdefault("runtime", {})["run_name"] = args.run_name
    if args.epochs is not None:
        overrides.setdefault("optim", {})["epochs"] = args.epochs
    if args.dataset is not None:
        overrides.setdefault("data", {})["processed_dir"] = args.dataset
    if args.edge_drop_fraction is not None:
        overrides.setdefault("data", {})["edge_drop_fraction"] = args.edge_drop_fraction
    if args.mask_other_view:
        overrides.setdefault("data", {})["mask_other_view"] = True
    if args.misalign_cross_view:
        overrides.setdefault("data", {})["misalign_cross_view"] = True
    if args.visibility_protocol is not None:
        overrides.setdefault("data", {})["visibility_protocol"] = args.visibility_protocol
    if args.edge_removal_mode is not None:
        overrides.setdefault("data", {})["edge_removal_mode"] = args.edge_removal_mode
    if args.drop_channels is not None:
        overrides.setdefault("data", {})["drop_channels"] = list(args.drop_channels)
    if args.model_implementation is not None:
        overrides.setdefault("model", {})["implementation"] = args.model_implementation
    if args.export_gate:
        overrides.setdefault("model", {})["export_gate"] = True
    if args.attention_candidates is not None:
        overrides.setdefault("model", {})["attention_candidates"] = args.attention_candidates
    if args.lr_schedule is not None:
        overrides.setdefault("optim", {})["lr_schedule"] = args.lr_schedule
    if args.export_loss_weight is not None:
        overrides.setdefault("optim", {})["export_loss_weight"] = args.export_loss_weight
    if args.record_budget:
        overrides.setdefault("optim", {})["record_budget"] = True

    config = load_config(args.config, overrides)
    dataset = CoFiDataset.load(config["data"]["processed_dir"])
    summary = dataset.validate()
    if args.dry_run:
        audit_result = (audit_dataset(dataset, dataset_dir=config["data"]["processed_dir"],
                                     config=config, include_roundtrip=args.audit_roundtrip)
                        if args.audit != "off" else None)
        print(json.dumps({"config": config, "dataset": summary,
                          "audit": audit_result}, indent=2, sort_keys=True, default=str))
        return 0

    try:
        record = train_link_prediction(dataset, config, device=args.device,
                                       out_dir=args.out_dir,
                                       evaluate_test=not args.skip_test,
                                       audit_mode=args.audit,
                                       audit_roundtrip=args.audit_roundtrip)
    except ImportError as exc:  # torch missing
        print(f"[cofi_gene.train] {exc}", file=sys.stderr)
        return 2

    test_ap = ("skipped (--skip-test)" if record["test"] is None else
               {channel: metrics.get("average_precision")
                for channel, metrics in record["test"].items()})
    print(f"[cofi_gene.train] run={record['run_name']} "
          f"best_epoch={record['best_epoch']} "
          f"val_mean_ap={record['best_val_mean_ap']:.4f} "
          f"test_ap={json.dumps(test_ap, sort_keys=True)}")
    if "perturbation" in record:
        perturb = record["perturbation"]
        print("[cofi_gene.train] perturbation="
              f"edge_drop_fraction={perturb['edge_drop_fraction']} "
              f"mask_other_view={perturb['mask_other_view']} "
              f"misalign_cross_view={bool(perturb.get('misalign_cross_view'))} "
              f"edge_removal_mode={perturb['edge_removal_mode']} "
              f"visibility_protocol={perturb['visibility_protocol']}")
    if record.get("audit"):
        audit_block = record["audit"]
        print(f"[cofi_gene.train] audit={audit_block['status']} "
              f"failed={audit_block['failed_ids']} warnings={audit_block['warning_ids']}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())


