"""Evaluate a saved upstream checkpoint on a processed dataset (M5.1 Stage 3).

Stage 3 of the M5.1 experiment matrix evaluates *already trained* checkpoints on a
hard-negative candidate set instead of retraining everything. That needs a code
path that

* rebuilds the model from the checkpoint's own recorded config (so B0-B7 keep
  their exact definitions and hidden dimensions),
* applies the same visibility protocol / edge removal as the training run,
* loads the frozen weights and scores the dataset's fixed positives and negatives.

Nothing is optimised here and the test split is only scored, never selected on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import CoFiDataset
from .metrics import binary_summary

__all__ = ["load_checkpoint", "build_model_from_checkpoint", "evaluate_checkpoint",
           "score_split", "resolve_protocol_config", "dataset_identity",
           "prepare_checkpoint_inputs", "checkpoint_protocol_notes"]

#: Config keys that describe the *data* protocol a run was trained under. A frozen
#: evaluation starts from these, then applies only the explicitly requested ones.
PROTOCOL_KEYS = ("visibility_protocol", "mask_other_view", "edge_removal_mode",
                 "edge_drop_fraction", "drop_channels", "misalign_cross_view")


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    """Load a ``model.pt`` written by ``cofi_gene.train``."""
    import torch

    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"{path} is not a cofi_gene checkpoint (missing state_dict)")
    return payload


def score_split(model, x, adjacencies, dataset: CoFiDataset, split: str) -> dict:
    """AUPRC/AUROC per channel on one split (mirrors ``train.evaluate_split``)."""
    import torch

    from .train import _edge_tensor

    model.eval()
    result: dict = {}
    with torch.no_grad():
        embeddings = model(x, adjacencies)
        for channel in model.channels:
            part = dataset.channel(channel)
            positives = _edge_tensor(getattr(part, split), x.device)
            negatives = _edge_tensor(getattr(part, f"neg_{split}"), x.device)
            vectors = embeddings[channel]
            positive_scores = model.score_edges(vectors, positives,
                                                channel=channel).cpu().numpy()
            negative_scores = model.score_edges(vectors, negatives,
                                                channel=channel).cpu().numpy()
            if positive_scores.size == 0 or negative_scores.size == 0:
                result[channel] = {"status": "N/A",
                                   "n_positives": int(positive_scores.size),
                                   "n_negatives": int(negative_scores.size)}
                continue
            scores = np.concatenate([positive_scores, negative_scores])
            labels = np.concatenate([np.ones(positive_scores.size),
                                     np.zeros(negative_scores.size)])
            summary = binary_summary(scores, labels)
            summary["n_positives"] = int(positive_scores.size)
            summary["n_negatives"] = int(negative_scores.size)
            result[channel] = summary
    return result


def build_model_from_checkpoint(checkpoint: dict, feature_dim: int,
                                device: str = "cpu"):
    """Rebuild the exact B0-B7 module recorded inside a checkpoint.

    Shared by frozen evaluation, the downstream embedding export and the Week 7
    feedback-case export, so all three use the model's *own* recorded config instead
    of a hand-copied constructor call.

    The implementation revision is dispatched from the same ``model.implementation``
    key the trainer writes; a checkpoint without it is the legacy revision (every run
    before 2026-12-05). ``load_state_dict`` is **strict**: weights of an unknown
    provenance that do not match the rebuilt structure raise instead of silently
    producing a model with missing/extra parameters.
    """
    import torch

    from .models import build_model

    run_config = checkpoint.get("config")
    if not run_config:
        raise ValueError("checkpoint has no config; cannot rebuild the model")
    model_cfg = run_config["model"]
    implementation = model_cfg.get("implementation", "legacy")
    model = build_model(model_cfg["name"], feature_dim=feature_dim,
                        hidden_dim=int(model_cfg["hidden_dim"]),
                        num_layers=int(model_cfg["num_layers"]),
                        dropout=float(model_cfg["dropout"]),
                        fusion_dim=int(model_cfg["fusion_dim"]),
                        edge_head=model_cfg["edge_head"],
                        attention_heads=int(model_cfg.get("attention_heads", 4)),
                        attention_dropout=model_cfg.get("attention_dropout"),
                        attention_residual=bool(model_cfg.get("attention_residual",
                                                              False)),
                        feedback_alpha=float(model_cfg.get("feedback_alpha", 0.1)),
                        feedback_margin=float(model_cfg.get("feedback_margin", 0.5)),
                        # selective_v3 switches (2026-12-08). Absent keys keep the
                        # defaults, so every legacy/v2 checkpoint rebuilds exactly as
                        # before; a v3 checkpoint that switched them on is rebuilt with
                        # them on, so the strict load below still means something.
                        export_gate=bool(model_cfg.get("export_gate", False)),
                        attention_candidates=str(model_cfg.get("attention_candidates",
                                                               "two")),
                        implementation=implementation,
                        ).to(torch.device(device))
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except RuntimeError as exc:
        raise ValueError(
            f"checkpoint state_dict does not match model {model_cfg['name']!r} "
            f"rebuilt with implementation={implementation!r}: {exc}. The weights were "
            "produced by a different implementation revision or structure; they are "
            "NOT reinterpreted under the requested semantics (missing keys are never "
            "tolerated)") from exc
    return model, run_config


def resolve_protocol_config(run_config: dict, *, protocol: str | None = None,
                            edge_removal_mode: str | None = None,
                            edge_drop_fraction: float | None = None,
                            drop_channels=None) -> tuple[dict, dict]:
    """The checkpoint's own data protocol, with explicit overrides laid on top.

    Starting from an empty ``data`` block (the pre-fix behaviour) silently dropped
    the removal fraction and the strict-masking protocol, so a frozen evaluation
    scored a *different* graph than training. Here the checkpoint config is copied
    first and only genuinely passed arguments replace it -- and an explicit ``0.0``
    is applied, because that is the only way to ask for "no removal" on purpose.
    """
    data = {key: value for key, value in (run_config.get("data") or {}).items()
            if key in PROTOCOL_KEYS}
    applied: dict = {}
    if protocol is not None:
        data["visibility_protocol"] = protocol
        # A legacy flag would now contradict the explicit protocol (and the
        # perturbation layer refuses both), so the replacement wins.
        data.pop("mask_other_view", None)
        applied["visibility_protocol"] = protocol
    if edge_removal_mode is not None:
        data["edge_removal_mode"] = edge_removal_mode
        applied["edge_removal_mode"] = edge_removal_mode
    if edge_drop_fraction is not None:
        data["edge_drop_fraction"] = float(edge_drop_fraction)
        applied["edge_drop_fraction"] = float(edge_drop_fraction)
    if drop_channels is not None:
        data["drop_channels"] = list(drop_channels)
        applied["drop_channels"] = list(drop_channels)
    seed = int((run_config.get("runtime") or {}).get("seed", 42))
    return {"data": data, "runtime": {"seed": seed}}, applied


def checkpoint_protocol_notes(run_config: dict) -> dict:
    """What the checkpoint itself recorded, and what it cannot prove.

    A pre-M5.1 checkpoint has no protocol keys at all; the evaluation then falls
    back to the defaults and must say so instead of implying it reproduced training.
    """
    data = run_config.get("data") or {}
    recorded = {key: data[key] for key in PROTOCOL_KEYS if key in data}
    unverifiable: list[str] = []
    if "visibility_protocol" not in data:
        if "mask_other_view" in data:
            recorded["visibility_protocol"] = (
                "dual_view_strict_holdout" if data["mask_other_view"]
                else "cross_view_transfer")
        else:
            unverifiable.append("visibility_protocol")
    if "edge_removal_mode" not in data:
        unverifiable.append("edge_removal_mode")
    if "edge_drop_fraction" not in data:
        unverifiable.append("edge_drop_fraction")
    return {"recorded": recorded, "unverifiable": unverifiable,
            "seed": int((run_config.get("runtime") or {}).get("seed", 42))}


def dataset_identity(dataset: CoFiDataset) -> dict:
    """Hashes of the ordered nodes, features, encoder graphs and positive splits.

    ``dataset_sha256`` (the NPZ bytes) cannot show node order or which pairs ended
    up in which split, so a frozen evaluation records these per-array digests next
    to it.
    """
    from .manifest import sha256_array

    identity = {
        "num_nodes": int(dataset.num_nodes),
        "num_features": int(dataset.num_features),
        "gene_ids_sha256": sha256_array(
            np.asarray([str(gene) for gene in dataset.gene_ids], dtype="U")),
        "features_sha256": sha256_array(dataset.X),
        "channels": {},
    }
    for name in dataset.channel_names:
        part = dataset.channel(name)
        identity["channels"][name] = {
            "num_encode_edges": int(np.asarray(part.encode_edges).shape[1]),
            "num_train": int(np.asarray(part.train).shape[1]),
            "num_val": int(np.asarray(part.val).shape[1]),
            "num_test": int(np.asarray(part.test).shape[1]),
            "encode_edges_sha256": sha256_array(part.encode_edges),
            "encode_weights_sha256": sha256_array(part.encode_weights),
            "train_sha256": sha256_array(part.train),
            "val_sha256": sha256_array(part.val),
            "test_sha256": sha256_array(part.test),
        }
    return identity


def _restore_misalignment(model, run_config: dict, num_nodes: int, seed: int) -> dict:
    """Re-register the Week 5 gene-correspondence shuffle the run trained with.

    ``cross_view_perm`` is a **non-persistent** buffer, so ``load_state_dict`` cannot
    bring it back; it is regenerated from ``(num_nodes, seed)`` exactly as the
    trainer does. Without this, a misaligned checkpoint would be scored as if the
    control had never been switched on.
    """
    from .perturbation import cross_view_permutation, permutation_fingerprint

    if not bool((run_config.get("data") or {}).get("misalign_cross_view", False)):
        return {"applied": False}
    permutation = cross_view_permutation(num_nodes, seed)
    model.set_cross_view_permutation(permutation)
    return {"applied": True, "channel": model.cross_view_channel,
            "permutation_sha256": permutation_fingerprint(permutation)}


def _normalise_override(value):
    """Normalise a protocol value so ``0`` and ``0.0`` (or list/tuple) compare equal."""
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def prepare_checkpoint_inputs(dataset: CoFiDataset, checkpoint,
                              device: str = "cpu", protocol: str | None = None,
                              edge_removal_mode: str | None = None,
                              edge_drop_fraction: float | None = None,
                              drop_channels=None, config: dict | None = None) -> dict:
    """A frozen checkpoint plus *its own* data protocol, graphs and model.

    This is the one place that turns "a checkpoint and a dataset" into the inputs a
    forward pass needs: the recorded config is replayed (strict masking, edge-removal
    mode and fraction, damaged channels), the Week 5 gene shuffle is regenerated from
    ``(num_nodes, seed)`` because it is a non-persistent buffer, and the channel
    encodings the model may read are registered for B6/B7.

    Shared by frozen evaluation (Stage 3), the M6 downstream embedding export and the
    Week 7 feedback case, so none of them can silently score a different graph than
    the one the checkpoint was trained on.

    ``checkpoint`` may be a payload dict or a path. ``config`` overrides the stored
    config (kept for the M5.1 public API); every explicitly passed protocol argument
    is applied on top and named in ``overrides``.
    """
    import torch

    from .models import build_adjacencies
    from .perturbation import apply_data_perturbations

    source = checkpoint
    if isinstance(checkpoint, (str, Path)):
        checkpoint = load_checkpoint(checkpoint, map_location=device)
    if config is not None:
        checkpoint = {**checkpoint, "config": config}
    model, run_config = build_model_from_checkpoint(checkpoint, dataset.num_features,
                                                    device=device)
    model.eval()

    perturb_config, overrides = resolve_protocol_config(
        run_config, protocol=protocol, edge_removal_mode=edge_removal_mode,
        edge_drop_fraction=edge_drop_fraction, drop_channels=drop_channels)
    notes = checkpoint_protocol_notes(run_config)
    prepared, perturbation = apply_data_perturbations(dataset, perturb_config)
    misalignment = _restore_misalignment(model, run_config, prepared.num_nodes,
                                         perturb_config["runtime"]["seed"])
    recorded = notes["recorded"]
    differs = sorted(key for key, value in overrides.items()
                     if key in recorded
                     and _normalise_override(recorded[key]) != _normalise_override(value))

    x = torch.as_tensor(prepared.X, dtype=torch.float32, device=torch.device(device))
    encode_edges = {channel: torch.as_tensor(prepared.channel(channel).encode_edges,
                                             dtype=torch.long, device=x.device)
                    for channel in model.channels}
    encode_weights = {channel: torch.as_tensor(prepared.channel(channel).encode_weights,
                                               dtype=torch.float32, device=x.device)
                      for channel in model.channels}
    adjacencies = build_adjacencies(encode_edges, encode_weights, prepared.num_nodes)
    if getattr(model, "uses_feedback", False):
        model.set_encoding_graphs(encode_edges, encode_weights, prepared.num_nodes)
    return {
        "checkpoint": None if isinstance(source, dict) else str(source),
        "model": model,
        "implementation": getattr(model, "implementation", "legacy"),
        "run_config": run_config,
        "dataset": prepared,
        "x": x,
        "encode_edges": encode_edges,
        "encode_weights": encode_weights,
        "adjacencies": adjacencies,
        "perturbation": perturbation,
        "protocol": perturbation["visibility_protocol"],
        "edge_removal_mode": perturbation["edge_removal_mode"],
        "edge_drop_fraction": perturbation["edge_drop_fraction"],
        "drop_channels": perturbation["drop_channels"],
        "changed": perturbation["changed"],
        "overrides": overrides,
        "differs_from_checkpoint": differs,
        "reproduces_checkpoint": not differs,
        "checkpoint_config": notes,
        "misalign_cross_view": misalignment,
    }


def evaluate_checkpoint(dataset: CoFiDataset, checkpoint_path: str | Path,
                        config: dict | None = None, split: str = "test",
                        device: str = "cpu", protocol: str | None = None,
                        edge_removal_mode: str | None = None,
                        edge_drop_fraction: float | None = None,
                        drop_channels=None) -> dict:
    """Score one frozen checkpoint under the protocol it was trained with.

    ``config`` defaults to the config stored inside the checkpoint; the data
    protocol is restored from that config and each explicitly passed argument is
    applied on top (the output's ``overrides`` names them).
    """
    prepared = prepare_checkpoint_inputs(
        dataset, checkpoint_path, device=device, protocol=protocol,
        edge_removal_mode=edge_removal_mode, edge_drop_fraction=edge_drop_fraction,
        drop_channels=drop_channels, config=config)
    metrics = score_split(prepared["model"], prepared["x"], prepared["adjacencies"],
                          prepared["dataset"], split)
    return {
        "checkpoint": str(checkpoint_path),
        "model": prepared["model"].name,
        "implementation": prepared["implementation"],
        "split": split,
        "protocol": prepared["protocol"],
        "edge_removal_mode": prepared["edge_removal_mode"],
        "edge_drop_fraction": prepared["edge_drop_fraction"],
        "drop_channels": prepared["drop_channels"],
        "changed": prepared["changed"],
        "perturbation": prepared["perturbation"],
        "visibility": prepared["perturbation"]["visibility"],
        # What was restored from the checkpoint and what was asked for explicitly.
        "overrides": prepared["overrides"],
        "differs_from_checkpoint": prepared["differs_from_checkpoint"],
        "reproduces_checkpoint": prepared["reproduces_checkpoint"],
        "checkpoint_config": prepared["checkpoint_config"],
        "misalign_cross_view": prepared["misalign_cross_view"],
        "identity": dataset_identity(prepared["dataset"]),
        "metrics": metrics,
    }

