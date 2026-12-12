#!/usr/bin/env python3
"""M6 downstream: frozen gene embeddings -> unseen-perturbation DE prediction.

    # one assignment (embedding on the target end, raw features on the response end)
    python scripts/run_downstream_de.py --dataset data/processed/real_v1_1 \\
        --de K562=data/raw/pie/de/K562.parquet --de RPE1=... --de HepG2=... \\
        --de Jurkat=... \\
        --checkpoint runs/m5_1/stage1/s1_b6_xfer_drop00_adj_seed42/model.pt \\
        --target-source checkpoint --response-source b0 \\
        --out-dir runs/m6/role/b6_target_b0_response --seed 42

    # the controls the reports needed, same rows / same MLP budget
    python scripts/run_downstream_de.py ... --target-source zero      # 置零对照
    python scripts/run_downstream_de.py ... --controls permuted-target

    # optional "frequency prior + neural residual" mode (default is plain_mlp)
    python scripts/run_downstream_de.py ... --downstream-mode frequency_residual

Every run reports the **frequency baseline** (training-fold DE frequency by cell
line x response gene) next to the MLP, plus the target-permutation control, because
in the M6 reports that baseline beat every frozen embedding. The primary metric is
the macro average precision over unseen perturbation targets
(``cofi_gene.downstream.per_target_ap``); target x cell-line AP and the pooled AP
are reported with it and never substituted for it.

``--downstream-mode frequency_residual`` scores each row as
``prior_logit + residual_mlp(features)``: the prior is an out-of-fold estimate on
the training targets (fixed folds, shared by every model and MLP seed) and the
full-training fit on validation/test, and the residual's last layer starts at zero
so epoch 0 reproduces the baseline. ``plain_mlp`` (the default) is unchanged.

``--downstream-mode neighbor_frequency`` is a **validation-only** diagnostic with no
trained parameters: it corrects the frequency baseline with the response spectra of
the nearest training targets (cosine over ``dataset.X``) and prints P / N / S, where
``S`` repeats N with the validation targets' query vectors deranged. It needs no
checkpoint, never touches ``resolve_end_pair``/``train_mlp``/the matrix runner and
never scores the test split; only train and val rows have to exist. Test-target rows
are dropped while streaming the parquet, and ``--max-rows`` is refused because it
reads a single (target-ordered) row group.

Leakage guards that run before anything is trained:

* rows are grouped by perturbation target and the three groups must be disjoint
  (``assert_target_groups_disjoint``);
* only the processed dataset's recorded split is used -- this script never re-splits;
* upstream weights are frozen and the test split is scored once, after the epoch
  was chosen on the validation split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(ROOT / "src"))

from cofi_gene.downstream import (DEFAULT_FOLDS, DEFAULT_FOLD_SEED,  # noqa: E402
                                  DEFAULT_MLP, DEFAULT_NEIGHBORS, DEFAULT_NEIGHBOR_SEED,
                                  DEFAULT_TAU, DOWNSTREAM_MODES, DOWNSTREAM_RUN_MODES,
                                  NEIGHBOR_FEATURE_COLUMNS, NEIGHBOR_MODE,
                                  PRIOR_PROBABILITY_CLIP,
                                  FrequencyBaseline, assert_target_groups_disjoint,
                                  build_neighbor_reference, build_rows, compare_scores,
                                  evaluate_scores, load_de_rows, load_de_rows_restricted,
                                  neighbor_prior_features,
                                  out_of_fold_logit_prior, per_target_ap,
                                  permute_target_assignment, score_neighbor_rows,
                                  score_rows, split_masks, train_mlp)
from cofi_gene.manifest import (git_commit, sha256_file,  # noqa: E402
                                utc_timestamp, write_json_atomic)

SOURCES = ("checkpoint", "b0", "zero")

#: Short suffix per downstream mode, used in run names when the mode is not default.
_MODE_ABBR = {"plain_mlp": "plain", "frequency_residual": "freqres"}

#: Content digests, computed at most once per process: a matrix re-uses the same
#: checkpoint files for every MLP seed, and hashing a multi-hundred-MB file per cell
#: would dominate the run.
_CHECKPOINT_DIGESTS: dict[str, str | None] = {}
_DATASET_DIGESTS: dict[str, str | None] = {}


def _checkpoint_digest(path) -> str | None:
    """sha256 of a checkpoint file (cached per path); ``None`` when it is missing."""
    if path is None:
        return None
    key = str(Path(path))
    if key not in _CHECKPOINT_DIGESTS:
        target = Path(key)
        _CHECKPOINT_DIGESTS[key] = sha256_file(target) if target.exists() else None
    return _CHECKPOINT_DIGESTS[key]


def _dataset_digest(directory) -> str | None:
    """sha256 of ``dataset.npz`` (cached per directory)."""
    if directory is None:
        return None
    key = str(Path(str(directory)))
    if key not in _DATASET_DIGESTS:
        npz = Path(key) / "dataset.npz"
        _DATASET_DIGESTS[key] = sha256_file(npz) if npz.exists() else None
    return _DATASET_DIGESTS[key]


def _mode_suffix(args) -> str:
    """Run-name suffix so a residual run never looks like a plain-MLP run.

    The neighbour columns are part of the cell's identity (they change the input
    width and the information available), and the shuffled-query control must never
    share a directory with the real feature block, so both appear in the name.
    """
    mode = args.downstream_mode
    suffix = "" if mode == "plain_mlp" else f"_{_MODE_ABBR[mode]}"
    if getattr(args, "residual_features", "none") != "none":
        suffix += "_nbr"
        if getattr(args, "residual_neighbor_swap", False):
            suffix += "swap"
    return suffix


def _parse_de(items) -> dict[str, str]:
    tables: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"--de expects CONTEXT=PATH, got {item!r}")
        context, _, path = item.partition("=")
        context = context.strip()
        if not context or not path.strip():
            raise ValueError(f"--de expects CONTEXT=PATH, got {item!r}")
        tables[context] = path.strip()
    return tables


def _de_from_config(path) -> dict[str, str]:
    import yaml

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    tables = payload.get("de_tables") or {}
    if not tables:
        raise ValueError(f"{path} has no de_tables block")
    return {str(name): str(value) for name, value in tables.items()}


def _labels_from_config(path) -> dict:
    if not path:
        return {}
    import yaml

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {"p_adj_threshold": payload.get("p_adj_threshold"),
            "min_abs_log2fc": payload.get("min_abs_log2fc")}


def encode_embeddings(dataset, checkpoint, source: str, device: str,
                      reference_width: int | None = None) -> tuple:
    """Frozen ``[N, D]`` matrix for one end of the pair, plus a provenance block.

    ``checkpoint`` re-encodes the graph with the trained B0-B7 weights
    (``model.encode``), ``b0`` uses the dataset's raw feature matrix (the literal
    feature baseline: on real data that is already the 128-d B0 input), and ``zero``
    replaces the block by zeros -- the control that shows how much of the score comes
    from the target identity alone.
    """
    import numpy as np

    if source == "zero":
        if reference_width is None:
            raise ValueError("a zero block needs the other end to fix the width")
        return np.zeros((dataset.num_nodes, int(reference_width)), dtype=np.float32), {
            "source": "zero", "dim": int(reference_width)}
    if source == "b0":
        matrix = np.asarray(dataset.X, dtype=np.float32)
        return matrix, {"source": "b0", "dim": int(matrix.shape[1]),
                        "note": "dataset feature matrix (raw gene priors)"}
    if source != "checkpoint":
        raise ValueError(f"unknown embedding source {source!r}; choose from {SOURCES}")
    if checkpoint is None:
        raise ValueError("an embedding source of 'checkpoint' needs --checkpoint")
    import torch

    from cofi_gene.evaluate import prepare_checkpoint_inputs

    # Restore the *checkpoint's own* protocol before encoding (strict masking,
    # edge-removal mode/fraction, damaged channels, and the Week 5 gene shuffle that
    # is a non-persistent buffer). This is the same preparation Stage 3 uses; calling
    # `evaluate_checkpoint` here instead would also compute test metrics nobody asked
    # for, and rebuilding the graph by hand would silently drop the protocol.
    prepared = prepare_checkpoint_inputs(dataset, checkpoint, device=device)
    model = prepared["model"]
    with torch.no_grad():
        matrix = model.encode(prepared["x"],
                              prepared["adjacencies"]).cpu().numpy().astype(np.float32)
    return matrix, {
        "source": "checkpoint", "path": str(checkpoint), "model": model.name,
        "dim": int(matrix.shape[1]),
        "implementation": prepared["implementation"],
        "checkpoint_sha256": _checkpoint_digest(checkpoint),
        "trained_config": (prepared["run_config"] or {}).get("model"),
        "protocol": {
            "visibility_protocol": prepared["protocol"],
            "edge_removal_mode": prepared["edge_removal_mode"],
            "edge_drop_fraction": prepared["edge_drop_fraction"],
            "drop_channels": prepared["drop_channels"],
            "overrides": prepared["overrides"],
            "reproduces_checkpoint": prepared["reproduces_checkpoint"],
            "misalign_cross_view": prepared["misalign_cross_view"],
        },
    }


def resolve_end_pair(dataset, args, checkpoint=None, response_checkpoint=None) -> tuple:
    """Both ends of the design matrix, with a clear error when widths clash.

    ``AGENTS.md`` §4.4 fixes one shared input width, so the two blocks must agree.
    On real data ``dataset.X`` already has ``n_components = 128`` and a B0 checkpoint
    is the identity, so ``b0`` and ``checkpoint`` agree; on a synthetic dataset with
    16 features they do not, and silently padding one side would change the model.

    The non-zero end is resolved first: a zero block simply inherits its width.
    """
    checkpoint = Path(checkpoint) if checkpoint else None
    response_checkpoint = (Path(response_checkpoint) if response_checkpoint
                           else checkpoint)

    if args.target_source == "zero":
        response_matrix, response_block = encode_embeddings(
            dataset, response_checkpoint, args.response_source, args.device)
        target_matrix, target_block = encode_embeddings(
            dataset, None, "zero", args.device,
            reference_width=response_matrix.shape[1])
    else:
        target_matrix, target_block = encode_embeddings(
            dataset, checkpoint if args.target_source == "checkpoint" else None,
            args.target_source, args.device)
        response_matrix, response_block = encode_embeddings(
            dataset, response_checkpoint, args.response_source, args.device,
            reference_width=target_matrix.shape[1])
    if target_matrix.shape[1] != response_matrix.shape[1]:
        raise ValueError(
            f"target block is {target_matrix.shape[1]}-wide but the response block is "
            f"{response_matrix.shape[1]}-wide; use the same source on both ends or a "
            "B0 checkpoint (128-d) for the response end")
    return target_matrix, response_matrix, {"target": target_block,
                                            "response": response_block}


def _ablate_targets(rows, mask, target_matrix, response_matrix, model, args,
                    prior_logit=None, extra_features=None) -> dict:
    """Diagnostic: the same trained MLP with the target block zeroed at scoring time.

    Only the *target representation* changes. In ``frequency_residual`` mode the
    per-row prior is kept exactly as it is, because it is a function of the real
    (cell line, response gene) pair, not of the target embedding. The neighbour-prior
    columns (``extra_features``) are per row for the same reason.
    """
    import numpy as np

    scores = score_rows(model, rows, mask, np.zeros_like(target_matrix), response_matrix,
                        batch_size=args.batch_size, device=args.device,
                        prior_logit=prior_logit, extra_features=extra_features)
    return {"kind": "zero-target (scoring only)",
            **evaluate_scores(rows.subset(mask), scores, include_per_target=False)}


def _permuted_control(rows, mask, target_matrix, response_matrix, model, args,
                      prior_logit=None, extra_features=None) -> dict:
    """Diagnostic: score with the *wrong* target embedding (fixed-point-free, k seeds)."""
    import numpy as np

    subset = rows.subset(mask)
    everything = np.ones(len(subset), dtype=bool)
    # The priors are per original row and depend on (cell line, response gene) only,
    # so the permuted target never gets someone else's frequency. The neighbour
    # columns are sliced the same way for the same reason.
    subset_prior = None if prior_logit is None else np.asarray(prior_logit)[mask]
    subset_extra = (None if extra_features is None
                    else np.asarray(extra_features)[mask])
    per_permutation = []
    for offset in range(max(1, int(args.permutations))):
        permuted = permute_target_assignment(subset, everything,
                                             seed=int(args.seed) + offset)
        swapped = type(subset)(target_index=permuted,
                               response_index=subset.response_index,
                               context_index=subset.context_index,
                               ref_mean=subset.ref_mean, label=subset.label,
                               contexts=subset.contexts, gene_ids=subset.gene_ids,
                               stats=subset.stats)
        scores = score_rows(model, swapped, everything, target_matrix, response_matrix,
                            batch_size=args.batch_size, device=args.device,
                            prior_logit=subset_prior, extra_features=subset_extra)
        per_permutation.append(
            evaluate_scores(swapped, scores, include_per_target=False)["macro_target_ap"])
    return {"kind": "permuted-target",
            "n_permutations": len(per_permutation),
            "macro_target_ap_per_permutation": per_permutation,
            "macro_target_ap": float(np.mean(per_permutation)) if per_permutation else None}


def _prepare(plan: dict, args, de_tables: dict, p_adj_threshold: float,
             min_abs_log2fc) -> dict:
    """Load the dataset, the DE rows **and** the prior once, for a whole matrix.

    On real data the DE tables are 24M+ rows: reloading them for every model would be
    the dominant cost of an 8-model × 3-seed matrix. The target split is checked once
    here, before anything is trained.

    The out-of-fold frequency prior of ``frequency_residual`` is built **once per
    (data, folds, label rule)**, never per model or per MLP seed: the folds are keyed
    on a fixed seed, so every cell of a matrix must share them anyway.
    """
    import numpy as np

    from cofi_gene.dataset import CoFiDataset

    dataset = CoFiDataset.load(plan["dataset"])
    dataset.validate()
    flat = load_de_rows(de_tables, max_rows=args.max_rows,
                        p_adj_threshold=p_adj_threshold, min_abs_log2fc=min_abs_log2fc)
    rows = build_rows(flat, dataset.gene_ids, dataset.target_splits)
    if len(rows) == 0:
        raise ValueError("no DE row survives the graph-coverage filter; check the gene "
                         "order before training anything")
    masks = split_masks(rows, dataset.target_splits)
    assert_target_groups_disjoint(rows, masks)
    if masks["train"].sum() == 0 or masks["test"].sum() == 0:
        raise ValueError("the recorded target split leaves the train or test group empty")
    prior = None
    if args.downstream_mode == "frequency_residual":
        prior = out_of_fold_logit_prior(rows, masks, n_folds=int(args.prior_folds),
                                        seed=int(args.prior_fold_seed),
                                        smoothing=float(args.prior_smoothing))
        if args.verbose:
            print(f"[downstream] frequency prior: folds={prior['n_folds']} "
                  f"train=out-of-fold (" + ", ".join(
                      f"f{fold}:{size}" for fold, size in prior["fold_sizes"].items())
                  + ") val/test=all training targets", flush=True)
    if args.verbose:
        print(f"[downstream] rows={len(rows)} train={int(masks['train'].sum())} "
              f"val={int(masks['val'].sum())} test={int(masks['test'].sum())} "
              f"targets={np.unique(rows.target_index).size}", flush=True)
    residual_features = None
    if getattr(args, "residual_features", "none") == "neighbor":
        # Retrieval signal as an input column of the residual head: every row is
        # scored by a bank that excludes its own target (out-of-fold on train). With
        # --residual-neighbor-swap the *query* target is deranged instead (S control):
        # same rows, labels and banks, only the retrieved target is wrong.
        query = None
        if getattr(args, "residual_neighbor_swap", False):
            query = permute_target_assignment(rows, np.ones(len(rows), dtype=bool),
                                              int(args.neighbor_swap_seed))
        residual_features = neighbor_prior_features(
            rows, masks, dataset.X, k=int(args.neighbors), tau=float(args.neighbor_tau),
            smoothing=float(args.prior_smoothing), n_folds=int(args.prior_folds),
            fold_seed=int(args.prior_fold_seed),
            batch_size=int(args.neighbor_batch_size), query_target_index=query)
        residual_features["swap_seed"] = (int(args.neighbor_swap_seed)
                                          if query is not None else None)
        if args.verbose:
            print(f"[downstream] neighbour features: query={residual_features['query']} "
                  f"columns={residual_features['columns']} k={residual_features['k']} "
                  f"tau={residual_features['tau']} "
                  f"supported={residual_features['fraction_supported']:.3f}", flush=True)
    return {"dataset": dataset, "flat": flat, "rows": rows, "masks": masks,
            "prior": prior, "residual_features": residual_features}


def _prepare_neighbor_rows(plan: dict, args, de_tables: dict, p_adj_threshold: float,
                           min_abs_log2fc) -> dict:
    """Dataset plus the train/val rows of a validation-only neighbour run.

    Test-target rows are dropped **while streaming** the parquet
    (:func:`cofi_gene.downstream.load_de_rows_restricted`), so the reference table,
    the frequency, the neighbour arrays and the metric arrays never see one. Only
    ``train`` and ``val`` must be non-empty; a file without a single test row is
    perfectly valid here, which is why this mode cannot reuse ``_prepare`` (that one
    requires a non-empty test group because ``_run_one`` scores it).

    ``--max-rows`` is refused for this mode: it reads one row group, and a
    target-ordered PIE file would leave a biased handful of targets.
    """
    import numpy as np

    from cofi_gene.dataset import CoFiDataset

    dataset = CoFiDataset.load(plan["dataset"])
    dataset.validate()
    splits = dataset.target_splits
    allowed = list(splits.get("train", ())) + list(splits.get("val", ()))
    flat = load_de_rows_restricted(
        de_tables, allowed, p_adj_threshold=p_adj_threshold,
        min_abs_log2fc=min_abs_log2fc,
        batch_size=int(args.neighbor_stream_batch))
    rows = build_rows(flat, dataset.gene_ids, splits)
    if len(rows) == 0:
        raise ValueError("no DE row survives the graph-coverage filter; check the gene "
                         "order before scoring anything")
    masks = split_masks(rows, splits)
    assert_target_groups_disjoint(rows, masks)
    if masks["test"].any():                     # pragma: no cover - defensive
        raise RuntimeError("a test-target row survived the streaming filter")
    if not masks["train"].any() or not masks["val"].any():
        raise ValueError("neighbor_frequency needs at least one train and one val row "
                         "(a test split is not required)")
    return {"dataset": dataset, "rows": rows, "masks": masks, "flat": flat,
            "train_rows": rows.subset(masks["train"]),
            "val_rows": rows.subset(masks["val"])}


def _write_neighbor_run(payload: dict, out_dir: Path, run_name: str, plan: dict) -> int:
    """Persist one validation-only neighbour run and print its three columns."""
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    payload["run_dir"] = str(run_dir)
    write_json_atomic(run_dir / "metrics.json", payload)
    write_json_atomic(run_dir / "config.json", {"cli": plan})

    def macro(name):
        block = payload["val"].get(name)
        value = None if not block else block.get("macro_target_ap")
        return "n/a" if value is None else f"{value:.4f}"

    print(f"[downstream] {run_name}: P={macro('P')} N={macro('N')} S={macro('S')} "
          f"(val rows {payload['val']['P']['n_rows']}, "
          f"targets {payload['val']['P']['n_targets_scored']}, "
          f"support0 {payload['support']['fraction_zero']:.3f})", flush=True)
    for key in ("N_minus_P", "N_minus_S"):
        entry = payload["comparisons"].get(key)
        if entry and entry.get("macro_ap_delta") is not None:
            print(f"[downstream]   {key}: macro Δ={entry['macro_ap_delta']:+.4f} "
                  f"median Δ={entry['median_delta']:+.4f} "
                  f"up={entry['n_up']}/{entry['n_targets']}", flush=True)
    print(f"[downstream] wrote {run_dir / 'metrics.json'}", flush=True)
    return 0


def run_neighbor_validation(plan: dict, args, de_tables: dict, p_adj_threshold: float,
                            min_abs_log2fc, out_dir: Path, run_name: str) -> int:
    """Validation-only P / N / S comparison of the neighbour-corrected frequency.

    ``P`` is ``FrequencyBaseline`` fitted on the training rows, ``N`` corrects that
    same prior with the nearest **training** targets' measured responses, and ``S``
    repeats ``N`` with the validation targets' query vectors deranged among
    themselves. Nothing is trained, no checkpoint is read and the test split is never
    scored.
    """
    import numpy as np

    prepared = _prepare_neighbor_rows(plan, args, de_tables, p_adj_threshold,
                                      min_abs_log2fc)
    dataset = prepared["dataset"]
    rows, masks = prepared["rows"], prepared["masks"]
    train_rows, val_rows = prepared["train_rows"], prepared["val_rows"]
    reference = build_neighbor_reference(train_rows,
                                         np.asarray(dataset.X, dtype=np.float32),
                                         smoothing=2.0)
    k, tau = int(args.neighbors), float(args.neighbor_tau)
    batch = int(args.neighbor_batch_size)
    p, n, support = score_neighbor_rows(reference, val_rows, k=k, tau=tau,
                                        batch_size=batch)

    swapped = None
    swap_block = {"seed": int(args.neighbor_swap_seed), "status": "not computed"}
    if np.unique(val_rows.target_index).size >= 2:
        permuted = permute_target_assignment(val_rows,
                                             np.ones(len(val_rows), dtype=bool),
                                             seed=int(args.neighbor_swap_seed))
        _, swapped, _ = score_neighbor_rows(reference, val_rows,
                                            query_target_index=permuted, k=k, tau=tau,
                                            batch_size=batch)
        swap_block = {"seed": int(args.neighbor_swap_seed), "status": "applied",
                      "kind": "permute_target_assignment over validation targets"}
    else:
        swap_block["reason"] = "fewer than two validation targets"

    def comparison(candidate, baseline_scores) -> dict:
        block = compare_scores(val_rows, candidate, baseline_scores)
        candidate_macro = block.get("macro_ap_candidate")
        baseline_macro = block.get("macro_ap_baseline")
        block["macro_ap_delta"] = (None if candidate_macro is None or baseline_macro is None
                                   else float(candidate_macro - baseline_macro))
        return block

    payload: dict = {
        "run_name": run_name,
        "model": NEIGHBOR_MODE,
        "downstream_mode": NEIGHBOR_MODE,
        "embedding_source": "b0",
        "evaluation_split": "val",
        "metric": "macro_target_ap_val",      # deliberately not the test metric
        "test": None,                          # this mode never scores the test split
        "seed": int(args.neighbor_swap_seed),
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "config": {
            "retrieval": "cosine over dataset.X (L2-normalised rows, zero rows stay zero)",
            "k": k, "tau": tau, "row_batch_size": batch,
            "prior": "FrequencyBaseline.fit(train rows, smoothing=2.0)",
            "reference_bank": "training targets with >= 1 observation in that cell line",
            "missing_observations": "nan -> abstain (never counted as a negative vote)",
            "swap_seed": int(args.neighbor_swap_seed),
        },
        "dataset": {"processed_dir": plan["dataset"],
                    "dataset_sha256": _dataset_digest(plan["dataset"]),
                    "num_nodes": dataset.num_nodes,
                    "num_features": dataset.num_features},
        "label_rule": plan["label_rule"],
        "filter": prepared["flat"].get("filter"),
        "per_context_rows": prepared["flat"].get("per_context"),
        "coverage": {**rows.stats},
    }
    payload["val"] = {
        "P": evaluate_scores(val_rows, p),
        "N": evaluate_scores(val_rows, n),
        "S": None if swapped is None else evaluate_scores(val_rows, swapped),
    }
    payload["support"] = {
        "k": k,
        "n_rows": int(support.size),
        "fraction_zero": float((support == 0).mean()) if support.size else None,
        "fraction_equal_prior": float((n == p).mean()) if support.size else None,
        "median": float(np.median(support)) if support.size else None,
        "p90": float(np.quantile(support, 0.9)) if support.size else None,
        "max": float(support.max()) if support.size else None,
    }
    payload["comparisons"] = {"N_minus_P": comparison(n, p)}
    if swapped is not None:
        payload["comparisons"]["N_minus_S"] = comparison(n, swapped)
    payload["reference"] = reference.stats
    payload["swap"] = swap_block
    payload["target_split"] = {
        "n_train_targets": int(np.unique(train_rows.target_index).size),
        "n_val_targets": int(np.unique(val_rows.target_index).size),
        "n_val_rows": int(len(val_rows)),
        "scored_targets": int(payload["val"]["P"]["n_targets_scored"]),
        "n_genes": int(len(rows.gene_ids)),
        "n_contexts": len(rows.contexts),
        "test_rows_used": 0,
    }
    payload["notes"] = [
        "validation-only: no MLP is trained, no checkpoint is read and the test split "
        "is never scored",
        "P is FrequencyBaseline on training rows only; N adds the neighbours' measured "
        "responses on top of the same P (support 0 returns P exactly)",
        "S repeats N with the validation targets' query vectors deranged: same rows, "
        "same bank, same frequency and same metric groups",
        "unmeasured (target, response) cells are NaN and abstain; they are never "
        "counted as negatives",
        "retrieval uses dataset.X (B0); --controls and --target-source/--response-source "
        "do not apply to this mode",
        "this record is validation-only and cannot be reused by a test-split --resume",
    ]
    return _write_neighbor_run(payload, out_dir, run_name, plan)

def _run_one(prepared, plan: dict, args, out_dir: Path, run_name: str, checkpoint=None,
             response_checkpoint=None) -> dict:
    """Encode both ends, train the MLP, evaluate and return the record (no writing)."""
    import numpy as np

    dataset, rows, masks = prepared["dataset"], prepared["rows"], prepared["masks"]
    prior = prepared["prior"]
    prior_logit = None if prior is None else prior["logit"]
    target_matrix, response_matrix, blocks = resolve_end_pair(
        dataset, args, checkpoint=checkpoint, response_checkpoint=response_checkpoint)
    if args.verbose:
        print(f"[downstream] {run_name}: target={blocks['target']['source']} "
              f"response={blocks['response']['source']} width={target_matrix.shape[1]} "
              f"mode={args.downstream_mode}", flush=True)

    neighbour = prepared.get("residual_features")
    extra_features = None if neighbour is None else neighbour["features"]
    if args.residual_features != "none" and args.downstream_mode != "frequency_residual":
        raise ValueError("--residual-features is an input of the residual head; it "
                         "needs --downstream-mode frequency_residual")

    trained = train_mlp(rows, masks, target_matrix, response_matrix,
                        hidden=tuple(args.hidden), lr=args.lr, epochs=args.epochs,
                        patience=args.patience, batch_size=args.batch_size,
                        dropout=args.dropout, seed=args.seed, device=args.device,
                        verbose=args.verbose, downstream_mode=args.downstream_mode,
                        prior_logit=prior_logit, extra_features=extra_features)
    model = trained["model"]

    def mlp_block(mask) -> tuple:
        scores = score_rows(model, rows, mask, target_matrix, response_matrix,
                            batch_size=args.batch_size, device=args.device,
                            prior_logit=prior_logit, extra_features=extra_features)
        return rows.subset(mask), scores

    val_rows, val_scores = mlp_block(masks["val"])
    test_rows, test_scores = mlp_block(masks["test"])
    expectation = _expectation(plan, args, checkpoint, response_checkpoint)
    payload: dict = {
        "run_name": run_name,
        "model": (blocks["target"].get("model") or args.target_source),
        "seed": int(args.seed),
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "metric": "macro_target_ap",     # the primary metric, named explicitly
        # Which composition rule produced the logits (plain MLP vs. frequency prior +
        # residual) and which model revision supplied the target embedding.
        "downstream_mode": trained["downstream_mode"],
        "target_implementation": blocks["target"].get("implementation"),
        "dataset": {
            "processed_dir": plan["dataset"],
            "dataset_sha256": _dataset_digest(plan["dataset"]),
            "num_nodes": dataset.num_nodes,
            "num_features": dataset.num_features,
        },
        "embeddings": blocks,
        "label_rule": plan["label_rule"],
        "coverage": {**rows.stats},
        "target_split": {
            "n_train_targets": int(np.unique(rows.target_index[masks["train"]]).size),
            "n_val_targets": int(np.unique(rows.target_index[masks["val"]]).size),
            "n_test_targets": int(np.unique(rows.target_index[masks["test"]]).size),
            "unassigned_rows": int(masks["unassigned"].sum()),
        },
        "mlp": {**trained["budget"], "best_epoch": trained["best_epoch"],
                "params": trained["params"], "feature_width": trained["feature_width"],
                "epoch0_val_macro_ap": trained["epoch0_val_macro_ap"],
                "history": trained["history"]},
        # Recorded so ``--resume`` never reuses a cell produced by other semantics,
        # data, checkpoint content, sources, label rule or budget.
        "resume_identity": expectation,
        "val": evaluate_scores(val_rows, val_scores),
        "test": evaluate_scores(test_rows, test_scores),
        "baselines": {},
        "comparisons": {},
        "notes": [
            "primary metric = macro average precision over unseen perturbation targets",
            "the test split is scored once, after the best epoch was chosen on validation",
            "upstream embeddings are frozen; only the MLP is trained",
            "target groups are disjoint across train/val/test (asserted before training)",
        ],
    }
    if prior is not None:
        payload["prior"] = {
            "kind": "frequency_logit",
            "train_source": prior["train_source"],
            "val_source": prior["val_source"],
            "test_source": prior["test_source"],
            "smoothing": prior["smoothing"],
            "n_folds": prior["n_folds"],
            "fold_seed": prior["fold_seed"],
            "fold_sizes": prior["fold_sizes"],
            "probability_clip": prior["probability_clip"],
            "empty_context_fallback": prior["empty_context_fallback"],
            "n_train_targets": prior["n_train_targets"],
            "full_training_baseline": prior["full_training_baseline"],
        }
        payload["notes"].append(
            "final_logit = out-of-fold frequency prior + residual MLP; the prior is a "
            "fixed offset (no gradient) and epoch 0 reproduces the frequency ordering")
    else:
        payload["notes"].append(
            "downstream_mode=plain_mlp: no frequency prior is added to the logits")
    if neighbour is not None:
        payload["residual_features"] = {
            "kind": ("neighbor_prior_swapped" if neighbour.get("query") == "swapped"
                     else "neighbor_prior"),
            "query": neighbour.get("query"),
            "swap_seed": neighbour.get("swap_seed"),
            "columns": neighbour["columns"],
            "k": neighbour["k"],
            "tau": neighbour["tau"],
            "smoothing": neighbour["smoothing"],
            "n_folds": neighbour["n_folds"],
            "fold_seed": neighbour["fold_seed"],
            "folds": neighbour["folds"],
            "fraction_supported": neighbour["fraction_supported"],
            "mean_n_minus_p": neighbour["mean_n_minus_p"],
            "leakage": "train rows are scored out-of-fold; val/test rows use the full "
                       "training bank, which their target groups are disjoint from",
        }
        payload["notes"].append(
            "residual_features=neighbor: [p, n, n-p, supported] are appended to the MLP "
            "input, so the retrieval signal enters the residual rather than replacing "
            "the prior")

    if not args.no_frequency_baseline:
        baseline = FrequencyBaseline.fit(rows, masks["train"])
        payload["baselines"]["frequency"] = {
            "config": baseline.as_dict(),
            "val": evaluate_scores(val_rows, baseline.score(val_rows),
                                   include_per_target=False),
            "test": evaluate_scores(test_rows, baseline.score(test_rows),
                                    include_per_target=False),
        }
        comparison = compare_scores(test_rows, test_scores, baseline.score(test_rows))
        # Same rows, same targets and the same macro denominator on both sides, so the
        # difference answers "how much does this run add over the frequency prior?".
        candidate = comparison["macro_ap_candidate"]
        reference = comparison["macro_ap_baseline"]
        comparison["macro_ap_delta"] = (None if candidate is None or reference is None
                                        else float(candidate - reference))
        payload["comparisons"]["test_vs_frequency"] = comparison
        payload["notes"].append(
            "the frequency baseline is fitted on TRAINING targets only "
            "(cell line x response gene, two pseudo-counts of shrinkage)")
        payload["notes"].append(
            "test_vs_frequency.macro_ap_delta is the gain over the frequency prior; a "
            "gain over an independently trained zero-target run is a *different* "
            "number and must be read from --target-source zero")
    if "zero-target" in args.controls:
        payload["baselines"]["zero_target_scoring"] = {
            "test": _ablate_targets(rows, masks["test"], target_matrix, response_matrix,
                                    model, args, prior_logit=prior_logit,
                                    extra_features=extra_features)}
    if "permuted-target" in args.controls:
        control = _permuted_control(rows, masks["test"], target_matrix, response_matrix,
                                    model, args, prior_logit=prior_logit,
                                    extra_features=extra_features)
        payload["baselines"]["permuted_target"] = {"test": control}
        payload["comparisons"]["test_vs_permuted_target"] = {
            "n_targets": payload["test"]["n_targets_scored"],
            "macro_ap_candidate": payload["test"]["macro_target_ap"],
            "macro_ap_baseline": control["macro_target_ap"],
            "mean_delta": (None if control["macro_target_ap"] is None else
                           payload["test"]["macro_target_ap"]
                           - control["macro_target_ap"]),
            "note": "gap between the correct target embedding and a permuted one",
        }

    run_dir = out_dir / run_name
    payload["run_dir"] = str(run_dir)
    return payload


def _write_run(payload: dict, out_dir: Path, run_name: str, plan: dict) -> Path:
    """Persist one run and print its headline numbers (baseline included)."""
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / "metrics.json", payload)
    write_json_atomic(run_dir / "config.json", {"cli": plan})
    test_block = payload["test"]
    print(f"[downstream] {run_name}: "
          f"macro_target_ap={test_block['macro_target_ap']:.4f} "
          f"(val {payload['val']['macro_target_ap']:.4f}, "
          f"targets {test_block['n_targets_scored']}/{test_block['n_targets']}, "
          f"positive_rate {test_block['positive_rate']:.4f})", flush=True)
    for name, block in payload["baselines"].items():
        value = block.get("test", block).get("macro_target_ap")
        if value is not None:
            print(f"[downstream]   {name}: macro_target_ap={value:.4f}", flush=True)
    return run_dir / "metrics.json"


def _checkpoint_for_model(model: str, frozen_from: str | None,
                          template: str) -> Path:
    """Stage-1 checkpoint of one model, using the run-name convention of the matrix."""
    if not frozen_from:
        raise ValueError("--models needs --frozen-from (the stage-1 output directory)")
    return Path(frozen_from) / template.format(model=model) / "model.pt"


def _matrix_summary(runs: list[dict], plan: dict) -> dict:
    """Per-model mean ± sample std over seeds, plus the model-independent controls."""
    import numpy as np

    per_model: dict = {}
    for entry in runs:
        per_model.setdefault(entry["model"], []).append(entry)
    models_block: dict = {}
    for model in sorted(per_model):
        values = [entry["test"]["macro_target_ap"] for entry in per_model[model]
                  if entry["test"]["macro_target_ap"] is not None]
        if not values:
            continue
        models_block[model] = {
            "n": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "per_seed": {str(entry["seed"]): entry["test"]["macro_target_ap"]
                         for entry in per_model[model]},
        }
    frequency = None
    for entry in runs:
        block = (entry.get("baselines") or {}).get("frequency")
        if block:
            frequency = block.get("test")
            break
    permuted = None
    for entry in runs:
        block = (entry.get("baselines") or {}).get("permuted_target")
        if block:
            permuted = block.get("test")
            break
    prior = None
    for entry in runs:
        block = entry.get("prior")
        if block:
            prior = {key: block.get(key) for key in
                     ("kind", "train_source", "val_source", "test_source",
                      "smoothing", "n_folds", "fold_seed", "probability_clip",
                      "empty_context_fallback", "n_train_targets")}
            break
    return {
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "metric": "macro_target_ap",
        "downstream_mode": plan.get("downstream_mode", "plain_mlp"),
        "prior": prior,
        "dataset": runs[0]["dataset"] if runs else None,
        "plan": {key: plan.get(key) for key in
                 ("dataset", "target_source", "response_source", "checkpoint",
                  "response_checkpoint", "controls", "label_rule", "budget",
                  "downstream_mode", "prior")},
        "models": models_block,
        "baselines": {"frequency": frequency, "permuted_target": permuted},
        "runs": [{"run_name": entry["run_name"], "model": entry["model"],
                  "seed": entry["seed"], "run_dir": entry["run_dir"]} for entry in runs],
    }


def render_matrix_markdown(summary: dict) -> str:
    """Human-readable matrix table: the Week-6 deliverable in one place."""
    lines = ["# M6 downstream matrix (macro per-target AP)", "",
             f"- created_at: {summary['created_at']}",
             f"- git_commit: {summary['git_commit']}",
             f"- dataset: {(summary.get('dataset') or {}).get('processed_dir')}",
             f"- downstream mode: {summary.get('downstream_mode', 'plain_mlp')}",
             f"- target end: {summary['plan']['target_source']} | "
             f"response end: {summary['plan']['response_source']}",
             "", "Means are over MLP seeds; `±` is the sample standard deviation.", "",
             "| model | n | macro target AP (mean ± std) | per seed |",
             "| --- | --- | --- | --- |"]
    for model in sorted(summary["models"]):
        entry = summary["models"][model]
        per_seed = ", ".join(f"{seed}:{value:.4f}"
                             for seed, value in sorted(entry["per_seed"].items()))
        lines.append(f"| {model} | {entry['n']} | "
                     f"{entry['mean']:.4f} ± {entry['std']:.4f} | {per_seed} |")
    frequency = (summary["baselines"] or {}).get("frequency")
    if frequency:
        lines.append(f"| frequency baseline | — | "
                     f"{frequency['macro_target_ap']:.4f} | — |")
    permuted = (summary["baselines"] or {}).get("permuted_target")
    if permuted:
        lines.append(f"| permuted target | — | "
                     f"{permuted['macro_target_ap']:.4f} | — |")
    lines += ["", "The frequency baseline uses training targets only; the permuted row "
                  "scores the trained MLP with the wrong target embedding."]
    if summary.get("downstream_mode") == "frequency_residual":
        prior = summary.get("prior") or {}
        lines.append(
            f"`frequency_residual`: rows are scored as prior_logit + residual MLP "
            f"(train prior = out-of-fold over {prior.get('n_folds')} folds, seed "
            f"{prior.get('fold_seed')}, smoothing {prior.get('smoothing')}; "
            f"val/test prior = all training targets). A gain over the frequency "
            f"baseline and a gain over an independently trained zero-target run are "
            f"different numbers.")
    return "\n".join(lines) + "\n"


def _with_seed(args, seed: int):
    import copy

    clone = copy.copy(args)
    clone.seed = int(seed)
    return clone


def _expectation(plan: dict, args, checkpoint, response_checkpoint) -> dict:
    """Everything a finished cell must match to be reusable by ``--resume``.

    A ``metrics.json`` that merely exists is not evidence: the number it contains was
    produced by one specific model revision, checkpoint *content*, target/response
    source, downstream mode, data build, label rule and MLP budget. Any difference
    makes it a different cell. Checkpoint identity is the file's sha256 (cached per
    path), not its location, so copying or re-training a checkpoint is detected.
    """
    prior = None
    if args.downstream_mode == "frequency_residual":
        prior = {"n_folds": int(args.prior_folds),
                 "fold_seed": int(args.prior_fold_seed),
                 "smoothing": float(args.prior_smoothing)}
    residual_features = None
    if getattr(args, "residual_features", "none") == "neighbor":
        # The neighbour columns are inputs of the residual, so they belong to the
        # cell's identity: a cell trained with a different k/tau/fold split -- or with
        # the shuffled query of the S control -- is a different cell.
        swapped = bool(getattr(args, "residual_neighbor_swap", False))
        residual_features = {"kind": ("neighbor_prior_swapped" if swapped
                                      else "neighbor_prior"),
                             "query": ("swapped" if swapped else "target"),
                             "swap_seed": int(args.neighbor_swap_seed) if swapped else None,
                             "k": int(args.neighbors),
                             "tau": float(args.neighbor_tau),
                             "smoothing": float(args.prior_smoothing),
                             "n_folds": int(args.prior_folds),
                             "fold_seed": int(args.prior_fold_seed)}
    return {
        "dataset": str(plan["dataset"]),
        "dataset_sha256": _dataset_digest(plan["dataset"]),
        "label_rule": plan["label_rule"],
        "target_source": args.target_source,
        "response_source": args.response_source,
        "downstream_mode": args.downstream_mode,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "checkpoint_sha256": _checkpoint_digest(checkpoint),
        "response_checkpoint": (None if response_checkpoint is None
                                else str(response_checkpoint)),
        "response_checkpoint_sha256": _checkpoint_digest(response_checkpoint),
        "seed": int(args.seed),
        "budget": {"epochs": int(args.epochs), "batch_size": int(args.batch_size),
                   "hidden": [int(size) for size in args.hidden], "lr": float(args.lr),
                   "patience": int(args.patience), "dropout": float(args.dropout)},
        "prior": prior,
        # Row filtering and the diagnostics belong to the record too: reusing a cell
        # while these differ would carry another cell's controls into the summary.
        "max_rows": None if args.max_rows is None else int(args.max_rows),
        "controls": sorted(args.controls),
        "permutations": int(args.permutations),
        "frequency_baseline": not args.no_frequency_baseline,
        "residual_features": residual_features,
    }


def _reusable(run_dir: Path, expectation: dict) -> dict | None:
    """A finished downstream run that matches *this* cell, or ``None``.

    Records without ``resume_identity`` predate this contract and cannot prove which
    semantics/data/checkpoint produced them, so they are **not** reused (they are
    kept on disk, never deleted).
    """
    path = Path(run_dir) / "metrics.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "test" not in payload:
        return None
    if payload.get("metric") != "macro_target_ap":
        return None
    recorded = payload.get("resume_identity")
    if not isinstance(recorded, dict):
        return None
    for key, expected in expectation.items():
        if recorded.get(key) != expected:
            return None
    return payload


def run_single(plan: dict, args, de_tables: dict, p_adj_threshold: float,
               min_abs_log2fc, out_dir: Path, run_name: str) -> int:
    prepared = _prepare(plan, args, de_tables, p_adj_threshold, min_abs_log2fc)
    payload = _run_one(prepared, plan, args, out_dir, run_name,
                       checkpoint=plan.get("checkpoint"),
                       response_checkpoint=plan.get("response_checkpoint"))
    path = _write_run(payload, out_dir, run_name, plan)
    print(f"[downstream] wrote {path}")
    return 0


def run_matrix(plan: dict, args, de_tables: dict, p_adj_threshold: float,
               min_abs_log2fc, out_dir: Path) -> int:
    """Run one assignment for every ``--models`` × ``--seeds`` cell and summarise.

    This is the Week-6 deliverable ("B0–B7 首轮 DE AUPRC"): the DE tables and the
    target split are loaded **once**, and each cell only encodes its own frozen
    embedding and trains the shared MLP. A failing cell does not abort the matrix.
    """
    prepared = _prepare(plan, args, de_tables, p_adj_threshold, min_abs_log2fc)
    runs: list[dict] = []
    failures: list[dict] = []
    for model in args.models:
        checkpoint = _checkpoint_for_model(model, args.frozen_from,
                                          args.frozen_run_template)
        response_checkpoint = (checkpoint if args.response_source == "checkpoint"
                               else None)
        for seed in args.seeds:
            run_name = (f"m6_{model}_{args.target_source}_target_"
                        f"{args.response_source}_response_seed{seed}"
                        f"{_mode_suffix(args)}")
            run_dir = out_dir / run_name
            seed_args = _with_seed(args, seed)
            if args.resume:
                existing = _reusable(run_dir, _expectation(plan, seed_args, checkpoint,
                                                           response_checkpoint))
                if existing is not None:
                    print(f"[downstream] skip complete: {run_name}", flush=True)
                    runs.append(existing)
                    continue
                if (run_dir / "metrics.json").exists():
                    print(f"[downstream] not reused (identity differs or legacy "
                          f"record): {run_name}", flush=True)
            print(f"[downstream] {model} seed {seed}", flush=True)
            try:
                payload = _run_one(prepared, plan, seed_args, out_dir,
                                   run_name, checkpoint=checkpoint,
                                   response_checkpoint=response_checkpoint)
            except Exception as exc:   # one bad cell must not lose the matrix
                failures.append({"run_name": run_name, "model": model, "seed": seed,
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"[downstream] FAILED {run_name}: {exc}", flush=True)
                continue
            _write_run(payload, out_dir, run_name, plan)
            runs.append(payload)
    summary = _matrix_summary(runs, plan)
    summary["failures"] = failures
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_dir / "downstream_summary.json", summary)
    (out_dir / "downstream_summary.md").write_text(render_matrix_markdown(summary),
                                                   encoding="utf-8")
    print(f"[downstream] {len(runs)}/{len(runs) + len(failures)} cells done; "
          f"summary -> {out_dir / 'downstream_summary.json'}", flush=True)
    if failures:
        print(f"[downstream] failures: {json.dumps(failures)}", flush=True)
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                        help="processed dataset directory (gene order + target split)")
    parser.add_argument("--de", nargs="+", default=None, metavar="CONTEXT=PATH",
                        help="PIE DE parquet per cell line (or use --config)")
    parser.add_argument("--config", default=None,
                        help="YAML with de_tables (and optional label rule), e.g. "
                             "configs/data.yaml")
    parser.add_argument("--checkpoint", default=None, help="frozen upstream model.pt")
    parser.add_argument("--response-checkpoint", default=None,
                        help="separate checkpoint for the response end "
                             "(default: --checkpoint)")
    parser.add_argument("--target-source", choices=SOURCES, default="checkpoint")
    parser.add_argument("--response-source", choices=SOURCES, default="b0")
    parser.add_argument("--controls", nargs="*", default=["permuted-target"],
                        choices=("zero-target", "permuted-target"),
                        help="diagnostics scored with the trained MLP")
    parser.add_argument("--permutations", type=int, default=3,
                        help="target permutations averaged by the permutation control")
    parser.add_argument("--no-frequency-baseline", action="store_true",
                        help="skip the training-fold DE frequency baseline")
    parser.add_argument("--downstream-mode", choices=DOWNSTREAM_RUN_MODES,
                        default="plain_mlp",
                        help="plain_mlp (default, the historical MLP), "
                             "frequency_residual (fixed prior + residual MLP) or "
                             "neighbor_frequency (validation-only: frequency prior "
                             "corrected by the responses of similar training targets)")
    parser.add_argument("--prior-folds", type=int, default=DEFAULT_FOLDS,
                        help="frequency_residual: folds for the out-of-fold training "
                             "prior (capped at the number of training targets)")
    parser.add_argument("--prior-fold-seed", type=int, default=DEFAULT_FOLD_SEED,
                        help="frequency_residual: fixed fold seed, shared by every "
                             "model and every MLP seed")
    parser.add_argument("--prior-smoothing", type=float, default=2.0,
                        help="frequency_residual: pseudo-counts of the shrinkage "
                             "(same formula as the reported frequency baseline)")
    parser.add_argument("--residual-features", choices=("none", "neighbor"),
                        default="none",
                        help="frequency_residual: 'neighbor' appends the per-row "
                             "neighbour prior [p, n, n-p, supported] to the residual "
                             "MLP input (out-of-fold on training targets; reuses "
                             "--neighbors/--neighbor-tau/--prior-folds)")
    parser.add_argument("--residual-neighbor-swap", action="store_true",
                        help="frequency_residual + --residual-features neighbor: build "
                             "the columns from a fixed-point-free permutation of the "
                             "query targets (the S control: same rows, labels, banks; "
                             "only the retrieved target is wrong)")
    parser.add_argument("--neighbors", type=int, default=DEFAULT_NEIGHBORS,
                        help="neighbor_frequency: K nearest training targets "
                             f"(default {DEFAULT_NEIGHBORS}, fixed for this round)")
    parser.add_argument("--neighbor-tau", type=float, default=DEFAULT_TAU,
                        help="neighbor_frequency: prior weight tau "
                             f"(default {DEFAULT_TAU}, fixed for this round)")
    parser.add_argument("--neighbor-swap-seed", type=int, default=DEFAULT_NEIGHBOR_SEED,
                        help="neighbor_frequency: seed of the derangement that builds "
                             f"the shuffled-target control S (default {DEFAULT_NEIGHBOR_SEED})")
    parser.add_argument("--neighbor-batch-size", type=int, default=8192,
                        help="neighbor_frequency: evaluation rows scored per batch "
                             "(the temporary neighbour array is [batch, k])")
    parser.add_argument("--neighbor-stream-batch", type=int, default=1_000_000,
                        help="neighbor_frequency: parquet rows read per pyarrow batch " 
                             "while dropping non-train/val targets")
    parser.add_argument("--epochs", type=int, default=DEFAULT_MLP["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_MLP["batch_size"])
    parser.add_argument("--hidden", nargs="+", type=int,
                        default=list(DEFAULT_MLP["hidden"]))
    parser.add_argument("--lr", type=float, default=DEFAULT_MLP["lr"])
    parser.add_argument("--patience", type=int, default=DEFAULT_MLP["patience"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_MLP["dropout"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=None,
                        help="matrix mode: run these frozen models (needs --frozen-from)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="matrix mode: MLP seeds (default: --seed alone)")
    parser.add_argument("--frozen-from", default=None,
                        help="matrix mode: stage-1 output directory holding the checkpoints")
    parser.add_argument("--frozen-run-template", default="s1_{model}_xfer_drop00_adj_seed42",
                        help="run-name pattern of the stage-1 cell inside --frozen-from")
    parser.add_argument("--resume", action="store_true",
                        help="matrix mode: skip cells whose metrics.json verifies")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="cap rows per DE table (smoke runs only)")
    parser.add_argument("--out-dir", default="runs/m6_downstream")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and exit (no dataset load, no torch)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    de_tables = _parse_de(args.de) or (_de_from_config(args.config) if args.config else {})
    label_rule = _labels_from_config(args.config)
    p_adj_threshold = (label_rule.get("p_adj_threshold")
                       if label_rule.get("p_adj_threshold") is not None else 0.05)
    min_abs_log2fc = label_rule.get("min_abs_log2fc")
    out_dir = Path(args.out_dir)
    if args.downstream_mode == NEIGHBOR_MODE:
        run_name = args.run_name or (
            f"m6n_neighbor_val_k{int(args.neighbors)}_seed{int(args.neighbor_swap_seed)}")
    else:
        run_name = args.run_name or (
            f"m6_{args.target_source}_target_{args.response_source}_response_seed{args.seed}"
            f"{_mode_suffix(args)}")
    prior_plan = None
    if args.downstream_mode == "frequency_residual":
        prior_plan = {"n_folds": int(args.prior_folds),
                      "fold_seed": int(args.prior_fold_seed),
                      "smoothing": float(args.prior_smoothing),
                      "probability_clip": [float(value)
                                           for value in PRIOR_PROBABILITY_CLIP],
                      "train_source": "out_of_fold",
                      "val_source": "all_training_targets",
                      "test_source": "all_training_targets"}
    plan = {"dataset": str(args.dataset), "de_tables": de_tables,
            "target_source": args.target_source,
            "response_source": args.response_source,
            "checkpoint": args.checkpoint,
            "response_checkpoint": args.response_checkpoint,
            "controls": list(args.controls),
            "frequency_baseline": not args.no_frequency_baseline,
            "downstream_mode": args.downstream_mode,
            "prior": prior_plan,
            "residual_features": (None if args.residual_features == "none" else
                                  {"kind": ("neighbor_prior_swapped"
                                            if args.residual_neighbor_swap
                                            else "neighbor_prior"),
                                   "query": ("swapped" if args.residual_neighbor_swap
                                             else "target"),
                                   "swap_seed": (int(args.neighbor_swap_seed)
                                                 if args.residual_neighbor_swap else None),
                                   "columns": list(NEIGHBOR_FEATURE_COLUMNS),
                                   "k": int(args.neighbors),
                                   "tau": float(args.neighbor_tau),
                                   "n_folds": int(args.prior_folds),
                                   "fold_seed": int(args.prior_fold_seed)}),
            "label_rule": {"p_adj_threshold": p_adj_threshold,
                           "min_abs_log2fc": min_abs_log2fc},
            "budget": {"epochs": args.epochs, "batch_size": args.batch_size,
                       "hidden": args.hidden, "lr": args.lr, "patience": args.patience,
                       "dropout": args.dropout, "seed": args.seed},
            "device": args.device, "max_rows": args.max_rows,
            "out_dir": str(out_dir / run_name)}
    if args.downstream_mode == "frequency_residual" and args.no_frequency_baseline:
        parser.error("--no-frequency-baseline conflicts with "
                     "--downstream-mode frequency_residual: the prior is the baseline")
    if args.downstream_mode == NEIGHBOR_MODE:
        if args.checkpoint or args.response_checkpoint:
            parser.error("neighbor_frequency reads no checkpoint: retrieval uses "
                         "dataset.X (B0). Drop --checkpoint/--response-checkpoint")
        if args.target_source != "b0":
            parser.error("neighbor_frequency retrieves with dataset.X; pass "
                         "--target-source b0")
        if args.models or args.frozen_from:
            parser.error("neighbor_frequency is validation-only; drop "
                         "--models/--frozen-from")
        if args.no_frequency_baseline:
            parser.error("neighbor_frequency corrects the frequency baseline, so "
                         "--no-frequency-baseline cannot apply")
        if int(args.neighbors) < 1:
            parser.error("--neighbors must be >= 1")
        if float(args.neighbor_tau) <= 0.0:
            parser.error("--neighbor-tau must be > 0 (support 0 must return the prior)")
        if int(args.neighbor_batch_size) < 1:
            parser.error("--neighbor-batch-size must be >= 1")
        if int(args.neighbor_stream_batch) < 1:
            parser.error("--neighbor-stream-batch must be >= 1")
        if args.max_rows is not None:
            parser.error("--max-rows reads a single parquet row group, and PIE tables "
                         "are ordered by target: it is not a representative sample. "
                         "neighbor_frequency streams the tables and drops the "
                         "non-train/val targets instead")
        plan["neighbor"] = {
            "k": int(args.neighbors), "tau": float(args.neighbor_tau),
            "swap_seed": int(args.neighbor_swap_seed),
            "embedding_source": "b0",
            "retrieval": "cosine over dataset.X (B0 features)",
            "batch_size": int(args.neighbor_batch_size),
            "stream_batch": int(args.neighbor_stream_batch),
            "split": "val", "scores_test": False}
        plan["out_dir"] = str(out_dir / run_name)
    if args.prior_folds < 2:
        parser.error("--prior-folds must be >= 2")
    if args.prior_smoothing <= 0:
        parser.error("--prior-smoothing must be > 0")
    if args.residual_features != "none":
        if args.downstream_mode != "frequency_residual":
            parser.error("--residual-features is an input column of the residual head; "
                         "it needs --downstream-mode frequency_residual")
        if args.downstream_mode == NEIGHBOR_MODE:
            parser.error("neighbor_frequency already scores the neighbour prior "
                         "directly; --residual-features applies to frequency_residual")
        if int(args.neighbors) < 1:
            parser.error("--neighbors must be >= 1")
        if float(args.neighbor_tau) <= 0.0:
            parser.error("--neighbor-tau must be > 0 (support 0 must return the prior)")
    elif getattr(args, "residual_neighbor_swap", False):
        parser.error("--residual-neighbor-swap deranges the retrieval query of the "
                     "neighbour columns; it needs --residual-features neighbor")
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        return 0
    if not de_tables:
        parser.error("no DE tables: pass --de CONTEXT=PATH or --config configs/data.yaml")
    if args.downstream_mode == NEIGHBOR_MODE:
        return run_neighbor_validation(plan, args, de_tables, p_adj_threshold,
                                       min_abs_log2fc, out_dir, run_name)
    if args.models:
        if not args.frozen_from:
            parser.error("--models needs --frozen-from (the stage-1 output directory)")
        if args.target_source != "checkpoint":
            parser.error("matrix mode compares frozen checkpoints; use "
                         "--target-source checkpoint (or drop --models)")
        plan["models"] = list(args.models)
        plan["seeds"] = [int(seed) for seed in (args.seeds or [args.seed])]
        plan["frozen_from"] = args.frozen_from
        return run_matrix(plan, args, de_tables, p_adj_threshold, min_abs_log2fc, out_dir)
    return run_single(plan, args, de_tables, p_adj_threshold, min_abs_log2fc, out_dir,
                      run_name)


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
