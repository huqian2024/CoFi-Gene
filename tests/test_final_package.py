"""End-of-term package (2026-12-12): the S control and the robustness entry point.

Two gaps had to be closed before the final GPU package could be handed over:

* the neighbour columns are built from the **true** target's features, so the existing
  target-permutation control cannot isolate the representation. ``--residual-neighbor-swap``
  deranges only the *retrieval query* (same rows, labels and banks), which is the S
  control that ``neighbor_frequency`` already had;
* ``run_robustness.py`` could not run a non-legacy revision, so a single-version
  robustness curve for B4-B7 was impossible.

These tests pin both, and pin that the historical behaviour is unchanged.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cofi_gene.downstream import (DownstreamRows, build_neighbor_reference,  # noqa: E402
                                  neighbor_prior_features, permute_target_assignment,
                                  score_neighbor_rows)

REPO = Path(__file__).resolve().parents[1]
CONTEXTS = ("K562", "RPE1")


def _rows(n_targets: int = 6, n_genes: int = 8, per_target: int = 6) -> DownstreamRows:
    rng = np.random.default_rng(0)
    target_index, response_index, context_index, ref_mean, label = [], [], [], [], []
    for target in range(n_targets):
        for _ in range(per_target):
            target_index.append(target)
            response_index.append(int(rng.integers(0, n_genes)))
            context_index.append(int(rng.integers(0, len(CONTEXTS))))
            ref_mean.append(float(rng.normal()))
            label.append(1.0 if rng.random() < 0.4 else 0.0)
    return DownstreamRows(
        target_index=np.array(target_index),
        response_index=np.array(response_index),
        context_index=np.array(context_index),
        ref_mean=np.array(ref_mean, dtype=np.float32),
        label=np.array(label, dtype=np.float32),
        contexts=CONTEXTS,
        gene_ids=tuple(f"G{index}" for index in range(n_genes)))


def _masks(rows: DownstreamRows) -> dict:
    target = rows.target_index
    return {"train": target < 4, "val": target == 4, "test": target == 5,
            "unassigned": np.zeros(len(rows), dtype=bool)}


def _features(n_genes: int = 8, width: int = 4, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n_genes, width)).astype(np.float32)


# --------------------------------------------------------------- S control
def test_score_neighbor_rows_still_refuses_a_self_retrieving_target():
    """The default guard must stay on: it is what makes the real run trustworthy."""
    rows = _rows()
    masks = _masks(rows)
    reference = build_neighbor_reference(rows.subset(masks["train"]), _features())
    # Scoring the *training* rows against their own bank is self-retrieval.
    with pytest.raises(ValueError, match="overlap"):
        score_neighbor_rows(reference, rows.subset(masks["train"]), k=2)
    # The S control passes allow_overlap=True on purpose; a fixed-point-free
    # permutation cannot put a row's own target back.
    query = permute_target_assignment(rows.subset(masks["train"]),
                                      np.ones(int(masks["train"].sum()), dtype=bool),
                                      seed=7)
    p, n, support = score_neighbor_rows(reference, rows.subset(masks["train"]),
                                        k=2, query_target_index=query,
                                        allow_overlap=True)
    assert p.shape == n.shape == support.shape


def test_permute_target_assignment_has_no_fixed_point():
    rows = _rows()
    everything = np.ones(len(rows), dtype=bool)
    permuted = permute_target_assignment(rows, everything, seed=11)
    mapping = {int(a): int(b) for a, b in zip(rows.target_index, permuted)}
    assert all(original != replacement for original, replacement in mapping.items())


def test_swapped_neighbor_features_differ_from_the_real_ones():
    rows = _rows()
    masks = _masks(rows)
    features = _features()
    real = neighbor_prior_features(rows, masks, features, k=2, n_folds=2)
    query = permute_target_assignment(rows, np.ones(len(rows), dtype=bool), seed=11)
    swapped = neighbor_prior_features(rows, masks, features, k=2, n_folds=2,
                                     query_target_index=query)
    assert real["query"] == "target" and swapped["query"] == "swapped"
    assert np.all(np.isfinite(swapped["features"]))
    assert swapped["features"].shape == real["features"].shape
    # Same labels and banks, different retrieval -> the columns must move.
    assert not np.array_equal(real["features"], swapped["features"])
    # Deterministic under the same seed.
    again = neighbor_prior_features(rows, masks, features, k=2, n_folds=2,
                                    query_target_index=query)
    assert np.array_equal(swapped["features"], again["features"])


def test_query_target_index_is_validated():
    rows = _rows()
    masks = _masks(rows)
    with pytest.raises(ValueError):
        neighbor_prior_features(rows, masks, _features(),
                                query_target_index=np.zeros(len(rows) - 1, dtype=int))
    with pytest.raises(ValueError):
        neighbor_prior_features(rows, masks, _features(),
                                query_target_index=np.full(len(rows),
                                                           len(rows.gene_ids) + 5))


# ------------------------------------------------------------ downstream CLI
def _run(args, script: str):
    return subprocess.run([sys.executable, script, *args], capture_output=True,
                          text=True, cwd=REPO, timeout=300)


def _residual_dry_run(processed_dir, extra):
    return _run(["--dataset", str(processed_dir),
                 "--de", f"K562={processed_dir / 'missing.parquet'}",
                 "--target-source", "b0", "--dry-run",
                 "--downstream-mode", "frequency_residual",
                 "--residual-features", "neighbor", *extra],
                "scripts/run_downstream_de.py")


def test_cli_plans_the_shuffled_neighbour_control(processed_dir):
    completed = _residual_dry_run(processed_dir, ["--residual-neighbor-swap"])
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["residual_features"]["kind"] == "neighbor_prior_swapped"
    assert plan["residual_features"]["query"] == "swapped"
    assert plan["residual_features"]["swap_seed"] is not None
    # The control must never share a directory with the real feature block.
    assert "_nbrswap" in completed.stdout


def test_cli_names_the_plain_neighbour_run_without_the_swap_suffix(processed_dir):
    completed = _residual_dry_run(processed_dir, [])
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["residual_features"]["kind"] == "neighbor_prior"
    assert "_nbrswap" not in completed.stdout
    assert "_nbr" in completed.stdout


def test_cli_refuses_the_swap_without_neighbour_features(processed_dir):
    completed = _run(["--dataset", str(processed_dir),
                      "--de", f"K562={processed_dir / 'missing.parquet'}",
                      "--target-source", "b0", "--dry-run",
                      "--downstream-mode", "frequency_residual",
                      "--residual-neighbor-swap"],
                     "scripts/run_downstream_de.py")
    assert completed.returncode == 2
    assert "residual-neighbor-swap" in completed.stderr


# ------------------------------------------------------------ robustness CLI
def test_robustness_run_names_are_unchanged_by_default():
    """Regression: the historical naming (and therefore every recorded sweep)."""
    completed = _run(["--dataset", "whatever", "--models", "b4", "b5",
                      "--ratios", "0", "0.3", "--dry-run"],
                     "scripts/run_robustness.py")
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    names = [cell["run_name"] for cell in plan["plan"]]
    assert names == ["b4_drop00_seed42", "b4_drop30_seed42",
                     "b5_drop00_seed42", "b5_drop30_seed42"]
    assert all(cell["implementation"] == "legacy" for cell in plan["plan"])


def test_robustness_accepts_a_revision_and_tags_the_run_names():
    completed = _run(["--dataset", "whatever", "--models", "b4", "b7",
                      "--ratios", "0.3", "--model-implementation",
                      "source_specific_v2", "--lr-schedule", "cosine",
                      "--record-budget", "--dry-run"],
                     "scripts/run_robustness.py")
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["model_implementation"] == "source_specific_v2"
    assert plan["lr_schedule"] == "cosine" and plan["record_budget"] is True
    assert [cell["run_name"] for cell in plan["plan"]] == [
        "b4_drop30_v2_seed42", "b7_drop30_v2_seed42"]


def test_robustness_refuses_a_revision_on_models_without_a_read_out():
    completed = _run(["--dataset", "whatever", "--models", "b0", "b4",
                      "--model-implementation", "source_specific_v2", "--dry-run"],
                     "scripts/run_robustness.py")
    assert completed.returncode != 0
    assert "source_specific_v2" in (completed.stderr + completed.stdout)


# ------------------------------------------------------- stage entry budget flags
def test_stage_entry_writes_the_budget_block_and_the_v2_suffix(processed_dir, tmp_path):
    """The final matrix must share one budget with the 12-09 trial (cosine)."""
    completed = _run(["--stage", "1", "--dataset", str(processed_dir),
                      "--only-models", "b4", "--only-seeds", "42",
                      "--model-implementation", "source_specific_v2",
                      "--lr-schedule", "cosine", "--record-budget",
                      "--epochs", "2", "--device", "cpu", "--audit", "warn",
                      "--out-dir", str(tmp_path)], "scripts/run_experiments.py")
    assert completed.returncode == 0, completed.stderr
    run_dir = tmp_path / "s1_b4_xfer_drop00_adj_seed42_v2"
    payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert payload["model"]["implementation"] == "source_specific_v2"
    assert payload["budget"]["lr_schedule"] == "cosine"
    assert payload["budget"]["epochs_used"] >= 1
    assert "saturated" in payload["budget"]


# --------------------------------------------------- merging per-seed summaries
def _summary(seed: int, values: dict, *, implementation: str = "source_specific_v2",
             sha: str = "abc") -> dict:
    return {"settings": {"seed": seed, "model_implementation": implementation,
                         "lr_schedule": "cosine", "record_budget": True,
                         "mask_other_view": False, "misalign_cross_view": False},
            "dataset": {"sha256": sha},
            "table": {"average_precision": {"A": {"b1": dict(values)}}}}


def _merge_module():
    import sys

    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import merge_robustness_summaries

    return merge_robustness_summaries


def test_merge_averages_seeds_and_reports_the_spread():
    import statistics

    merge_mod = _merge_module()
    merged = merge_mod.merge([_summary(42, {"0.00": 0.9, "0.50": 0.8}),
                              _summary(43, {"0.00": 0.8, "0.50": 0.7})])
    assert merged["seeds"] == [42, 43]
    cell = merged["table"]["average_precision"]["A"]["b1"]
    assert abs(cell["0.00"] - 0.85) < 1e-12
    assert abs(merged["std"]["average_precision"]["A"]["b1"]["0.00"]
               - statistics.stdev([0.9, 0.8])) < 1e-12
    assert merged["n"]["average_precision"]["A"]["b1"]["0.00"] == 2
    assert merged["missing"] == []


def test_merge_drops_a_combination_that_is_missing_in_one_seed():
    merge_mod = _merge_module()
    merged = merge_mod.merge([_summary(42, {"0.00": 0.9}),
                              _summary(43, {"0.00": 0.8, "0.30": 0.7})])
    cell = merged["table"]["average_precision"]["A"]["b1"]
    assert set(cell) == {"0.00"}          # 0.30 is not in every input
    assert any(item["ratio"] == "0.30" for item in merged["missing"])


def test_merge_refuses_to_average_different_experiments():
    merge_mod = _merge_module()
    with pytest.raises(ValueError):
        merge_mod.merge([_summary(42, {"0.00": 0.9}),
                         _summary(43, {"0.00": 0.9}, implementation="legacy")])
    with pytest.raises(ValueError):
        merge_mod.merge([_summary(42, {"0.00": 0.9}),
                         _summary(43, {"0.00": 0.9}, sha="other")])




