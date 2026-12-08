"""C (2026-12-08): neighbour prior as an input of the frequency residual head.

The midterm results had two separate positives -- ``prior + residual MLP`` (``+0.0067``
test per-target AP) and the retrieval-augmented prior (``+0.0324`` on validation) --
that were never combined. ``--residual-features neighbor`` makes the retrieval signal a
*column* of the residual instead of a separate scorer.

What these tests protect:

* ``design_matrix`` keeps its historical width when ``extra_features`` is ``None``;
* every training row is scored by a bank that excludes its own target;
* ``train_mlp``/``score_rows`` widen the input consistently, so training and scoring
  cannot silently disagree about the feature width.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cofi_gene.downstream import (NEIGHBOR_FEATURE_COLUMNS, DownstreamRows,  # noqa: E402
                                  neighbor_prior_features, score_rows, train_mlp)

REPO = Path(__file__).resolve().parents[1]
CONTEXTS = ("K562", "RPE1")


def _rows(n_targets: int = 6, n_genes: int = 8, per_target: int = 6) -> DownstreamRows:
    rng = np.random.default_rng(0)
    target_index, response_index, context_index = [], [], []
    ref_mean, label = [], []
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
    """Targets 0-3 train, 4 val, 5 test (disjoint groups, as the dataset records)."""
    target = rows.target_index
    return {"train": target < 4, "val": target == 4, "test": target == 5,
            "unassigned": np.zeros(len(rows), dtype=bool)}


def _features(n_genes: int = 8, width: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_genes, width)).astype(np.float32)


# ------------------------------------------------------------- design matrix
def test_design_matrix_keeps_its_historical_width_without_extra_features():
    rows = _rows()
    target = _features(seed=1)
    response = _features(seed=2)
    canonical = rows.design_matrix(target, response)
    assert canonical.shape == (len(rows), 2 * target.shape[1] + 1 + len(CONTEXTS))
    # Passing an explicit None must be identical to omitting the argument.
    assert np.array_equal(canonical,
                          rows.design_matrix(target, response, extra_features=None))


def test_extra_features_are_appended_after_the_canonical_columns():
    rows = _rows()
    target = _features(seed=1)
    response = _features(seed=2)
    extra = np.arange(len(rows) * 2, dtype=np.float32).reshape(len(rows), 2)
    canonical = rows.design_matrix(target, response)
    widened = rows.design_matrix(target, response, extra_features=extra)
    assert widened.shape == (len(rows), canonical.shape[1] + 2)
    assert np.array_equal(widened[:, :canonical.shape[1]], canonical)
    assert np.array_equal(widened[:, canonical.shape[1]:], extra)
    # The chunked path must agree with the single-shot path.
    chunked = rows.design_matrix(target, response, chunk_size=5, extra_features=extra)
    assert np.array_equal(chunked, widened)


def test_extra_features_must_be_finite_and_row_aligned():
    rows = _rows()
    target = _features(seed=1)
    response = _features(seed=2)
    with pytest.raises(ValueError):
        rows.design_matrix(target, response,
                           extra_features=np.zeros((len(rows) - 1, 3)))
    bad = np.zeros((len(rows), 2), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        rows.design_matrix(target, response, extra_features=bad)


# ------------------------------------------------------- neighbour features
def test_neighbor_prior_features_are_complete_and_finite():
    rows = _rows()
    masks = _masks(rows)
    result = neighbor_prior_features(rows, masks, _features(), k=2, tau=4.0, n_folds=2)
    block = result["features"]
    assert block.shape == (len(rows), len(NEIGHBOR_FEATURE_COLUMNS))
    assert np.all(np.isfinite(block)), "a missing neighbour is a 0 column, never NaN"
    assert result["columns"] == list(NEIGHBOR_FEATURE_COLUMNS)
    assert 0.0 <= result["fraction_supported"] <= 1.0
    # n - p is an exact column, and an unsupported row keeps n == p.
    assert np.allclose(block[:, 2], block[:, 1] - block[:, 0])
    unsupported = block[:, 3] == 0
    assert np.allclose(block[unsupported, 1], block[unsupported, 0])
    # One entry per fold, and the folds partition the training rows.
    assert len(result["folds"]) == 2
    assert sum(entry["rows"] for entry in result["folds"]) == int(masks["train"].sum())


def test_neighbor_prior_features_are_forced_out_of_fold():
    """A single fold would retrieve from the query target itself, so it is refused."""
    rows = _rows()
    with pytest.raises(ValueError):
        neighbor_prior_features(rows, _masks(rows), _features(), n_folds=1)
    with pytest.raises(ValueError):
        neighbor_prior_features(rows, _masks(rows), _features(), tau=0.0)


def test_neighbor_prior_features_are_deterministic():
    rows = _rows()
    masks = _masks(rows)
    first = neighbor_prior_features(rows, masks, _features(), k=3, n_folds=2)
    second = neighbor_prior_features(rows, masks, _features(), k=3, n_folds=2)
    assert np.array_equal(first["features"], second["features"])


# --------------------------------------------------------- residual MLP plumbing
def test_train_mlp_and_score_rows_widen_the_input_consistently():
    rows = _rows()
    masks = _masks(rows)
    target = _features(seed=1)
    response = _features(seed=2)
    neighbour = neighbor_prior_features(rows, masks, _features(), k=2, n_folds=2)
    prior = np.zeros(len(rows), dtype=np.float32)      # a flat prior keeps this cheap
    trained = train_mlp(rows, masks, target, response, epochs=1, patience=1,
                        batch_size=16, seed=3, downstream_mode="frequency_residual",
                        prior_logit=prior, extra_features=neighbour["features"])
    canonical = 2 * target.shape[1] + 1 + len(CONTEXTS)
    assert trained["feature_width"] == canonical + len(NEIGHBOR_FEATURE_COLUMNS)
    assert trained["extra_feature_width"] == len(NEIGHBOR_FEATURE_COLUMNS)
    scores = score_rows(trained["model"], rows, masks["val"], target, response,
                        prior_logit=prior, extra_features=neighbour["features"])
    assert scores.shape == (int(masks["val"].sum()),)
    assert np.all(np.isfinite(scores))


# ------------------------------------------------------------------------ CLI
def _run_cli(arguments):
    import subprocess
    import sys

    return subprocess.run([sys.executable, "scripts/run_downstream_de.py", *arguments],
                          capture_output=True, text=True, cwd=REPO, timeout=300)


def _dry_run(processed_dir, mode: str, features: str):
    return _run_cli(["--dataset", str(processed_dir),
                     "--de", f"K562={processed_dir / 'missing.parquet'}",
                     "--target-source", "b0", "--dry-run",
                     "--downstream-mode", mode,
                     "--residual-features", features])


def test_cli_dry_run_plans_the_neighbour_columns(processed_dir):
    import json

    completed = _dry_run(processed_dir, "frequency_residual", "neighbor")
    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["residual_features"]["kind"] == "neighbor_prior"
    assert plan["residual_features"]["columns"] == list(NEIGHBOR_FEATURE_COLUMNS)


def test_cli_refuses_neighbour_columns_without_the_residual_mode(processed_dir):
    completed = _dry_run(processed_dir, "plain_mlp", "neighbor")
    assert completed.returncode == 2
    assert "residual-features" in completed.stderr


