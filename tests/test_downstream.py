"""Downstream DE pipeline: row assembly, leakage guards, metrics, controls, CLI.

The reports' three open problems are each pinned by a test: the frequency baseline
(vs a neural score), the target-end/response-end role, and the "is it the target
embedding at all?" control.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cofi_gene.downstream import (DownstreamRows, FrequencyBaseline,
                                  assert_target_groups_disjoint, build_rows,
                                  compare_scores, evaluate_scores, load_de_rows,
                                  per_target_ap, permute_target_assignment, split_masks,
                                  target_context_ap)

REPO = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "run_downstream_de", REPO / "scripts" / "run_downstream_de.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_script()


def _rows(target_index, response_index, context_index, label, ref_mean=None,
          gene_ids=None, contexts=("K0", "K1")) -> DownstreamRows:
    size = len(label)
    return DownstreamRows(
        target_index=np.asarray(target_index, dtype=np.int32),
        response_index=np.asarray(response_index, dtype=np.int32),
        context_index=np.asarray(context_index, dtype=np.int8),
        ref_mean=np.zeros(size, dtype=np.float32) if ref_mean is None
        else np.asarray(ref_mean, dtype=np.float32),
        label=np.asarray(label, dtype=bool),
        contexts=tuple(contexts),
        gene_ids=tuple(gene_ids) if gene_ids else tuple(f"G{i}" for i in range(6)),
        stats={})


# ------------------------------------------------------------- row assembly
def test_load_de_rows_applies_the_single_label_rule_and_counts_per_context():
    def fake_loader(path, context=None):
        return {"target": np.array(["T1", "T1"], dtype=object),
                "feature": np.array(["R1", "R2"], dtype=object),
                "ref_mean": np.array([1.0, 2.0], dtype=np.float32),
                "log2_fold_change": np.array([1.0, 0.0], dtype=np.float32),
                "p_adj": np.array([0.01, 0.5], dtype=np.float32),
                "context": np.array([context, context], dtype=object)}

    flat = load_de_rows({"K562": "a.parquet", "RPE1": "b.parquet"}, loader=fake_loader)
    assert flat["contexts"] == ("K562", "RPE1")
    assert flat["label"].tolist() == [True, False, True, False]
    assert flat["per_context"]["K562"]["n_rows"] == 2
    assert flat["per_context"]["K562"]["n_positive"] == 1
    assert flat["per_context"]["K562"]["positive_rate"] == pytest.approx(0.5)
    assert flat["label_rule"]["p_adj_threshold"] == pytest.approx(0.05)


def test_build_rows_drops_out_of_graph_and_non_finite_rows_with_counts():
    flat = {
        "target": np.array(["G0", "G0", "GGONE", "G1"], dtype=object),
        "feature": np.array(["G1", "GONE", "G2", "G2"], dtype=object),
        "context": np.array(["K0"] * 4, dtype=object),
        "ref_mean": np.array([1.0, 2.0, 3.0, np.nan], dtype=np.float32),
        "p_adj": np.array([0.01, 0.2, 0.3, 0.4], dtype=np.float32),
        "label": np.array([True, False, False, True]),
        "contexts": ("K0",),
    }
    rows = build_rows(flat, [f"G{i}" for i in range(4)])
    assert len(rows) == 1                       # only the fully valid row survives
    assert rows.target_index.tolist() == [0] and rows.response_index.tolist() == [1]
    assert rows.stats["n_input_rows"] == 4
    assert rows.stats["dropped"]["target_outside_graph"] == 1
    assert rows.stats["dropped"]["response_outside_graph"] == 1
    assert rows.stats["dropped"]["non_finite"] == 1


def test_design_matrix_layout_is_target_then_response_then_context():
    rows = _rows([0, 1], [1, 2], [0, 1], [1, 0], gene_ids=("G0", "G1", "G2"))
    target = np.array([[1.0, 0.0], [0.0, 2.0], [9.0, 9.0]], dtype=np.float32)
    response = np.array([[5.0, 5.0], [3.0, 4.0], [7.0, 8.0]], dtype=np.float32)
    matrix = rows.design_matrix(target, response)
    assert matrix.shape == (2, 2 + 2 + 1 + 2)
    assert matrix[0, :2].tolist() == [1.0, 0.0]          # target embedding of row 0
    assert matrix[0, 2:4].tolist() == [3.0, 4.0]         # response embedding of G1
    assert matrix[0, 5:].tolist() == [1.0, 0.0]          # context one-hot, sorted order
    assert matrix[1, 5:].tolist() == [0.0, 1.0]
    same = rows.design_matrix(target, response, indices=[1, 0], chunk_size=1)
    assert np.allclose(same[0], matrix[1]) and np.allclose(same[1], matrix[0])


def test_split_masks_assign_whole_targets_and_report_unassigned_rows():
    rows = _rows([0, 0, 1, 2], [1, 2, 3, 4], [0, 1, 0, 1], [1, 0, 1, 0],
                 gene_ids=("G0", "G1", "G2", "G3", "G4", "G5"))
    masks = split_masks(rows, {"train": ("G0",), "val": ("G1",), "test": ()})
    assert masks["train"].tolist() == [True, True, False, False]
    assert masks["val"].tolist() == [False, False, True, False]
    assert masks["unassigned"].tolist() == [False, False, False, True]


def test_target_groups_must_be_disjoint():
    rows = _rows([0, 0, 1, 1], [1, 2, 3, 4], [0, 1, 0, 1], [1, 0, 1, 0])
    good = {"train": np.array([True, True, False, False]),
            "val": np.array([False, False, True, True]),
            "test": np.zeros(4, dtype=bool)}
    assert_target_groups_disjoint(rows, good)          # must not raise
    leaked = {"train": np.array([True, True, True, False]),
              "val": np.array([False, False, True, True]),
              "test": np.zeros(4, dtype=bool)}
    with pytest.raises(ValueError, match="ungrouped leakage"):
        assert_target_groups_disjoint(rows, leaked)


# ---------------------------------------------------------------- metrics
def _metric_rows() -> DownstreamRows:
    """Three targets: A perfect, B half, C has no positive at all."""
    return _rows(target_index=[0, 0, 1, 1, 2, 2],
                 response_index=[1, 2, 3, 4, 5, 5],
                 context_index=[0, 0, 1, 1, 0, 0],
                 label=[1, 0, 0, 1, 0, 0])


def test_per_target_ap_is_macro_and_reports_unscorable_targets():
    block = per_target_ap(_metric_rows(), np.array([0.9, 0.1, 0.5, 0.4, 0.2, 0.3]))
    assert block["per_target"]["G0"] == pytest.approx(1.0)
    assert block["per_target"]["G1"] == pytest.approx(0.5)
    assert "G2" not in block["per_target"]                 # no positive -> no AP
    assert block["n_targets_scored"] == 2
    assert block["n_targets_without_positive"] == 1
    assert block["macro_target_ap"] == pytest.approx(0.75)


def test_target_context_ap_gives_a_no_positive_group_exactly_zero():
    block = target_context_ap(_metric_rows(), np.array([0.9, 0.1, 0.5, 0.4, 0.2, 0.3]))
    assert block["n_groups"] == 3                          # (G0,K0), (G1,K1), (G2,K0)
    assert block["n_groups_without_positive"] == 1
    assert block["target_context_ap"] == pytest.approx((1.0 + 0.5 + 0.0) / 3.0)


def test_evaluate_scores_reports_all_three_levels_and_the_positive_rate():
    block = evaluate_scores(_metric_rows(), np.array([0.9, 0.1, 0.5, 0.4, 0.2, 0.3]))
    assert block["n_rows"] == 6 and block["n_positive"] == 2
    assert block["positive_rate"] == pytest.approx(2 / 6)
    assert block["macro_target_ap"] == pytest.approx(0.75)
    assert 0.0 <= block["overall_ap"] <= 1.0
    assert block["n_targets"] == 3


def test_compare_scores_counts_directions_per_target():
    rows = _metric_rows()
    better = np.array([0.9, 0.1, 0.1, 0.9, 0.2, 0.3])   # G1's positive now ranks first
    worse = np.array([0.9, 0.1, 0.5, 0.4, 0.2, 0.3])
    delta = compare_scores(rows, better, worse)
    assert delta["n_targets"] == 2
    assert delta["n_up"] == 1 and delta["n_down"] == 0 and delta["n_flat"] == 1
    assert delta["mean_delta"] == pytest.approx(0.25)
    assert delta["per_target_delta"]["G1"] == pytest.approx(0.5)


# ------------------------------------------------------- controls / baselines
def test_frequency_baseline_reads_training_targets_only():
    rows = _rows(target_index=[0, 0, 1, 1, 2, 2],
                 response_index=[1, 1, 2, 2, 3, 3],
                 context_index=[0, 0, 1, 1, 0, 1],
                 label=[1, 0, 1, 0, 0, 0])
    train = np.array([True, True, True, True, False, False])
    baseline = FrequencyBaseline.fit(rows, train, smoothing=1.0)
    scores_before = baseline.score(rows)
    flipped = type(rows)(target_index=rows.target_index,
                         response_index=rows.response_index,
                         context_index=rows.context_index, ref_mean=rows.ref_mean,
                         label=~rows.label, contexts=rows.contexts,
                         gene_ids=rows.gene_ids, stats=rows.stats)
    assert np.allclose(scores_before, baseline.score(flipped))
    # the two test rows hit a pair that training never saw -> the cell line prior
    held_out = baseline.score(rows.subset(~train))
    assert held_out[0] == pytest.approx(baseline.priors[0], abs=1e-6)
    assert held_out[1] == pytest.approx(baseline.priors[1], abs=1e-6)
    assert baseline.priors[0] == pytest.approx(0.5)      # 1 of 2 training rows
    assert baseline.as_dict()["n_seen_pairs"] == 2


def test_target_permutation_is_fixed_point_free_and_stable_across_contexts():
    rows = _rows(target_index=[0, 0, 1, 1, 2, 2],
                 response_index=[1, 2, 3, 4, 5, 5],
                 context_index=[0, 1, 0, 1, 0, 1],
                 label=[1, 0, 0, 1, 1, 0])
    everything = np.ones(len(rows), dtype=bool)
    permuted = permute_target_assignment(rows, everything, seed=3)
    assert (permuted != rows.target_index).all()           # no target keeps itself
    again = permute_target_assignment(rows, everything, seed=3)
    assert np.array_equal(permuted, again)                 # deterministic per seed
    # the same target must move to the same place in every cell line
    mapping = {int(original): int(new) for original, new
               in zip(rows.target_index, permuted)}
    for original in np.unique(rows.target_index):
        assert len({int(permuted[i]) for i in np.flatnonzero(rows.target_index == original)}) == 1
    assert mapping  # non-empty


def test_target_permutation_needs_two_targets():
    rows = _rows([0], [1], [0], [1])
    with pytest.raises(ValueError, match="at least two"):
        permute_target_assignment(rows, np.ones(1, dtype=bool))


# ------------------------------------------------------------------- training
def _planted_rows(n_targets: int = 4, n_contexts: int = 2, n_response: int = 8,
                  seed: int = 0) -> tuple:
    """A *generalising* rule: DE iff a fixed linear function of [target; response] > 0.

    A lookup table would be unlearnable for unseen targets by construction, so the
    planted signal is a shared linear boundary with 5% label noise: training on some
    targets must transfer to the held-out target, which is exactly what the
    downstream protocol asks of the MLP.
    """
    rng = np.random.default_rng(seed)
    weights = np.array([1.0, -1.0, 0.5, 0.0, 1.0, -1.0, 0.5, 0.0], dtype=np.float32)
    embeddings = rng.normal(size=(n_targets + n_response, 4)).astype(np.float32)
    scores = (embeddings @ weights[:4])[:, None] + (embeddings @ weights[4:])[None, :]
    threshold = float(np.median(scores))
    target_index, response_index, context_index, label = [], [], [], []
    for target in range(n_targets):
        for context in range(n_contexts):
            for response in range(n_response):
                target_index.append(target)
                response_index.append(n_targets + response)
                context_index.append(context)
                positive = bool(scores[target, response] > threshold)
                if rng.random() < 0.05:
                    positive = not positive
                label.append(int(positive))
    rows = _rows(target_index, response_index, context_index, label,
                 gene_ids=tuple(f"G{i}" for i in range(n_targets + n_response)),
                 contexts=tuple(f"K{i}" for i in range(n_contexts)))
    return rows, embeddings


def test_the_mlp_learns_a_planted_signal_above_prevalence():
    """Plumbing: training on some targets must transfer to a held-out target."""
    pytest.importorskip("torch")
    from cofi_gene.downstream import score_rows, train_mlp

    rows, embeddings = _planted_rows()
    masks = {"train": np.isin(rows.target_index, [0, 1]),
             "val": np.isin(rows.target_index, [2]),
             "test": np.isin(rows.target_index, [3])}
    trained = train_mlp(rows, masks, embeddings, embeddings, hidden=(16, 8), lr=0.01,
                        epochs=60, patience=50, batch_size=32, seed=3)
    assert trained["feature_width"] == 2 * 4 + 1 + 2
    assert trained["params"] > 0
    val_prevalence = float(rows.label[masks["val"]].mean())
    # the held-out *target* is where the planted boundary has to generalise
    assert trained["val_macro_ap"] > val_prevalence + 0.1, trained["val_macro_ap"]
    scores = score_rows(trained["model"], rows, masks["test"], embeddings, embeddings)
    block = evaluate_scores(rows.subset(masks["test"]), scores)
    assert np.isfinite(block["macro_target_ap"])
    assert block["n_rows"] == int(masks["test"].sum())


def test_the_mlp_refuses_a_missnaped_mask():
    pytest.importorskip("torch")
    from cofi_gene.downstream import train_mlp

    rows, embeddings = _planted_rows()
    masks = {"train": np.ones(3, dtype=bool),          # wrong length on purpose
             "val": np.isin(rows.target_index, [2])}
    with pytest.raises(ValueError, match="mask 'train' must have shape"):
        train_mlp(rows, masks, embeddings, embeddings, epochs=1)


# ----------------------------------------------------------------------- CLI
def test_cli_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "m6"
    code = cli.main(["--dataset", str(tmp_path / "unused"),
                     "--de", "K562=a.parquet", "RPE1=b.parquet",
                     "--target-source", "b0", "--response-source", "b0",
                     "--epochs", "1", "--out-dir", str(out), "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["de_tables"] == {"K562": "a.parquet", "RPE1": "b.parquet"}
    assert payload["budget"]["epochs"] == 1
    assert payload["frequency_baseline"] is True
    assert not out.exists()


def test_cli_rejects_a_malformed_de_argument():
    with pytest.raises(ValueError, match="CONTEXT=PATH"):
        cli._parse_de(["K562"])


def test_cli_end_to_end_on_the_synthetic_dataset(processed_dir, synthetic_raw, tmp_path):
    pytest.importorskip("torch")
    de_tables = {name: str(path) for name, path in synthetic_raw["de_tables"].items()}
    out = tmp_path / "m6"
    args = ["--dataset", str(processed_dir), "--epochs", "2", "--batch-size", "256",
            "--hidden", "16", "8", "--max-rows", "400", "--seed", "5",
            "--target-source", "b0", "--response-source", "b0",
            "--controls", "permuted-target", "--out-dir", str(out)]
    for name, path in de_tables.items():
        args += ["--de", f"{name}={path}"]
    assert cli.main(args) == 0
    run_dir = out / "m6_b0_target_b0_response_seed5"
    payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (run_dir / "config.json").exists()
    assert payload["metric"] == "macro_target_ap"
    test_block = payload["test"]
    assert test_block["n_rows"] > 0
    assert 0.0 <= test_block["macro_target_ap"] <= 1.0
    assert test_block["n_targets"] == payload["target_split"]["n_test_targets"]
    # the strongest baseline and the "wrong target" control are reported, not extras
    assert payload["baselines"]["frequency"]["test"]["macro_target_ap"] is not None
    assert payload["baselines"]["permuted_target"]["test"]["n_permutations"] == 3
    assert payload["comparisons"]["test_vs_frequency"]["n_targets"] > 0
    assert payload["target_split"]["unassigned_rows"] == 0
    assert payload["dataset"]["dataset_sha256"]
    assert payload["label_rule"]["p_adj_threshold"] == pytest.approx(0.05)
    assert any("frozen" in note for note in payload["notes"])


def test_cli_zero_target_source_is_a_separate_control_run(processed_dir, synthetic_raw,
                                                          tmp_path):
    pytest.importorskip("torch")
    de_tables = {name: str(path) for name, path in synthetic_raw["de_tables"].items()}
    out = tmp_path / "m6"
    args = ["--dataset", str(processed_dir), "--epochs", "1", "--batch-size", "256",
            "--hidden", "8", "--max-rows", "200", "--seed", "5",
            "--target-source", "zero", "--response-source", "b0",
            "--controls", "zero-target", "--out-dir", str(out)]
    for name, path in de_tables.items():
        args += ["--de", f"{name}={path}"]
    assert cli.main(args) == 0
    payload = json.loads((out / "m6_zero_target_b0_response_seed5" / "metrics.json")
                         .read_text(encoding="utf-8"))
    assert payload["embeddings"]["target"]["source"] == "zero"
    assert payload["embeddings"]["target"]["dim"] == \
        payload["embeddings"]["response"]["dim"]
    assert "zero_target_scoring" in payload["baselines"]


# ------------------------------------------------------------ matrix (Week 6)
def _frozen_stage1(processed_dir, tmp_path) -> Path:
    from cofi_gene.config import load_config
    from cofi_gene.dataset import CoFiDataset
    from cofi_gene.train import train_link_prediction

    dataset = CoFiDataset.load(processed_dir)
    stage1 = tmp_path / "stage1"
    for model in ("b0", "b1"):
        config = load_config(REPO / "configs" / f"{model}.yaml", {
            "data": {"processed_dir": str(processed_dir),
                     "visibility_protocol": "cross_view_transfer",
                     "edge_removal_mode": "adjacency", "edge_drop_fraction": 0.0},
            "optim": {"epochs": 1, "eval_every": 1, "early_stop_patience": 1},
            "runtime": {"device": "cpu", "out_dir": str(stage1),
                        "run_name": f"s1_{model}_xfer_drop00_adj_seed42", "seed": 42}})
        train_link_prediction(dataset, config)
    return stage1


def test_matrix_mode_runs_every_model_and_seed_and_summarises(processed_dir,
                                                              synthetic_raw, tmp_path):
    pytest.importorskip("torch")
    stage1 = _frozen_stage1(processed_dir, tmp_path)
    out = tmp_path / "m6"
    args = ["--dataset", str(processed_dir), "--models", "b0", "b1",
            "--seeds", "42", "43", "--frozen-from", str(stage1),
            "--target-source", "checkpoint", "--response-source", "checkpoint",
            "--epochs", "1", "--batch-size", "256", "--hidden", "8",
            "--max-rows", "200", "--out-dir", str(out)]
    for name, path in synthetic_raw["de_tables"].items():
        args += ["--de", f"{name}={path}"]
    assert cli.main(args) == 0

    run_dirs = sorted(path.parent.name for path in out.glob("*/metrics.json"))
    assert run_dirs == ["m6_b0_checkpoint_target_checkpoint_response_seed42",
                        "m6_b0_checkpoint_target_checkpoint_response_seed43",
                        "m6_b1_checkpoint_target_checkpoint_response_seed42",
                        "m6_b1_checkpoint_target_checkpoint_response_seed43"]
    summary = json.loads((out / "downstream_summary.json").read_text(encoding="utf-8"))
    assert set(summary["models"]) == {"b0", "b1"}
    for model in ("b0", "b1"):
        assert summary["models"][model]["n"] == 2
        assert set(summary["models"][model]["per_seed"]) == {"42", "43"}
    assert summary["baselines"]["frequency"]["macro_target_ap"] is not None
    assert summary["baselines"]["permuted_target"]["n_permutations"] == 3
    assert summary["failures"] == []
    markdown = (out / "downstream_summary.md").read_text(encoding="utf-8")
    assert "macro target AP" in markdown and "frequency baseline" in markdown

    # --resume reuses every verified cell instead of retraining
    assert cli.main(args + ["--resume"]) == 0
    summary_again = json.loads((out / "downstream_summary.json")
                               .read_text(encoding="utf-8"))
    assert summary_again["models"]["b1"]["per_seed"] == \
        summary["models"]["b1"]["per_seed"]


def test_matrix_mode_records_a_missing_checkpoint_without_aborting(processed_dir,
                                                                   synthetic_raw,
                                                                   tmp_path):
    pytest.importorskip("torch")
    stage1 = _frozen_stage1(processed_dir, tmp_path)   # only b0 and b1 exist
    out = tmp_path / "m6"
    args = ["--dataset", str(processed_dir), "--models", "b1", "b5",
            "--seeds", "42", "--frozen-from", str(stage1),
            "--target-source", "checkpoint", "--response-source", "checkpoint",
            "--epochs", "1", "--batch-size", "256", "--hidden", "8",
            "--max-rows", "200", "--out-dir", str(out)]
    for name, path in synthetic_raw["de_tables"].items():
        args += ["--de", f"{name}={path}"]
    assert cli.main(args) == 1                 # one cell failed, the other finished
    summary = json.loads((out / "downstream_summary.json").read_text(encoding="utf-8"))
    assert set(summary["models"]) == {"b1"}
    assert len(summary["failures"]) == 1
    assert summary["failures"][0]["model"] == "b5"


def test_matrix_mode_requires_the_stage1_directory(processed_dir, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--dataset", str(processed_dir), "--models", "b1",
                  "--de", "K562=a.parquet", "--out-dir", str(tmp_path / "m6")])


def test_matrix_summary_is_json_serialisable_and_renders():
    summary = {"created_at": "t", "git_commit": "c", "metric": "macro_target_ap",
               "dataset": {"processed_dir": "d"},
               "plan": {"target_source": "checkpoint", "response_source": "b0"},
               "models": {"b1": {"n": 2, "mean": 0.3, "std": 0.01, "min": 0.29,
                                 "max": 0.31, "per_seed": {"42": 0.29, "43": 0.31}}},
               "baselines": {"frequency": {"macro_target_ap": 0.32},
                             "permuted_target": {"macro_target_ap": 0.28}},
               "runs": []}
    json.dumps(summary)                          # must not need a numpy encoder
    markdown = cli.render_matrix_markdown(summary)
    assert "| b1 | 2 | 0.3000 ± 0.0100 | 42:0.2900, 43:0.3100 |" in markdown
    assert "| frequency baseline | — | 0.3200 | — |" in markdown



