"""Upstream training smoke tests on the synthetic dataset (needs torch)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cofi_gene.config import load_config  # noqa: E402
from cofi_gene.dataset import CoFiDataset  # noqa: E402
from cofi_gene.train import evaluate_split, main as train_main, set_seed, train_link_prediction  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _config(model: str, out_dir, epochs: int = 4):
    return load_config(REPO / "configs" / f"{model}.yaml", {
        "optim": {"epochs": epochs, "eval_every": 2, "early_stop_patience": 4},
        "runtime": {"device": "cpu", "out_dir": str(out_dir), "seed": 7},
    })


@pytest.mark.parametrize("model", ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"])
def test_every_registered_model_trains_end_to_end(model, processed_dataset, tmp_path):
    record = train_link_prediction(processed_dataset, _config(model, tmp_path))
    assert record["best_epoch"] >= 1
    assert np.isfinite(record["best_val_mean_ap"])
    for channel, metrics in record["test"].items():
        assert metrics["n_positives"] > 0 and metrics["n_negatives"] > 0
        assert 0.0 <= metrics["average_precision"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert set(record["test"]) == set(CHANNEL_KEYS[model])
    run_dir = tmp_path / record["run_name"]
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "model.pt").exists()
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["model"]["name"] == model
    assert saved["notes"]


CHANNEL_KEYS = {"b0": ("A", "B"), "b1": ("A",), "b2": ("B",), "b3": ("A", "B"),
                "b4": ("A", "B"), "b5": ("A", "B"), "b6": ("A", "B"), "b7": ("A", "B")}


@pytest.mark.parametrize("model", ["b3", "b4", "b5", "b6"])
def test_training_is_deterministic_for_a_fixed_seed(model, processed_dataset, tmp_path):
    config = _config(model, tmp_path, epochs=2)
    first = train_link_prediction(processed_dataset, config)
    second = train_link_prediction(processed_dataset, config)
    assert [h["train_loss"] for h in first["history"]] == \
        [h["train_loss"] for h in second["history"]]
    assert first["test"] == second["test"]


def test_set_seed_makes_torch_and_numpy_reproducible():
    set_seed(3)
    first = (torch.rand(3).tolist(), np.random.rand(2).tolist())
    set_seed(3)
    second = (torch.rand(3).tolist(), np.random.rand(2).tolist())
    assert first == second


def test_model_learns_above_the_prevalence_baseline(processed_dataset, tmp_path):
    """A plumbing test that cannot detect a broken trainer is worthless.

    With 1:1 negatives the AUPRC of a random predictor equals 0.5, and the
    synthetic features/edges share a planted community structure, so a working
    B1 must clearly exceed that baseline.
    """
    record = train_link_prediction(processed_dataset, _config("b1", tmp_path, epochs=30))
    assert record["best_val_mean_ap"] > 0.65, record["best_val_mean_ap"]
    assert record["test"]["A"]["average_precision"] > 0.5


def test_skip_test_flag_never_scores_the_test_split(processed_dataset, tmp_path):
    """Week 3 smoke runs must be able to train without ever touching the test split."""
    config = _config("b4", tmp_path, epochs=2)
    record = train_link_prediction(processed_dataset, config, evaluate_test=False)
    assert record["test"] is None
    assert any("NOT scored" in note for note in record["notes"])
    saved = json.loads((tmp_path / record["run_name"] / "metrics.json").read_text(
        encoding="utf-8"))
    assert saved["test"] is None
    assert saved["val"] and saved["best_val_mean_ap"] == record["best_val_mean_ap"]
    # ... while the default keeps the Week 2 behaviour unchanged.
    with_test = train_link_prediction(processed_dataset, config, evaluate_test=True)
    assert set(with_test["test"]) == set(CHANNEL_KEYS["b4"])


def test_cli_skip_test_flag_is_accepted(processed_dir, tmp_path):
    assert train_main(["--config", "configs/b5.yaml", "--dataset", str(processed_dir),
                       "--out-dir", str(tmp_path), "--epochs", "2", "--seed", "3",
                       "--run-name", "cli_b5_no_test", "--skip-test"]) == 0
    saved = json.loads((tmp_path / "cli_b5_no_test" / "metrics.json").read_text(
        encoding="utf-8"))
    assert saved["test"] is None
    assert saved["model"]["fusion_kind"] == "attention"
    assert saved["model"]["edge_heads"] == "per_channel"


def test_evaluate_split_uses_held_out_edges_only(processed_dataset):
    from cofi_gene.models import build_adjacencies, build_model

    model = build_model("b1", feature_dim=processed_dataset.num_features, dropout=0.0)
    x = torch.as_tensor(processed_dataset.X)
    part = processed_dataset.channel("A")
    adjacencies = build_adjacencies(
        {"A": torch.as_tensor(part.encode_edges)},
        {"A": torch.as_tensor(part.encode_weights)}, processed_dataset.num_nodes)
    val = evaluate_split(model, x, adjacencies, processed_dataset, "val")["A"]
    test = evaluate_split(model, x, adjacencies, processed_dataset, "test")["A"]
    assert val["n_positives"] == part.val.shape[1]
    assert test["n_positives"] == part.test.shape[1]


def test_cli_dry_run_and_missing_dataset(processed_dir, tmp_path):
    assert train_main(["--config", "configs/b3.yaml", "--dataset", str(processed_dir),
                       "--dry-run"]) == 0
    with pytest.raises(FileNotFoundError):
        train_main(["--config", "configs/b3.yaml",
                    "--dataset", str(tmp_path / "does_not_exist"), "--dry-run"])


def test_cuda_request_without_gpu_fails_loudly(processed_dir, tmp_path):
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine")
    config = _config("b1", tmp_path, epochs=1)
    config["runtime"]["device"] = "cuda"
    dataset = CoFiDataset.load(processed_dir)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        train_link_prediction(dataset, config)


# --------------------------- C: a parameter-free B0 is scored, not "trained"
def _parameter_free_b0_config(processed_dataset, out_dir, epochs: int = 3):
    """B0 with ``fusion_dim == feature_dim``: identity + dot head, zero parameters."""
    return load_config(REPO / "configs" / "b0.yaml", {
        "model": {"fusion_dim": int(processed_dataset.num_features)},
        "optim": {"epochs": epochs, "eval_every": 1, "early_stop_patience": 2},
        "runtime": {"device": "cpu", "out_dir": str(out_dir), "seed": 7},
    })


def test_parameter_free_b0_is_scored_without_constructing_an_optimizer(
        monkeypatch, processed_dataset, tmp_path):
    """Adam raises on an empty parameter list, so the trainer must not build it."""
    def boom(*args, **kwargs):   # pragma: no cover - only runs when the bug returns
        raise AssertionError("Adam must not be constructed for a parameter-free model")

    monkeypatch.setattr(torch.optim, "Adam", boom)
    config = _parameter_free_b0_config(processed_dataset, tmp_path)
    record = train_link_prediction(processed_dataset, config)
    assert record["model"]["parameter_count"] == 0
    assert record["model"]["trainable_parameters"] == 0
    assert record["optimizer_steps"] == 0          # no optimisation step was taken
    assert record["history"] == []                 # ... so there is no loss history
    assert record["best_epoch"] == 0               # not a budget-saturated cell
    assert np.isfinite(record["best_val_mean_ap"])
    assert record["test"]["A"]["n_positives"] > 0
    assert any("without optimisation" in note for note in record["notes"])
    run_dir = tmp_path / record["run_name"]
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "model.pt").exists()


def test_parameter_free_b0_checkpoint_reloads_and_scores(processed_dataset, processed_dir,
                                                         tmp_path):
    from cofi_gene.evaluate import evaluate_checkpoint

    config = _parameter_free_b0_config(processed_dataset, tmp_path, epochs=1)
    record = train_link_prediction(processed_dataset, config)
    checkpoint = tmp_path / record["run_name"] / "model.pt"
    result = evaluate_checkpoint(processed_dataset, checkpoint, split="test")
    assert result["model"] == "b0"
    assert result["metrics"]["A"]["n_positives"] > 0
    assert 0.0 <= result["metrics"]["A"]["average_precision"] <= 1.0


# ------------------------------- E: the completion record is published last
def test_a_crash_before_the_artifacts_leaves_no_complete_record(monkeypatch,
                                                                processed_dataset,
                                                                tmp_path):
    import cofi_gene.train as train_module

    def boom(*args, **kwargs):
        raise OSError("disk full while writing the audit")

    monkeypatch.setattr(train_module, "write_audit_report", boom)
    config = _config("b1", tmp_path, epochs=1)
    config["runtime"]["run_name"] = "publish_order"
    with pytest.raises(OSError, match="disk full"):
        train_link_prediction(processed_dataset, config)
    run_dir = tmp_path / "publish_order"
    record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert record["status"] == "running"        # not a false completion marker
    assert not (run_dir / "model.pt").exists()


def test_a_finished_run_writes_the_record_last_and_atomically(processed_dataset,
                                                              tmp_path):
    config = _config("b1", tmp_path, epochs=1)
    config["runtime"]["run_name"] = "atomic_publish"
    record = train_link_prediction(processed_dataset, config)
    run_dir = tmp_path / "atomic_publish"
    assert record["status"] == "complete"
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["status"] == "complete"
    for name in ("model.pt", "config.json", "audit.json"):
        assert (run_dir / name).exists()
    assert not list(run_dir.glob(".*.tmp"))     # no temporary file left behind


def test_a_crash_during_training_invalidates_an_earlier_complete_record(
        monkeypatch, processed_dataset, tmp_path):
    """Re-running a finished cell must first erase the old "complete" claim."""
    config = _config("b1", tmp_path, epochs=1)
    config["runtime"]["run_name"] = "rerun_cell"
    assert train_link_prediction(processed_dataset, config)["status"] == "complete"

    def boom(*args, **kwargs):
        raise RuntimeError("killed during training")

    import cofi_gene.train as train_module

    monkeypatch.setattr(train_module, "evaluate_split", boom)
    with pytest.raises(RuntimeError, match="killed"):
        train_link_prediction(processed_dataset, config)
    record = json.loads((tmp_path / "rerun_cell" / "metrics.json")
                        .read_text(encoding="utf-8"))
    assert record["status"] == "running"
