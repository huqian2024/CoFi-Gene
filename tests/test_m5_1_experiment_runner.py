"""M5.1 stage runner: plan expansion, completion detection, resume and CLI smoke."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from cofi_gene.manifest import sha256_file

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_experiments.py"


def _install_fake_trainer(monkeypatch, captured: list) -> None:
    """Replace the trainer so the stage runner's dataset wiring is observable.

    The fake never trains; it runs the *real* audit on the directory the resolved
    config points at and writes a minimal ``metrics.json``. That is exactly the
    A06 hash a real cell would record, so a config that points at the wrong
    directory fails here instead of on the server.
    """
    import cofi_gene.audit as audit_module
    import cofi_gene.train as train_module

    def fake_train(dataset, config, device=None, out_dir=None, audit_mode="strict",
                   **_kwargs):
        processed_dir = (config.get("data") or {}).get("processed_dir")
        report = audit_module.audit_dataset(dataset, dataset_dir=processed_dir,
                                           config=config, include_roundtrip=False)
        if audit_mode == "strict":
            audit_module.require_pass(report)
        captured.append({"config": config, "audit": report})
        payload = {
            "run_name": config["runtime"]["run_name"],
            "model": {"name": config["model"]["name"]},
            "config": config,
            "dataset": {"processed_dir": processed_dir, "dataset_sha256": "fake-sha"},
            "audit": {"status": report["status"]},
            "test": {"A": {"average_precision": 0.5, "roc_auc": 0.9}},
            "status": "complete",
        }
        run_dir = Path(out_dir) / config["runtime"]["run_name"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
        # A verifiable record also names artifacts that exist (ticket E).
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (run_dir / "model.pt").write_bytes(b"fake-weights")
        return payload

    monkeypatch.setattr(train_module, "train_link_prediction", fake_train)


def _load_script():
    spec = importlib.util.spec_from_file_location("run_experiments", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_script()


def test_plan_expands_models_ratios_and_seeds_with_self_describing_names():
    cells = runner.plan(1)
    assert len(cells) == len(runner.ALL_MODELS)
    assert {cell["model"] for cell in cells} == set(runner.ALL_MODELS)
    assert cells[0]["run_name"] == "s1_b0_xfer_drop00_adj_seed42"
    assert cells[0]["protocol"] == "cross_view_transfer"
    assert cells[0]["mode"] == "adjacency"

    stage4 = runner.plan(4)
    assert len(stage4) == 6 * 2
    assert {cell["ratio"] for cell in stage4} == {0.0, 0.5}
    assert all(cell["mode"] == "supervision_aware" for cell in stage4)

    stage5 = runner.plan(5, seeds=[43, 44])
    assert {cell["seed"] for cell in stage5} == {43, 44}
    assert len(stage5) == 8 * 2


def test_plan_rejects_out_of_scope_requests():
    with pytest.raises(ValueError, match="stage must be one of"):
        runner.plan(9)
    with pytest.raises(ValueError, match="unknown model"):
        runner.plan(1, models=["b9"])
    with pytest.raises(ValueError, match="only runs"):
        runner.plan(2, models=["b0"])
    with pytest.raises(ValueError, match="only runs ratios"):
        runner.plan(4, ratios=[0.3])
    with pytest.raises(ValueError, match="ratio must be in"):
        runner.plan(1, ratios=[1.5])


def test_stage0_plan_is_a_single_audit_cell():
    cells = runner.plan(0)
    assert len(cells) == 1 and cells[0]["kind"] == "audit"
    assert cells[0]["run_name"] == "s0_audit"


# ------------------------------- E: resume needs evidence, not just a marker
def _train_record(model: str = "b1", dataset_dir: str = "/data/one", seed: int = 42,
                  ratio: float = 0.0, status: str = "complete",
                  audit: dict | None = None) -> dict:
    return {
        "run_name": "cell",
        "model": {"name": model},
        "config": {"runtime": {"seed": seed},
                   "data": {"processed_dir": dataset_dir,
                            "edge_drop_fraction": ratio}},
        "dataset": {"processed_dir": dataset_dir, "dataset_sha256": "sha"},
        "audit": {"status": "PASS"} if audit is None else audit,
        "test": {"A": {"average_precision": 0.9, "roc_auc": 0.95}},
        "status": status,
    }


def _write_cell(run_dir: Path, payload: dict, artifacts=("model.pt", "config.json")):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in artifacts:
        (run_dir / name).write_bytes(b"x")


def test_completion_needs_a_verifiable_record_not_only_a_status_field(tmp_path):
    run_dir = tmp_path / "cell"
    assert runner.is_complete(run_dir) is False          # nothing written yet
    _write_cell(run_dir, {"status": "complete"})         # the old single-field marker
    assert runner.check_cell_completion(run_dir)["complete"] is False
    (run_dir / "metrics.json").write_text("{not json", encoding="utf-8")
    assert runner.check_cell_completion(run_dir)["reason"].startswith("missing")
    bare = tmp_path / "cell_without_artifacts"
    _write_cell(bare, _train_record(), artifacts=())
    verdict = runner.check_cell_completion(bare)
    assert verdict["complete"] is False and "model.pt" in verdict["reason"]
    _write_cell(bare, _train_record())
    assert runner.check_cell_completion(bare)["complete"] is True


def test_completion_rejects_another_dataset_split_or_model(tmp_path):
    cell = {"kind": "train", "model": "b1", "seed": 42, "ratio": 0.0}
    expectation = {"dataset_dir": "/data/one", "audit_mode": "strict"}
    run_dir = tmp_path / "cell"
    _write_cell(run_dir, _train_record())
    assert runner.check_cell_completion(run_dir, cell, expectation)["complete"] is True
    other_data = runner.check_cell_completion(
        run_dir, cell, {"dataset_dir": "/data/two", "audit_mode": "strict"})
    assert other_data["complete"] is False and "other dataset" in other_data["reason"]
    other_model = runner.check_cell_completion(run_dir, {**cell, "model": "b5"},
                                               expectation)
    assert other_model["complete"] is False
    # a legacy record without the data identity is readable but not reusable
    _write_cell(run_dir, {**_train_record(), "dataset": {"processed_dir": "/data/one"}})
    legacy = runner.check_cell_completion(run_dir, cell, expectation)
    assert legacy["complete"] is False and legacy["reason"].startswith("legacy")


def test_completion_checks_the_audit_gate(tmp_path):
    run_dir = tmp_path / "cell"
    _write_cell(run_dir, _train_record(audit={"status": "FAIL", "failed_ids": ["C09"]}))
    expectation = {"dataset_dir": "/data/one", "audit_mode": "strict"}
    assert runner.check_cell_completion(run_dir, {"kind": "train"},
                                        expectation)["complete"] is False
    off = runner.check_cell_completion(run_dir, {"kind": "train"},
                                       {"dataset_dir": "/data/one",
                                        "audit_mode": "off"})
    assert off["complete"] is False        # an audit block with --audit off is a mismatch


def test_a_running_marker_from_a_crashed_cell_is_not_reused():
    """A crash after the in-progress marker must force a retry, not a skip."""
    assert runner.check_cell_completion(
        Path("/nonexistent/cell"))["complete"] is False
    # the marker the trainer writes before its expensive output:
    verdict = runner._check_train_cell(Path("/nonexistent/cell"), {}, {})
    assert verdict["complete"] is False and verdict["reason"].startswith("missing")


def test_frozen_cell_needs_a_valid_eval_json_with_the_right_split(tmp_path):
    run_dir = tmp_path / "frozen"
    cell = {"kind": "evaluate", "model": "b1"}
    expectation = {"split": "test", "dataset_dir": str(tmp_path / "data")}
    checkpoint = tmp_path / "stage1" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    good = {"checkpoint": str(checkpoint), "model": "b1", "split": "test",
            "dataset": {"processed_dir": str(tmp_path / "data")},
            "metrics": {"A": {"average_precision": 0.8, "roc_auc": 0.9}}}
    _write_cell(run_dir, good, artifacts=())
    (run_dir / "eval.json").write_text(json.dumps(good), encoding="utf-8")
    (run_dir / "metrics.json").unlink()
    assert runner.check_cell_completion(run_dir, cell, expectation)["complete"] is True
    for field, value, reason in (("split", "val", "other split"),
                                 ("model", "b5", "other model"),
                                 ("metrics", {}, "no per-channel metrics")):
        broken = {**good, field: value}
        (run_dir / "eval.json").write_text(json.dumps(broken), encoding="utf-8")
        verdict = runner.check_cell_completion(run_dir, cell, expectation)
        assert verdict["complete"] is False and reason in verdict["reason"]
    (run_dir / "eval.json").write_text(json.dumps({**good, "checkpoint": "/gone.pt"}),
                                       encoding="utf-8")
    assert "checkpoint missing" in runner.check_cell_completion(
        run_dir, cell, expectation)["reason"]


def test_completion_requires_a_parsable_complete_metrics_file(tmp_path):
    """Without artifacts and a data identity a record is not reusable (ticket E)."""
    run_dir = tmp_path / "cell"
    assert runner.is_complete(run_dir) is False
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text("{not json", encoding="utf-8")
    assert runner.is_complete(run_dir) is False
    (run_dir / "metrics.json").write_text(json.dumps({"status": "running"}),
                                          encoding="utf-8")
    assert runner.is_complete(run_dir) is False
    (run_dir / "metrics.json").write_text(json.dumps({"status": "complete"}),
                                          encoding="utf-8")
    # ... and a bare status field is no longer enough on its own.
    assert runner.is_complete(run_dir) is False
    _write_cell(run_dir, _train_record())
    assert runner.is_complete(run_dir) is True


def test_summarise_reports_mean_and_sample_std():
    rows = [
        {"model": "b1", "status": "complete", "channels": {"A": 0.8}, "auroc": {}},
        {"model": "b1", "status": "complete", "channels": {"A": 0.9}, "auroc": {}},
        {"model": "b2", "status": "missing", "channels": {"A": 0.1}, "auroc": {}},
    ]
    summary = runner.summarise(rows)
    assert summary["b1"]["A"]["n"] == 2
    assert summary["b1"]["A"]["mean_ap"] == pytest.approx(0.85)
    assert summary["b1"]["A"]["std_ap"] == pytest.approx(0.0707, abs=1e-3)
    assert "b2" not in summary                       # incomplete cells never count
    assert "M5.1 stage 5" in runner.render_markdown(summary, 5, rows)


# ------------------- D: a removal ratio is part of the observation key
def _stage4_rows():
    """The guide's four-row counterexample: same model/channel, two ratios, 2 seeds."""
    return [
        {"model": "b1", "ratio": 0.0, "seed": 42, "status": "complete",
         "channels": {"A": 0.2}, "auroc": {"A": 0.9}},
        {"model": "b1", "ratio": 0.0, "seed": 43, "status": "complete",
         "channels": {"A": 0.4}, "auroc": {"A": 0.7}},
        {"model": "b1", "ratio": 0.5, "seed": 42, "status": "complete",
         "channels": {"A": 0.6}, "auroc": {"A": 0.8}},
        {"model": "b1", "ratio": 0.5, "seed": 43, "status": "complete",
         "channels": {"A": 0.8}, "auroc": {"A": 0.6}},
    ]


def test_stage_summary_keeps_ratios_apart_and_averages_only_seeds():
    summary = runner.summarise(_stage4_rows())
    assert set(summary["b1"]) == {"A@drop00", "A@drop50"}
    assert summary["b1"]["A@drop00"]["mean_ap"] == pytest.approx(0.3)
    assert summary["b1"]["A@drop50"]["mean_ap"] == pytest.approx(0.7)
    assert summary["b1"]["A@drop50"]["n"] == 2
    assert summary["b1"]["A@drop50"]["std_ap"] == pytest.approx(0.1414, abs=1e-3)
    # order of the rows must not change the table
    assert runner.summarise(list(reversed(_stage4_rows()))) == summary
    markdown = runner.render_markdown(summary, 4, _stage4_rows())
    assert "A@drop00" in markdown and "A@drop50" in markdown


def test_single_ratio_stage_keeps_one_column_per_channel():
    rows = [{"model": "b1", "ratio": 0.0, "seed": seed, "status": "complete",
             "channels": {"A": 0.9}, "auroc": {}}
            for seed in (42, 43, 44)]
    summary = runner.summarise(rows)
    assert set(summary["b1"]) == {"A"}
    assert summary["b1"]["A"]["n"] == 3


def test_duplicate_observation_keys_are_reported_not_averaged():
    rows = [{"model": "b1", "ratio": 0.5, "seed": 42, "status": "complete",
             "channels": {"A": 0.6}, "auroc": {}},
            {"model": "b1", "ratio": 0.5, "seed": 42, "status": "complete",
             "channels": {"A": 0.9}, "auroc": {}}]
    diagnostics = runner.observation_diagnostics(rows)
    assert diagnostics["duplicate_observations"] == ["b1/A/drop50/seed42"]
    summary = runner.summarise(rows)
    assert summary["b1"]["A"]["n"] == 1            # one cell, not two "replicates"
    assert summary["b1"]["A"]["mean_ap"] == pytest.approx(0.6)   # first value wins
    assert "duplicate" in runner.render_markdown(summary, 4, rows).lower()


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "stage1"
    code = runner.main(["--stage", "1", "--dataset", str(tmp_path / "unused"),
                        "--out-dir", str(out), "--only-models", "b3", "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert [cell["run_name"] for cell in payload["cells"]] == [
        "s1_b3_xfer_drop00_adj_seed42"]
    assert not out.exists()


def test_stage0_audits_a_real_build_and_writes_the_report(processed_dir, tmp_path):
    out = tmp_path / "stage0"
    code = runner.main(["--stage", "0", "--dataset", str(processed_dir),
                        "--out-dir", str(out)])
    assert code == 0
    report = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert (out / "audit.md").exists()


def test_stage1_trains_one_cell_then_resume_skips_it_and_stage3_reuses_it(
        processed_dir, tmp_path):
    pytest.importorskip("torch")
    stage1 = tmp_path / "stage1"
    args = ["--stage", "1", "--dataset", str(processed_dir),
            "--only-models", "b1", "--epochs", "1", "--out-dir", str(stage1)]
    assert runner.main(args) == 0
    run_dir = stage1 / "s1_b1_xfer_drop00_adj_seed42"
    record = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert record["status"] == "complete"
    assert record["protocol"]["visibility_protocol"] == "cross_view_transfer"
    assert record["audit"]["status"] == "PASS"
    assert (run_dir / "audit.json").exists()
    assert (run_dir / "model.pt").exists()

    # A second run with --resume must not retrain the cell.
    assert runner.main(args + ["--resume"]) == 0

    # Stage 3 scores the frozen checkpoint without training.
    stage3 = tmp_path / "stage3"
    assert runner.main(["--stage", "3", "--dataset", str(processed_dir),
                        "--only-models", "b1", "--frozen-from", str(stage1),
                        "--out-dir", str(stage3)]) == 0
    evaluated = json.loads((stage3 / "s3_b1_xfer_drop00_adj_seed42"
                            / "eval.json").read_text(encoding="utf-8"))
    assert evaluated["model"] == "b1"
    assert evaluated["metrics"]["A"]["n_positives"] > 0
    assert 0.0 <= evaluated["metrics"]["A"]["average_precision"] <= 1.0
    assert evaluated["visibility"]["protocol"] == "cross_view_transfer"


def test_stage3_without_a_checkpoint_fails_but_keeps_the_summary(processed_dir, tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "stage3"
    code = runner.main(["--stage", "3", "--dataset", str(processed_dir),
                        "--only-models", "b2", "--frozen-from", str(tmp_path / "nope"),
                        "--out-dir", str(out)])
    assert code == 1
    summary = json.loads((out / "stage3_summary.json").read_text(encoding="utf-8"))
    assert summary["summary"] == {}
    assert any(row["status"] == "missing" for row in summary["rows"])


# ------------------------------------------- A: one dataset identity per entry
def test_stage_entry_audits_and_hashes_the_dataset_it_was_given(monkeypatch,
                                                                processed_dir, tmp_path):
    """The config, the A06 hash and the recorded row must name the same directory."""
    captured: list = []
    _install_fake_trainer(monkeypatch, captured)
    out = tmp_path / "stage1"
    code = runner.main(["--stage", "1", "--dataset", str(processed_dir),
                        "--only-models", "b0", "--out-dir", str(out)])
    assert code == 0
    assert captured[0]["config"]["data"]["processed_dir"] == str(processed_dir)
    report = captured[0]["audit"]
    assert report["status"] == "PASS", report["failed_ids"]
    hash_check = next(check for check in report["checks"]
                      if check["id"] == "A06-dataset-hash")
    assert hash_check["detail"].endswith(sha256_file(processed_dir / "dataset.npz"))
    summary = json.loads((out / "stage1_summary.json").read_text(encoding="utf-8"))
    assert summary["settings"]["dataset"] == str(processed_dir)
    assert summary["rows"][0]["dataset_dir"] == str(processed_dir)


def test_stage_entry_ignores_a_default_dataset_holding_other_data(monkeypatch,
                                                                  processed_dir, tmp_path):
    """A decoy at the config default must never supply this run's identity."""
    monkeypatch.chdir(tmp_path)          # the default is the *relative* config path
    decoy = tmp_path / "data" / "processed" / "synthetic_v1"
    decoy.mkdir(parents=True)
    (decoy / "dataset.npz").write_bytes(b"a different dataset")
    (decoy / "dataset.json").write_text("{}", encoding="utf-8")
    captured: list = []
    _install_fake_trainer(monkeypatch, captured)
    out = tmp_path / "stage1"
    assert runner.main(["--stage", "1", "--dataset", str(processed_dir),
                        "--only-models", "b0", "--out-dir", str(out)]) == 0
    hash_check = next(check for check in captured[0]["audit"]["checks"]
                      if check["id"] == "A06-dataset-hash")
    assert hash_check["detail"].endswith(sha256_file(processed_dir / "dataset.npz"))
    assert sha256_file(decoy / "dataset.npz") not in hash_check["detail"]


def test_stage_dry_run_accepts_a_missing_dataset_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "plan-only"
    code = runner.main(["--stage", "5", "--dataset", str(tmp_path / "does-not-exist"),
                        "--only-models", "b0", "--only-seeds", "42",
                        "--out-dir", str(out), "--dry-run"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert [cell["run_name"] for cell in payload["cells"]] == [
        "s5_b0_xfer_drop00_adj_seed42"]
    assert not out.exists()


def test_resume_retries_a_cell_that_crashed_after_the_marker(monkeypatch, processed_dir,
                                                             tmp_path):
    """A crash must leave a retryable cell, never a "complete" shortcut."""
    calls: list[str] = []

    def crashing_train(dataset, config, device=None, out_dir=None, **_kwargs):
        run_name = config["runtime"]["run_name"]
        calls.append(run_name)
        run_dir = Path(out_dir) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        # exactly what cofi_gene.train writes before its expensive output
        (run_dir / "metrics.json").write_text(
            json.dumps({"run_name": run_name, "status": "running"}), encoding="utf-8")
        raise RuntimeError("disk full")

    import cofi_gene.train as train_module

    monkeypatch.setattr(train_module, "train_link_prediction", crashing_train)
    out = tmp_path / "stage1"
    args = ["--stage", "1", "--dataset", str(processed_dir), "--only-models", "b1",
            "--out-dir", str(out)]
    assert runner.main(args) == 1
    assert runner.main(args + ["--resume"]) == 1
    assert calls == ["s1_b1_xfer_drop00_adj_seed42"] * 2   # retried, not skipped
    summary = json.loads((out / "stage1_summary.json").read_text(encoding="utf-8"))
    assert summary["rows"][0]["status"] == "incomplete"
    assert "incomplete" in summary["rows"][0]["reason"]
    assert "incomplete:" in (out / "stage1_summary.md").read_text(encoding="utf-8")


def test_resume_skips_a_verified_cell_and_reports_a_legacy_one(monkeypatch, processed_dir,
                                                               tmp_path):
    calls: list[str] = []
    _install_fake_trainer(monkeypatch, calls)
    out = tmp_path / "stage1"
    args = ["--stage", "1", "--dataset", str(processed_dir), "--only-models", "b1",
            "--out-dir", str(out)]
    assert runner.main(args) == 0
    assert len(calls) == 1
    assert runner.main(args + ["--resume"]) == 0
    assert len(calls) == 1                       # verified complete -> skipped
    # Now blank the data identity: the record is readable but cannot be reused.
    metrics_path = out / "s1_b1_xfer_drop00_adj_seed42" / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["dataset"] = {"processed_dir": payload["dataset"]["processed_dir"]}
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")
    assert runner.main(args + ["--resume"]) == 0
    assert len(calls) == 2                       # re-ran instead of trusting it


