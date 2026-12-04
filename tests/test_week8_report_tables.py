"""Week 8 report tables: assembled from run artifacts, missing inputs stay visible."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "make_report_tables", REPO / "scripts" / "make_report_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tables_cli = _load()


def _run(root: Path, model: str, seed: int, ap: float, *, ratio: float = 0.0,
         mode: str = "adjacency", run_name: str | None = None) -> Path:
    run_dir = root / (run_name or f"{model}_seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_dir.name,
        "model": {"name": model},
        "config": {"runtime": {"seed": seed}, "optim": {"epochs": 200},
                   "data": {"edge_drop_fraction": ratio}},
        "dataset": {"dataset_sha256": "sha"},
        "protocol": {"visibility_protocol": "cross_view_transfer",
                     "edge_removal_mode": mode, "edge_drop_fraction": ratio,
                     "negative_strategy": {"A": "uniform_random",
                                           "B": "uniform_random"}},
        "best_epoch": 10,
        "test": {"A": {"average_precision": ap, "roc_auc": 0.9}},
        "status": "complete",
    }
    (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def _downstream(root: Path, model: str, seed: int, macro: float) -> Path:
    run_dir = root / f"m6_{model}_checkpoint_target_b0_response_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_dir.name, "model": model, "seed": seed,
        "metric": "macro_target_ap",
        "dataset": {"processed_dir": "data/processed/real_v1_1",
                    "dataset_sha256": "sha"},
        "target_split": {"n_train_targets": 10, "n_val_targets": 2,
                         "n_test_targets": 2, "unassigned_rows": 0},
        "test": {"macro_target_ap": macro, "target_context_ap": macro - 0.01,
                 "overall_ap": macro + 0.05, "positive_rate": 0.1, "n_targets": 2},
        "val": {"macro_target_ap": macro},
        "baselines": {
            "frequency": {"test": {"macro_target_ap": 0.32,
                                   "target_context_ap": 0.31, "overall_ap": 0.28}},
            "permuted_target": {"test": {"macro_target_ap": 0.28,
                                         "n_permutations": 3}},
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_missing_inputs_are_reported_instead_of_vanishing(tmp_path):
    tables = {
        "created_at": "t", "git_commit": "c",
        "baselines": tables_cli.baselines_table(None),
        "upstream": tables_cli.upstream_table(None),
        "robustness": tables_cli.robustness_table(str(tmp_path / "nope")),
    }
    tables["downstream"], figure = tables_cli.downstream_table(None)
    tables["sources"] = []
    tables["missing"] = ["baselines", "upstream", "robustness", "downstream"]
    markdown = tables_cli.render_markdown(tables)
    assert markdown.count("> missing:") == 4
    assert "缺失" in markdown
    assert figure == {}


def test_upstream_table_reads_seed_mean_and_paired_deltas(tmp_path):
    for seed, ap in ((42, 0.90), (43, 0.92), (44, 0.94)):
        _run(tmp_path / "stage5", "b1", seed, ap)
        _run(tmp_path / "stage5", "b0", seed, 0.80)
    block = tables_cli.upstream_table(tmp_path / "stage5")
    assert block["status"] == "ok"
    assert block["models"]["b1"]["A"]["n"] == 3
    assert block["models"]["b1"]["A"]["mean"] == pytest.approx(0.92)
    assert block["models"]["b1"]["A"]["std"] == pytest.approx(0.02)
    delta = block["comparisons"]["b1-b0"]["A"]
    assert delta["mean"] == pytest.approx(0.12)
    assert delta["consistent_sign"] is True
    assert block["budget"]["n_runs"] == 6


def test_robustness_table_is_split_by_ratio(tmp_path):
    for ratio in (0.0, 0.5):
        for seed in (42, 43):
            _run(tmp_path / "stage4", "b1", seed, 0.9 - ratio * 0.1, ratio=ratio,
                 mode="supervision_aware",
                 run_name=f"b1_drop{int(ratio * 100):02d}_seed{seed}")
    block = tables_cli.robustness_table(tmp_path / "stage4")
    assert block["status"] == "ok"
    assert sorted(block["ratios"]) == ["0.00", "0.50"]
    assert block["ratios"]["0.50"]["models"]["b1"]["A"]["mean"] == pytest.approx(0.85)
    assert block["ratios"]["0.50"]["n_runs"] == 2


def test_downstream_table_feeds_the_figure_payload(tmp_path):
    for seed, macro in ((42, 0.31), (43, 0.33)):
        _downstream(tmp_path / "m6", "b6", seed, macro)
    block, figure = tables_cli.downstream_table(tmp_path / "m6")
    assert block["status"] == "ok"
    assert block["models"]["b6"]["macro_target_ap"]["n"] == 2
    assert block["models"]["b6"]["macro_target_ap"]["mean"] == pytest.approx(0.32)
    assert block["baselines"]["frequency"]["macro_target_ap"] == pytest.approx(0.32)
    assert block["baselines"]["permuted_target"]["macro_target_ap"] == pytest.approx(0.28)
    # the figure payload is exactly what make_figures --kind downstream expects
    assert figure["metric"] == "macro_target_ap"
    assert figure["models"]["b6"]["mean"] == pytest.approx(0.32)
    assert figure["models"]["b6"]["std"] == pytest.approx(0.014142, abs=1e-5)
    assert figure["models"]["b6"]["n"] == 2
    json.dumps(figure)


def test_cli_writes_tables_and_the_downstream_figure_input(tmp_path, capsys):
    for seed, ap in ((42, 0.90), (43, 0.92)):
        _run(tmp_path / "stage5", "b1", seed, ap)
    _downstream(tmp_path / "m6", "b1", 42, 0.30)
    baselines = {
        "results": {"A": {"adamic_adar": {"average_precision": 0.92},
                          "feature_cosine": {"average_precision": 0.81}},
                    "B": {"adamic_adar": {"average_precision": 0.98}}}}
    path = tmp_path / "baselines.json"
    path.write_text(json.dumps(baselines), encoding="utf-8")
    out = tmp_path / "tables"
    code = tables_cli.main(["--baselines", str(path),
                            "--stage5", str(tmp_path / "stage5"),
                            "--downstream", str(tmp_path / "m6"),
                            "--out-dir", str(out)])
    assert code == 2                     # --stage4 was not given: reported, not hidden
    assert "missing sections" in capsys.readouterr().out
    payload = json.loads((out / "tables.json").read_text(encoding="utf-8"))
    assert payload["missing"] == ["robustness"]
    assert payload["upstream"]["status"] == "ok"
    assert (out / "downstream_table.json").exists()
    markdown = (out / "tables.md").read_text(encoding="utf-8")
    assert "表 2 上游" in markdown and "frequency baseline" in markdown
    assert "> missing:" in markdown


def test_non_downstream_records_are_skipped_with_a_reason(tmp_path):
    _downstream(tmp_path / "m6", "b1", 42, 0.30)
    other = tmp_path / "m6" / "upstream_like"
    other.mkdir(parents=True)
    (other / "metrics.json").write_text(json.dumps({
        "run_name": "upstream_like", "model": {"name": "b1"}, "status": "complete",
        "test": {"A": {"average_precision": 0.9}}}), encoding="utf-8")
    block, _ = tables_cli.downstream_table(tmp_path / "m6")
    assert block["status"] == "ok"
    assert block["n_runs"] == 1
    assert any("other primary metric" in entry["reason"] for entry in block["skipped"])
