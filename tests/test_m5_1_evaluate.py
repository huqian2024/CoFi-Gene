"""M5.1 frozen evaluation: protocol restoration, data identity, feedback defaults.

The point of a frozen evaluation is that it scores the *same* graph the checkpoint
was trained on, so these tests compare the evaluation protocol with the training
record instead of only checking that numbers come out.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cofi_gene.config import load_config  # noqa: E402
from cofi_gene.evaluate import (checkpoint_protocol_notes, dataset_identity,  # noqa: E402
                                evaluate_checkpoint, resolve_protocol_config)
from cofi_gene.feedback_report import feedback_edge_table  # noqa: E402
from cofi_gene.models import build_adjacencies, build_model  # noqa: E402
from cofi_gene.perturbation import (cross_view_permutation,  # noqa: E402
                                    permutation_fingerprint)
from cofi_gene.train import train_link_prediction  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _config(model: str, out_dir, extra_data: dict | None = None, seed: int = 7):
    data = {"visibility_protocol": "cross_view_transfer",
            "edge_removal_mode": "supervision_aware", "edge_drop_fraction": 0.5}
    data.update(extra_data or {})
    return load_config(REPO / "configs" / f"{model}.yaml", {
        "data": data,
        "optim": {"epochs": 1, "eval_every": 1, "early_stop_patience": 1},
        "runtime": {"device": "cpu", "out_dir": str(out_dir), "seed": seed},
    })


def test_evaluate_restores_the_checkpoint_protocol(processed_dataset, tmp_path):
    """No overrides: the 50% supervision-aware removal must come back from the file."""
    config = _config("b5", tmp_path)
    record = train_link_prediction(processed_dataset, config)
    trained = record["perturbation"]
    checkpoint = tmp_path / record["run_name"] / "model.pt"

    result = evaluate_checkpoint(processed_dataset, checkpoint, split="test")
    assert result["edge_removal_mode"] == "supervision_aware"
    assert result["edge_drop_fraction"] == pytest.approx(0.5)
    assert result["overrides"] == {}
    assert result["reproduces_checkpoint"] is True
    assert result["checkpoint_config"]["unverifiable"] == []
    # the same edges were removed in training and in the frozen evaluation
    for channel, stats in result["perturbation"]["channels"].items():
        assert stats["num_encode_edges_after"] == \
            trained["channels"][channel]["num_encode_edges_after"]
        assert stats["num_train_positives_removed"] == \
            trained["channels"][channel]["num_train_positives_removed"]


def test_an_explicit_zero_overrides_the_checkpointed_fraction(processed_dataset,
                                                             tmp_path):
    config = _config("b5", tmp_path)
    record = train_link_prediction(processed_dataset, config)
    checkpoint = tmp_path / record["run_name"] / "model.pt"
    result = evaluate_checkpoint(processed_dataset, checkpoint, split="test",
                                 edge_drop_fraction=0.0)
    assert result["edge_drop_fraction"] == pytest.approx(0.0)
    assert result["overrides"] == {"edge_drop_fraction": 0.0}
    assert result["differs_from_checkpoint"] == ["edge_drop_fraction"]
    assert result["reproduces_checkpoint"] is False
    assert result["perturbation"]["channels"]["A"]["num_encode_edges_removed"] == 0
    # re-stating the checkpointed value explicitly still counts as reproducing it
    same = evaluate_checkpoint(processed_dataset, checkpoint, split="test",
                               edge_drop_fraction=0.5,
                               edge_removal_mode="supervision_aware",
                               protocol="cross_view_transfer")
    assert same["overrides"] and same["reproduces_checkpoint"] is True


def test_evaluate_reproduces_the_cross_view_misalignment(processed_dataset, tmp_path):
    config = _config("b5", tmp_path, {"edge_drop_fraction": 0.0,
                                      "misalign_cross_view": True})
    record = train_link_prediction(processed_dataset, config)
    trained = record["perturbation"]["cross_view"]
    checkpoint = tmp_path / record["run_name"] / "model.pt"

    result = evaluate_checkpoint(processed_dataset, checkpoint, split="test")
    assert result["misalign_cross_view"]["applied"] is True
    assert result["misalign_cross_view"]["permutation_sha256"] == \
        trained["permutation_sha256"]

    # ... and the score really is taken with the shuffle switched on: the same
    # weights without the permutation must give a different number.
    from cofi_gene.evaluate import build_model_from_checkpoint, load_checkpoint, score_split

    payload = load_checkpoint(checkpoint)
    model, run_config = build_model_from_checkpoint(payload,
                                                   processed_dataset.num_features)
    edges = {channel: torch.as_tensor(processed_dataset.channel(channel).encode_edges)
             for channel in model.channels}
    weights = {channel: torch.as_tensor(processed_dataset.channel(channel).encode_weights)
               for channel in model.channels}
    adjacencies = build_adjacencies(edges, weights, processed_dataset.num_nodes)
    x = torch.as_tensor(processed_dataset.X)
    straight = score_split(model, x, adjacencies, processed_dataset, "test")
    model.set_cross_view_permutation(
        cross_view_permutation(processed_dataset.num_nodes,
                               int(run_config["runtime"]["seed"])))
    shuffled = score_split(model, x, adjacencies, processed_dataset, "test")
    assert straight["A"]["average_precision"] != pytest.approx(
        shuffled["A"]["average_precision"])
    assert result["metrics"]["A"]["average_precision"] == pytest.approx(
        shuffled["A"]["average_precision"])


def test_evaluate_records_the_data_identity(processed_dataset, tmp_path):
    config = _config("b1", tmp_path, {"edge_drop_fraction": 0.0})
    record = train_link_prediction(processed_dataset, config)
    checkpoint = tmp_path / record["run_name"] / "model.pt"
    result = evaluate_checkpoint(processed_dataset, checkpoint, split="test")
    identity = result["identity"]
    part = processed_dataset.channel("A")
    assert identity["num_nodes"] == processed_dataset.num_nodes
    assert identity["gene_ids_sha256"] and identity["features_sha256"]
    assert identity["channels"]["A"]["num_test"] == part.test.shape[1]
    assert identity["channels"]["A"]["test_sha256"]
    assert identity["channels"]["A"]["encode_edges_sha256"]


def test_a_legacy_checkpoint_says_what_cannot_be_verified(processed_dataset, tmp_path):
    """An old checkpoint has no protocol keys; the result must not claim it does."""
    config = _config("b1", tmp_path, {"edge_drop_fraction": 0.0})
    record = train_link_prediction(processed_dataset, config)
    checkpoint = tmp_path / record["run_name"] / "model.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stripped = json.loads(json.dumps(payload["config"]))
    for key in ("visibility_protocol", "edge_removal_mode", "edge_drop_fraction",
                "drop_channels"):
        stripped["data"].pop(key, None)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    torch.save({**payload, "config": stripped}, legacy / "model.pt")
    result = evaluate_checkpoint(processed_dataset, legacy / "model.pt", split="test")
    assert set(result["checkpoint_config"]["unverifiable"]) == {
        "visibility_protocol", "edge_removal_mode", "edge_drop_fraction"}
    assert result["protocol"] == "cross_view_transfer"      # documented fallback


def test_protocol_resolution_replaces_a_legacy_mask_flag():
    """A legacy ``mask_other_view`` must not clash with an explicit protocol."""
    run_config = {"data": {"mask_other_view": True, "edge_drop_fraction": 0.3},
                  "runtime": {"seed": 5}}
    resolved, overrides = resolve_protocol_config(
        run_config, protocol="cross_view_transfer")
    assert resolved["data"]["visibility_protocol"] == "cross_view_transfer"
    assert "mask_other_view" not in resolved["data"]
    assert resolved["data"]["edge_drop_fraction"] == pytest.approx(0.3)
    assert overrides == {"visibility_protocol": "cross_view_transfer"}
    notes = checkpoint_protocol_notes({"data": {"mask_other_view": True},
                                       "runtime": {"seed": 5}})
    assert notes["recorded"]["visibility_protocol"] == "dual_view_strict_holdout"
    assert "edge_removal_mode" in notes["unverifiable"]


# ------------------------- F: the feedback case uses the model's own semantics
def _unweighted_b6(num_nodes: int = 6, alpha: float = 0.0):
    model = build_model("b6", feature_dim=4, hidden_dim=8, num_layers=1, dropout=0.0,
                        fusion_dim=8, attention_heads=2)
    model.feedback.alpha = alpha
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    model.set_encoding_graphs({"A": edges, "B": edges}, {"A": None, "B": None},
                              num_nodes)
    return model


def test_feedback_report_uses_unit_default_weights_for_an_unweighted_graph():
    """``feedback_weights`` treats missing weights as 1, so ``before`` must be 1 too."""
    model = _unweighted_b6(alpha=0.0)
    x = torch.eye(6, 4)
    case = feedback_edge_table(model, x, "A", 6)
    assert case["edges"], "the case must contain the encoder edges"
    for row in case["edges"]:
        assert row["weight_before"] == pytest.approx(1.0)
        assert row["weight_after"] == pytest.approx(1.0)
        assert row["delta"] == pytest.approx(0.0)
    assert case["summary"]["num_unchanged"] == len(case["edges"])
    assert case["summary"]["num_up"] == 0 and case["summary"]["num_down"] == 0


def test_feedback_report_scores_on_the_same_adjacency_as_the_forward_pass():
    model = _unweighted_b6(alpha=0.2)
    x = torch.eye(6, 4)
    case = feedback_edge_table(model, x, "A", 6)
    edges = model.encoding_graphs()["A"]
    model.eval()
    with torch.no_grad():
        first = model.encoders["A"](x, model.encoding_adjacency("A"))
        expected = model.score_edges(first, edges, channel="A")
    reported = {(row["u"], row["v"]): row["score"] for row in case["edges"]}
    pairs = list(zip(edges[0].tolist(), edges[1].tolist()))
    assert len(reported) == len(pairs)
    for index, pair in enumerate(pairs):
        assert reported[pair] == pytest.approx(float(expected[index]))

