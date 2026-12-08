"""``selective_v3`` (2026-12-08): export gate + attention candidate bank.

The contract these tests protect is *bit-equivalence with ``source_specific_v2`` when
both switches are off*, plus the three properties that make the switches meaningful:

* the gate starts at exactly ``E_A + E_B`` (so enabling it cannot change a number);
* the gate receives gradient **only** from the export term (never from the channel
  losses), which is why the trainer has ``optim.export_loss_weight``;
* the bank's softmax really has four normalised candidates, while ``"two"`` mode keeps
  the Week 3 parameter set unchanged.

Nothing here reads real data or a GPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cofi_gene.config import (SELECTIVE_IMPLEMENTATION,  # noqa: E402
                              SOURCE_SPECIFIC_IMPLEMENTATION, load_config,
                              validate_config)
from cofi_gene.models import build_model  # noqa: E402
from cofi_gene.models.attention import CrossGraphAttention  # noqa: E402
from cofi_gene.models.export_gate import ViewSelectionReadout  # noqa: E402
from cofi_gene.models.gcn import normalized_adjacency  # noqa: E402
from cofi_gene.train import scheduled_lr, train_link_prediction  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FUSED = ("b4", "b5", "b6", "b7")
EDGES = {"A": torch.tensor([[0, 1, 2], [1, 2, 3]]),
         "B": torch.tensor([[3, 4], [4, 5]])}


def _graphs(num_nodes: int = 6) -> dict:
    """Two different graphs on the same node set (as in ``test_week3_models``)."""
    return {channel: normalized_adjacency(edges, None, num_nodes=num_nodes)
            for channel, edges in EDGES.items()}


def _build(name: str, implementation: str, feature_dim: int = 16, hidden_dim: int = 8,
           fusion_dim: int = 8, **kwargs):
    torch.manual_seed(0)
    model = build_model(name, feature_dim=feature_dim, hidden_dim=hidden_dim,
                        fusion_dim=fusion_dim, dropout=0.0,
                        implementation=implementation, **kwargs)
    if getattr(model, "uses_feedback", False):
        model.set_encoding_graphs(EDGES, None, 6)
    model.eval()
    return model


def _binary_loss(model, embeddings) -> torch.Tensor:
    pairs = torch.tensor([[0, 1], [1, 2]])
    return sum(torch.nn.functional.binary_cross_entropy_with_logits(
        model.score_edges(embeddings[channel], pairs, channel=channel),
        torch.ones(pairs.shape[1])) for channel in model.channels)


# --------------------------------------------------------- equivalence with v2
@pytest.mark.parametrize("name", FUSED)
def test_selective_v3_defaults_are_bit_identical_to_v2(name):
    """Both switches off must reproduce v2 exactly, including the state_dict."""
    v2 = _build(name, SOURCE_SPECIFIC_IMPLEMENTATION)
    v3 = _build(name, SELECTIVE_IMPLEMENTATION)
    assert set(v2.state_dict()) == set(v3.state_dict())
    v3.load_state_dict(v2.state_dict())      # strict: same keys, same shapes
    assert v3.has_export_gate is False
    assert v3.attention_candidates == "two"
    x = torch.randn(6, 16)
    adjacency = _graphs()
    with torch.no_grad():
        outputs_v2 = v2(x, adjacency)
        outputs_v3 = v3(x, adjacency)
        export_v2 = v2.encode(x, adjacency)
        export_v3 = v3.encode(x, adjacency)
    for channel in v2.channels:
        assert torch.equal(outputs_v2[channel], outputs_v3[channel])
    assert torch.equal(export_v2, export_v3)


def test_v3_export_gate_is_not_built_unless_asked():
    model = _build("b4", SELECTIVE_IMPLEMENTATION)
    assert model.export_gate is None
    assert not any(key.startswith("export_gate.") for key in model.state_dict())


# ------------------------------------------------------------- the export gate
def test_export_gate_starts_at_the_v2_sum():
    """A zero-initialised gate must return ``E_A + E_B`` (and weights of 1)."""
    v2 = _build("b4", SOURCE_SPECIFIC_IMPLEMENTATION)
    v3 = _build("b4", SELECTIVE_IMPLEMENTATION, export_gate=True)
    # Fill v3 with v2's weights, keeping the gate's zero initialisation.
    v3.load_state_dict({**v3.state_dict(), **v2.state_dict()})
    gate = v3.export_gate
    assert torch.count_nonzero(gate.gate.weight) == 0
    assert torch.count_nonzero(gate.gate.bias) == 0
    x = torch.randn(6, 16)
    adjacency = _graphs()
    with torch.no_grad():
        assert torch.equal(v3.encode(x, adjacency), v2.encode(x, adjacency))
        weights = v3.export_view_weights(x, adjacency)
        assert set(weights) == {"A", "B"}
        for tensor in weights.values():
            assert torch.equal(tensor, torch.ones_like(tensor))


def test_export_gate_can_express_a_single_view():
    """``s -> +1`` must turn the export into ``2 * E_A`` (per gene and per feature)."""
    torch.manual_seed(0)
    gate = ViewSelectionReadout(8, 8, ("A", "B"))
    sources = {"A": torch.randn(5, 8), "B": torch.randn(5, 8)}
    parts = {"A": torch.randn(5, 8), "B": torch.randn(5, 8)}
    _, neutral = gate(parts, sources)
    assert torch.allclose(neutral, parts["A"] + parts["B"])
    with torch.no_grad():
        gate.gate.bias.fill_(12.0)          # tanh(12) ~ 1
    assert torch.all(gate.relative_weight(sources) > 0.999)
    _, selected = gate(parts, sources)
    assert torch.allclose(selected, 2.0 * parts["A"], atol=1e-4)


def test_export_gate_gets_gradient_only_from_the_export_term():
    """The channel losses must not train the gate; the export term must."""
    model = build_model("b4", feature_dim=16, hidden_dim=8, fusion_dim=8, dropout=0.0,
                        implementation=SELECTIVE_IMPLEMENTATION, export_gate=True)
    model.train()
    x = torch.randn(6, 16)
    adjacency = _graphs()
    outputs, _export = model.forward_with_export(x, adjacency)
    _binary_loss(model, outputs).backward()
    for parameter in model.export_gate.parameters():
        assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
    model.zero_grad()
    _outputs, export = model.forward_with_export(x, adjacency)
    _binary_loss(model, {channel: export for channel in model.channels}).backward()
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
               for parameter in model.export_gate.parameters())


# ------------------------------------------------------- attention candidate bank
def test_attention_bank_widens_the_selection_space():
    torch.manual_seed(0)
    embeddings = {"A": torch.randn(7, 8), "B": torch.randn(7, 8)}
    two = CrossGraphAttention(8, ("A", "B"), num_heads=2, dropout=0.0)
    bank = CrossGraphAttention(8, ("A", "B"), num_heads=2, dropout=0.0,
                               candidate_mode="bank")
    assert two.candidate_names == ("A", "B")
    assert bank.candidate_names == ("A", "B", "mean", "diff")
    assert two.attention_weights(embeddings).shape == (7, 2, 2, 2)
    weights = bank.attention_weights(embeddings)
    assert weights.shape == (7, 2, 2, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(7, 2, 2), atol=1e-6)
    # The bank's only new parameters are the derived candidates' projections.
    assert set(bank.state_dict()) - set(two.state_dict()) == {
        "extra_key.mean.weight", "extra_key.mean.bias",
        "extra_key.diff.weight", "extra_key.diff.bias",
        "extra_value.mean.weight", "extra_value.mean.bias",
        "extra_value.diff.weight", "extra_value.diff.bias"}


def test_two_candidate_mode_builds_no_bank_and_no_extra_parameters():
    attention = CrossGraphAttention(8, ("A", "B"), num_heads=2)
    hidden = torch.randn(3, 2, 8)
    assert attention.candidate_stack(hidden) is hidden
    assert len(attention.extra_key) == 0 and len(attention.extra_value) == 0
    assert not any(key.startswith("extra_") for key in attention.state_dict())


def test_bank_mode_keeps_the_model_interface():
    model = build_model("b5", feature_dim=16, hidden_dim=8, fusion_dim=8, dropout=0.0,
                        implementation=SELECTIVE_IMPLEMENTATION,
                        attention_candidates="bank")
    model.train()
    x = torch.randn(6, 16)
    adjacency = _graphs()
    outputs = model(x, adjacency)
    assert all(embedding.shape == (6, 8) for embedding in outputs.values())
    assert model.encode(x, adjacency).shape == (6, 8)
    _binary_loss(model, outputs).backward()
    missing = [name for name, parameter in model.named_parameters()
               if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
    assert missing == []


# ------------------------------------------------------------- configuration
def _config(name: str, **model_overrides):
    config = load_config(REPO / "configs" / f"{name}.yaml")
    config["model"].update(model_overrides)
    return config


def test_switches_are_refused_outside_selective_v3():
    with pytest.raises(ValueError):
        validate_config(_config("b4", export_gate=True))
    with pytest.raises(ValueError):
        validate_config(_config("b5", attention_candidates="bank"))


def test_switches_are_accepted_under_selective_v3():
    config = _config("b5", implementation=SELECTIVE_IMPLEMENTATION,
                     export_gate=True, attention_candidates="bank",
                     attention_residual=True)
    validate_config(config)                                  # must not raise
    assert config["model"]["attention_candidates"] == "bank"


def test_bank_is_refused_on_the_gate_route():
    with pytest.raises(ValueError):
        validate_config(_config("b4", implementation=SELECTIVE_IMPLEMENTATION,
                                attention_candidates="bank"))


def test_selective_v3_is_refused_on_models_without_a_read_out():
    with pytest.raises(ValueError):
        validate_config(_config("b3", implementation=SELECTIVE_IMPLEMENTATION,
                                export_gate=True))


def test_v3_with_the_shipped_attention_key_off_is_refused():
    """``configs/b5.yaml``/``b6.yaml`` ship ``attention_residual: false``.

    v2/v3 need the own-view residual, so the shipped files have to be copied with
    that key dropped or flipped -- this is the trap the 12-06 server run hit, and it
    must stay a loud error rather than a silent semantic change.
    """
    with pytest.raises(ValueError):
        validate_config(_config("b5", implementation=SELECTIVE_IMPLEMENTATION))
    validate_config(_config("b5", implementation=SELECTIVE_IMPLEMENTATION,
                            attention_residual=None))


def test_budget_keys_are_validated():
    base = _config("b4")["optim"]
    with pytest.raises(ValueError):
        validate_config({**_config("b4"), "optim": {**base, "lr_schedule": "exp"}})
    with pytest.raises(ValueError):
        validate_config({**_config("b4"), "optim": {**base, "export_loss_weight": 0.1}})
    with pytest.raises(ValueError):
        validate_config({**_config("b4"), "optim": {**base, "record_budget": "yes"}})


def test_scheduled_lr():
    assert scheduled_lr(0.01, "none", 1, 200) == 0.01
    assert scheduled_lr(0.01, "none", 200, 200) == 0.01
    rates = [scheduled_lr(0.01, "cosine", epoch, 200) for epoch in range(1, 201)]
    assert rates[0] == pytest.approx(0.01)
    assert rates[-1] == pytest.approx(0.0, abs=1e-12)
    assert all(later <= earlier + 1e-12 for earlier, later in zip(rates, rates[1:]))
    with pytest.raises(ValueError):
        scheduled_lr(0.01, "exponential", 1, 10)


# ------------------------------------------------------------------- training
@pytest.mark.parametrize("record_budget", [False, True])
def test_budget_block_is_written_only_on_request(record_budget, processed_dataset,
                                                 tmp_path):
    config = load_config(REPO / "configs" / "b4.yaml", {
        "optim": {"epochs": 2, "eval_every": 1, "early_stop_patience": 2},
        "runtime": {"device": "cpu", "out_dir": str(tmp_path), "seed": 5},
    })
    if record_budget:
        config["optim"]["record_budget"] = True
    record = train_link_prediction(processed_dataset, config)
    if record_budget:
        assert record["budget"]["epochs_used"] == record["optimizer_steps"] >= 1
        assert record["budget"]["saturated"] == (record["best_epoch"]
                                                == record["budget"]["epochs"])
        assert record["budget"]["lr_schedule"] == "none"
        assert record["budget"]["export_loss_weight"] == 0.0
    else:
        # Historical key set: a run that did not opt in must not gain the block.
        assert "budget" not in record


def test_v3_training_matches_v2_end_to_end(processed_dataset, tmp_path):
    """Both switches off, same seed and budget: the two revisions must agree."""
    def run(implementation):
        config = load_config(REPO / "configs" / "b4.yaml", {
            "model": {"implementation": implementation},
            "optim": {"epochs": 2, "eval_every": 1, "early_stop_patience": 2},
            "runtime": {"device": "cpu", "out_dir": str(tmp_path), "seed": 11},
        })
        return train_link_prediction(processed_dataset, config)

    v2 = run(SOURCE_SPECIFIC_IMPLEMENTATION)
    v3 = run(SELECTIVE_IMPLEMENTATION)
    assert [entry["train_loss"] for entry in v2["history"]] == \
        [entry["train_loss"] for entry in v3["history"]]
    assert v2["test"] == v3["test"]
    assert "selective" not in v2["model"]


def test_selective_v3_export_gate_trains_and_records(processed_dataset, tmp_path):
    config = load_config(REPO / "configs" / "b4.yaml", {
        "model": {"implementation": SELECTIVE_IMPLEMENTATION, "export_gate": True},
        "optim": {"epochs": 2, "eval_every": 1, "early_stop_patience": 2,
                  "export_loss_weight": 0.1, "lr_schedule": "cosine"},
        "runtime": {"device": "cpu", "out_dir": str(tmp_path), "seed": 5},
    })
    record = train_link_prediction(processed_dataset, config)
    assert record["model"]["selective"] == {"export_gate": True,
                                            "attention_candidates": "two"}
    assert record["budget"]["lr_schedule"] == "cosine"
    assert record["budget"]["export_loss_weight"] == 0.1
    assert all("lr" in entry for entry in record["history"])
    payload = torch.load(tmp_path / record["run_name"] / "model.pt",
                        map_location="cpu", weights_only=False)
    gate = {key: value for key, value in payload["state_dict"].items()
            if key.startswith("export_gate.")}
    assert gate, "the export gate must be part of the checkpoint"
    assert any(torch.count_nonzero(value) > 0 for value in gate.values()), \
        "the auxiliary export loss must move the gate away from zero"


def test_v3_checkpoint_rebuilds_strictly(processed_dataset, tmp_path):
    """Frozen evaluation / downstream export must rebuild a v3 checkpoint exactly."""
    from cofi_gene.evaluate import build_model_from_checkpoint

    config = load_config(REPO / "configs" / "b6_v3.yaml", {
        "optim": {"epochs": 1, "eval_every": 1, "early_stop_patience": 1},
        "runtime": {"device": "cpu", "out_dir": str(tmp_path), "seed": 5},
    })
    record = train_link_prediction(processed_dataset, config)
    payload = torch.load(tmp_path / record["run_name"] / "model.pt",
                         map_location="cpu", weights_only=False)
    model, _run_config = build_model_from_checkpoint(
        payload, feature_dim=processed_dataset.num_features)
    assert model.implementation == SELECTIVE_IMPLEMENTATION
    assert model.has_export_gate is True
    assert model.attention_candidates == "bank"




