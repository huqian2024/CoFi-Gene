"""Upstream model registry for B0-B7 (Week 2 + Week 3 + Week 4 scope).

B0  raw features, no message passing, same edge head as every other model
B1  single graph A + 2-layer GCN
B2  single graph B + 2-layer GCN
B3  both graphs + per-channel GCN + concat projection
B4  both graphs + per-channel GCN + gated fusion              (Week 3)
B5  both graphs + per-channel GCN + cross-graph attention     (Week 3)
B6  B5 + one-step edge-weight feedback                        (Week 4)
B7  B4 + one-step edge-weight feedback                        (Week 4)

B6/B7 add *no* parameters: they re-use the B5/B4 encoders, per-channel edge heads
and fusion modules, and only insert one bounded edge-weight update plus a second
encoding pass (see :mod:`cofi_gene.models.feedback` and D-022). Models without
feedback keep the Week 2/3 code path bit-for-bit.

Week 5 (M5) adds one **control**, not a model: ``set_cross_view_permutation``
registers a fixed derangement that is applied to a single view's rows right
before fusion. Encoders, supervision and evaluation edges are untouched, so the
only thing that changes is the A/B gene pairing used by concat/gate/attention
(``AGENTS.md`` §6 experiment 3). The buffer is non-persistent, which keeps every
``state_dict`` -- and therefore every recorded run and checkpoint -- unchanged
unless the control is explicitly switched on.

Supervision stays graph-specific for the dual-graph fusion models: B4/B5 keep two
independent edge heads (one per channel, D-005) and their own per-channel BCE term.
B4 fuses to a single ``H``; B5 keeps two source-specific ``Z_A``/``Z_B`` that are
projected back to 128 dims and are also exposed through
:meth:`UpstreamModel.fusion_representations` for analysis.

Two implementation revisions exist (``model.implementation``):

``legacy`` (default, every run before 2026-12-05)
    ``forward`` returns one shared tensor under both channel keys, so with the
    parameter-free dot head the A and B scoring functions are literally identical.
    B6/B7 reweight each graph from its *first-pass* GCN output, i.e. before fusion.

``source_specific_v2``
    B4-B7 read each source out separately (:class:`SourceReadout`), so the A loss
    consumes ``E_A`` and the B loss consumes ``E_B``, and ``encode()`` returns
    ``E_A + E_B`` (the concat projection, in the original gene order). B6/B7 run
    **fusion -> feedback -> second encoding -> fusion again**, so the reweighting
    sees the cross-view representation. Everything else (encoders, heads, budget)
    is shared, and the two revisions are separate checkpoint semantics: a state
    dict of one is never silently reinterpreted as the other.

``selective_v3`` (default off, 2026-12-08)
    ``source_specific_v2`` plus two *optional, individually switchable* extensions
    that target the two findings of the midterm report (``docs/STATUS.md``):

    * ``model.export_gate: true`` -- the downstream export is no longer the fixed
      sum ``E_A + E_B`` but :class:`ViewSelectionReadout`'s per-gene signed weight
      ``(1 + s) E_A + (1 - s) E_B``. The gate is zero-initialised, so an untrained
      gate returns **exactly** the v2 sum; the trainer's optional
      ``optim.export_loss_weight`` is what gives it a gradient.
    * ``model.attention_candidates: bank`` -- B5/B6 attend over four candidates
      (own, cross, view-mean, view-contrast) instead of two, which widens the
      softmax's selection space instead of its width.

    With both switches at their defaults (``export_gate: false``,
    ``attention_candidates: two``) the revision is *bit-identical* to
    ``source_specific_v2``: same modules, same keys, same arithmetic. The switches
    are refused under ``legacy``/``source_specific_v2`` rather than being silently
    ignored.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import (CHANNEL_SETS, MODEL_IMPLEMENTATIONS, SELECTIVE_IMPLEMENTATION,
                      SOURCE_IMPLEMENTATION_MODELS, SOURCE_IMPLEMENTATIONS,
                      SOURCE_SPECIFIC_IMPLEMENTATION)
from .attention import CANDIDATE_MODES, CrossGraphAttention
from .export_gate import ViewSelectionReadout
from .feedback import (DEFAULT_ALPHA, DEFAULT_MARGIN, EdgeWeightFeedback,
                       feedback_weights, validate_encoder_graph)
from .fusion import ConcatFusion, GatedFusion, SourceReadout
from .gcn import GCNEncoder, normalized_adjacency
from .heads import build_edge_head, decode_pairs

__all__ = ["UpstreamModel", "build_model", "IMPLEMENTED_MODELS", "PLANNED_MODELS",
           "FEEDBACK_MODELS", "BASE_MODEL_OF", "CROSS_VIEW_MODELS",
           "MODEL_IMPLEMENTATIONS", "SOURCE_SPECIFIC_IMPLEMENTATION",
           "SELECTIVE_IMPLEMENTATION", "SOURCE_IMPLEMENTATIONS", "CANDIDATE_MODES",
           "ViewSelectionReadout"]

IMPLEMENTED_MODELS = ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")
#: Nothing is refused any more; kept so callers/tests can still ask the registry.
PLANNED_MODELS: tuple[str, ...] = ()

#: Models that must keep one *independent* edge head per channel (Week 3 Part 7.1).
#: B0-B3 keep the single Week 2 head so their behaviour is untouched.
PER_CHANNEL_HEAD_MODELS = ("b4", "b5", "b6", "b7")

#: Models whose fusion keeps two distinguishable per-source representations, so
#: that ``fusion_representations`` is meaningful (B4 outputs a single fused H).
SOURCE_SPECIFIC_MODELS = ("b5", "b6")

#: Week 4: one-step edge-weight feedback. These reuse their base model exactly.
FEEDBACK_MODELS = ("b6", "b7")
BASE_MODEL_OF = {"b6": "b5", "b7": "b4"}

#: Week 5 (M5) control: the only models with a real cross-view interaction, i.e.
#: where shuffling the A/B gene correspondence is a meaningful experiment.
#: B0 has no fusion and B1/B2 have a single view, so the control is refused there.
CROSS_VIEW_MODELS = ("b3", "b4", "b5", "b6", "b7")

_FUSION_KIND = {"b0": "none", "b1": "none", "b2": "none", "b3": "concat",
                "b4": "gate", "b5": "attention",
                "b6": "attention", "b7": "gate"}


def _check_derangement(perm: torch.Tensor, channel: str) -> None:
    """Reject anything that is not a fixed-point-free permutation of ``0..N-1``."""
    nodes = int(perm.numel())
    if nodes < 2:
        raise ValueError("cross-view permutation needs at least two genes, "
                         f"got {nodes}")
    expected = torch.arange(nodes, dtype=perm.dtype, device=perm.device)
    if not torch.equal(perm.sort().values, expected):
        raise ValueError(f"cross-view permutation for channel {channel!r} is not a "
                         "permutation of 0..N-1")
    if bool((perm == expected).any()):
        raise ValueError("cross-view permutation must have no fixed point "
                         "(the identity map would be a silent no-op)")


class UpstreamModel(nn.Module):
    """Encodes nodes per channel and exposes one or two edge-scoring heads."""

    def __init__(self, name: str, feature_dim: int, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.2,
                 fusion_dim: int = 128, edge_head: str = "dot",
                 attention_heads: int = 4, attention_dropout: float | None = None,
                 attention_residual: bool = False,
                 feedback_alpha: float = DEFAULT_ALPHA,
                 feedback_margin: float = DEFAULT_MARGIN,
                 implementation: str = "legacy",
                 export_gate: bool = False,
                 attention_candidates: str = "two") -> None:
        super().__init__()
        if name not in IMPLEMENTED_MODELS:
            raise NotImplementedError(
                f"model {name!r} is not implemented; implemented: {IMPLEMENTED_MODELS}")
        if implementation not in MODEL_IMPLEMENTATIONS:
            raise ValueError(f"implementation must be one of {MODEL_IMPLEMENTATIONS}, "
                             f"got {implementation!r}")
        # Both source-specific revisions share the split read-out; only
        # ``selective_v3`` may switch the two new extensions on.
        self.source_specific = implementation in SOURCE_IMPLEMENTATIONS
        self.selective = implementation == SELECTIVE_IMPLEMENTATION
        if self.source_specific and name not in SOURCE_IMPLEMENTATION_MODELS:
            raise ValueError(f"implementation={implementation!r} applies to "
                             f"{SOURCE_IMPLEMENTATION_MODELS} only, got {name!r}")
        if attention_candidates not in CANDIDATE_MODES:
            raise ValueError(f"attention_candidates must be one of {CANDIDATE_MODES}, "
                             f"got {attention_candidates!r}")
        # An extension that is silently ignored is worse than one that is refused:
        # both switches belong to ``selective_v3`` only.
        if not self.selective and (export_gate or attention_candidates != "two"):
            raise ValueError(
                "model.export_gate / model.attention_candidates require "
                f"model.implementation={SELECTIVE_IMPLEMENTATION!r}; got "
                f"implementation={implementation!r}, export_gate={export_gate}, "
                f"attention_candidates={attention_candidates!r}")
        self.export_gate_enabled = bool(export_gate)
        self.attention_candidates = attention_candidates
        self.name = name
        self.implementation = implementation
        # B6/B7 are B5/B4 plus a feedback step; everything else about them is shared.
        self.base_name = BASE_MODEL_OF.get(name, name)
        self.channels = tuple(CHANNEL_SETS[name])
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.fusion_kind = _FUSION_KIND[name]
        self.output_projection = None
        self.input_projection = None
        #: ``[N, hidden] -> [N, fusion_dim]`` split read-out (v2/v3 B4-B7 only).
        self.readout = None
        #: ``selective_v3`` only: per-gene view selection on the exported vector.
        self.export_gate = None

        if name == "b0":
            self.input_projection = (nn.Identity() if feature_dim == fusion_dim
                                     else nn.Linear(feature_dim, fusion_dim))
            self.output_dim = fusion_dim
        else:
            self.encoders = nn.ModuleDict({
                channel: GCNEncoder(feature_dim, hidden_dim, num_layers, dropout,
                                    out_dim=hidden_dim)
                for channel in self.channels})
            self.output_dim = hidden_dim
            if self.base_name == "b3":
                self.fusion = ConcatFusion(hidden_dim, len(self.channels), fusion_dim)
                self.output_dim = fusion_dim
            elif self.base_name == "b4":
                # Feature-wise gate. Legacy: one fused H, already [N, fusion_dim]-wide
                # because hidden_dim == fusion_dim (both 128) and no extra projection.
                # v2/v3: Z_A = H_A + M, Z_B = H_B + M, then the split read-out.
                self.fusion = GatedFusion(hidden_dim, num_sources=len(self.channels))
                if self.source_specific:
                    self.readout = SourceReadout(hidden_dim, self.channels, fusion_dim)
                    self.output_dim = fusion_dim
                else:
                    self.output_dim = hidden_dim
            elif self.base_name == "b5":
                # v2/v3 explicitly enable the attention residual so Z_A/Z_B each keep
                # their own-view representation (required by the split read-out).
                residual = True if self.source_specific else bool(attention_residual)
                self.fusion = CrossGraphAttention(
                    hidden_dim, self.channels, num_heads=attention_heads,
                    dropout=dropout if attention_dropout is None else attention_dropout,
                    residual=residual, candidate_mode=attention_candidates)
                # Z_A / Z_B -> [Z_A ; Z_B] (2d) -> 128 (AGENTS.md 4.2).
                if self.source_specific:
                    self.readout = SourceReadout(hidden_dim, self.channels, fusion_dim)
                else:
                    self.output_projection = ConcatFusion(hidden_dim,
                                                          len(self.channels), fusion_dim)
                self.output_dim = fusion_dim
            if self.readout is not None and self.export_gate_enabled:
                # Reads the fused per-source vectors, writes the same width as the
                # read-out parts, so the export stays a single [N, fusion_dim] vector.
                self.export_gate = ViewSelectionReadout(hidden_dim, self.output_dim,
                                                        self.channels)
        # The edge head always decodes the *final* [N, output_dim] embedding, so
        # no model carries an untrained projection between embedding and decoder.
        self.head_dim = self.output_dim

        self.head = build_edge_head(edge_head, self.head_dim)
        # None for B0-B3 (one head shared by every channel, as in Week 2).
        self.channel_heads = None
        if name in PER_CHANNEL_HEAD_MODELS:
            self.channel_heads = nn.ModuleDict({
                channel: build_edge_head(edge_head, self.head_dim)
                for channel in self.channels})

        # Week 4: only B6/B7 re-encode after one bounded edge-weight update.
        self.feedback = (EdgeWeightFeedback(feedback_alpha, feedback_margin)
                         if name in FEEDBACK_MODELS else None)

        # Week 5 (M5): misalignment control for the cross-view interaction.
        # ``cross_view_channel`` is the view whose rows get permuted (the second
        # channel = "B" for the two-view models); ``cross_view_perm`` stays None
        # unless the trainer registers a derangement. Non-persistent buffer keeps
        # state_dict/checkpoints byte-identical for every existing run.
        self.cross_view_channel = (self.channels[-1]
                                   if name in CROSS_VIEW_MODELS else None)
        self.register_buffer("cross_view_perm", None, persistent=False)
        self._encoder_graphs: dict[str, torch.Tensor] | None = None
        self._encoder_weights: dict[str, torch.Tensor] | None = None
        self._base_adjacency: dict[str, torch.Tensor] | None = None
        self._num_graph_nodes: int | None = None

    @property
    def uses_feedback(self) -> bool:
        """True for B6/B7 (they need :meth:`set_encoding_graphs` before forward)."""
        return self.feedback is not None

    def set_encoding_graphs(self, edges: dict[str, torch.Tensor],
                            weights: dict[str, torch.Tensor] | None,
                            num_nodes: int) -> None:
        """Hand the model the **masked training** graphs it is allowed to encode.

        ``edges`` must be each channel's ``encode_edges`` (the training subset),
        never the supervision positives and never validation/test pairs. The
        caller owns that separation; this method re-checks the canonical form
        (undirected, deduplicated, no self-loops, in range) so a wrong tensor
        fails loudly instead of silently leaking.

        Call after ``model.to(device)``: the cached first-pass adjacency is built
        from these tensors and is not moved again.
        """
        if self.feedback is None:
            raise RuntimeError(
                f"model {self.name!r} has no feedback step; "
                f"only {FEEDBACK_MODELS} accept an encoding graph")
        if set(edges) != set(self.channels):
            raise ValueError(f"expected encoder graphs for channels {self.channels}, "
                             f"got {tuple(sorted(edges))}")
        num_nodes = int(num_nodes)
        graphs, scaled, base = {}, {}, {}
        for channel in self.channels:
            edge_index = validate_encoder_graph(edges[channel], num_nodes)
            weight = None
            if weights is not None and weights.get(channel) is not None:
                weight = torch.as_tensor(weights[channel]).reshape(-1).to(
                    device=edge_index.device, dtype=torch.float32)
                if weight.numel() != edge_index.shape[1]:
                    raise ValueError(f"channel {channel}: {weight.numel()} weights for "
                                     f"{edge_index.shape[1]} encoder edges")
            graphs[channel] = edge_index
            scaled[channel] = weight
            base[channel] = normalized_adjacency(edge_index, weight, num_nodes)
        self._encoder_graphs = graphs
        self._encoder_weights = scaled
        self._base_adjacency = base
        self._num_graph_nodes = num_nodes

    def encoding_graphs(self) -> dict[str, torch.Tensor]:
        """Read-only view of the tensors registered by :meth:`set_encoding_graphs`."""
        if self._encoder_graphs is None:
            raise RuntimeError("no encoding graph registered; call "
                               "set_encoding_graphs() first")
        return self._encoder_graphs

    def encoding_weights(self) -> dict[str, torch.Tensor | None]:
        """Edge weights that go with :meth:`encoding_graphs` (``None`` = unweighted).

        Exposed for Week 7 reporting: the feedback case must state the weight
        *before* and *after* the update, and rebuilding those numbers from a
        private attribute would make the figure untrustworthy.
        """
        if self._encoder_graphs is None:
            raise RuntimeError("no encoding graph registered; call "
                               "set_encoding_graphs() first")
        return self._encoder_weights or {}

    def encoding_adjacency(self, channel: str) -> torch.Tensor:
        """Normalised adjacency of the masked training graph for one channel.

        This is the *exact* tensor ``_feedback_pass`` encodes with, so a feedback
        report that scores edges here reproduces the training-time input instead of
        rebuilding a look-alike matrix (ticket F).
        """
        if self._base_adjacency is None:
            raise RuntimeError("no encoding graph registered; call "
                               "set_encoding_graphs() first")
        return self._base_adjacency[channel]

    # ------------------------------------- Week 5 (M5) cross-view control
    @property
    def cross_view_permutation(self):
        """Registered derangement of the permuted view, or ``None``."""
        return self.cross_view_perm

    def set_cross_view_permutation(self, permutation, channel: str | None = None) -> None:
        """Misalign one view's gene order for the Week 5 control (experiment 3).

        ``permutation[i] = j`` means gene ``i``'s cross-view tokens come from gene
        ``j`` of the permuted view. Only the pairing consumed by concat/gate/
        attention changes; both encoders keep their own graphs, and supervision
        plus the evaluation edges are untouched. A derangement is required because
        the identity map would be a silent no-op instead of a control.
        """
        if self.fusion_kind == "none":
            raise RuntimeError(f"model {self.name!r} has no cross-view fusion to "
                               f"misalign; only {CROSS_VIEW_MODELS} support it")
        target = self.cross_view_channel if channel is None else channel
        if target not in self.channels:
            raise ValueError(f"channel {target!r} is not used by model {self.name!r}; "
                             f"available: {self.channels}")
        perm = torch.as_tensor(permutation, dtype=torch.long).reshape(-1)
        _check_derangement(perm, target)
        self.cross_view_channel = target
        self.cross_view_perm = perm

    def clear_cross_view_permutation(self) -> None:
        """Restore the correct A/B gene pairing (the default protocol)."""
        self.cross_view_perm = None

    def _misalign(self, per_channel: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Permute the registered view's rows before fusion (no-op by default)."""
        perm = self.cross_view_perm
        if perm is None:
            return per_channel
        channel = self.cross_view_channel
        tensor = per_channel[channel]
        if tensor.shape[0] != perm.numel():
            raise ValueError(f"cross-view permutation has {perm.numel()} entries but "
                             f"channel {channel!r} has {tensor.shape[0]} nodes")
        misaligned = dict(per_channel)
        misaligned[channel] = tensor.index_select(0, perm.to(tensor.device))
        return misaligned


    # ------------------------------------------------------------- encoding
    def forward(self, x: torch.Tensor,
                adjacencies: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return ``channel -> final embedding`` used by *that* channel's edge loss.

        Contract (both revisions):

        * each channel key carries the tensor that channel's BCE scores, in the
          dataset's original gene order;
        * every tensor is the output of a trained module, so the decoder never reads
          an untrained intermediate.

        ``legacy``: B4-B7 return one shared vector under both keys (only the edge
        heads differ). ``source_specific_v2``: B4-B7 return ``E_A`` and ``E_B`` from
        :class:`~cofi_gene.models.fusion.SourceReadout`, whose two weight blocks are
        each trained by "their own" channel loss.

        B6/B7 run one feedback step first: ``legacy`` reweights from the first GCN
        pass, ``source_specific_v2`` fuses first and reweights from ``E_A^1``/``E_B^1``
        (see :meth:`_feedback_pass_sources`).
        """
        outputs, _export = self._run(x, adjacencies)
        return outputs

    def _run(self, x: torch.Tensor, adjacencies: dict[str, torch.Tensor]):
        """``(per-channel scoring tensors, downstream export or None)`` in one pass.

        Encoder / fusion / feedback work happens **once** here; ``forward`` and
        :meth:`encode` both read this result, so asking for the channel outputs and
        the export vector never re-runs an encoder or re-samples dropout.
        """
        if self.name == "b0":
            embedding = self.input_projection(x)
            return {channel: embedding for channel in self.channels}, None
        if self.source_specific:
            per_channel = (self._feedback_pass_sources(x) if self.feedback is not None
                           else self._encode(x, adjacencies))
            return self._readout(self._fusion_sources(per_channel))
        if self.feedback is not None:
            return self._fuse(self._feedback_pass(x)), None
        return self._fuse(self._encode(x, adjacencies)), None

    def _encode(self, x: torch.Tensor,
                adjacencies: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """One independent GCN pass per channel on the given adjacency."""
        per_channel = {}
        for channel in self.channels:
            if channel not in adjacencies:
                raise KeyError(f"model {self.name} needs adjacency for channel {channel!r}")
            per_channel[channel] = self.encoders[channel](x, adjacencies[channel])
        return per_channel

    def _fuse(self, per_channel: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply this model's fusion kind; B6/B7 inherit B5/B4 respectively."""
        per_channel = self._misalign(per_channel)
        kind = self.fusion_kind
        if kind == "concat":
            fused = self.fusion([per_channel[channel] for channel in self.channels])
            return {channel: fused for channel in self.channels}
        if kind == "gate":
            # GatedFusion already returns the single [N, hidden_dim] fused vector.
            return self.fusion(per_channel)
        if kind == "attention":
            sources = self.fusion(per_channel)          # Z_A, Z_B  [N, hidden_dim]
            fused = self.output_projection([sources[channel] for channel in self.channels])
            return {channel: fused for channel in self.channels}
        return per_channel

    # --------------------------------------- v2: per-source fusion + read-out
    def _restore_source_rows(self, sources: dict[str, torch.Tensor]
                             ) -> dict[str, torch.Tensor]:
        """Undo the Week 5 misalignment for the permuted view's own rows.

        ``_misalign`` feeds row ``i`` of the permuted view from gene ``perm[i]``, so
        its fused output at row ``i`` belongs to gene ``perm[i]``. Scoring that
        channel's *original* edge index -- and building a downstream vector in the
        original gene order -- needs the inverse permutation, applied exactly once:
        the encoders were never permuted, and edges, labels and supervision sets are
        untouched.
        """
        perm = self.cross_view_perm
        if perm is None:
            return sources
        channel = self.cross_view_channel
        tensor = sources[channel]
        perm = perm.to(tensor.device)
        if tensor.shape[0] != perm.numel():
            raise ValueError(f"cross-view permutation has {perm.numel()} entries but "
                             f"channel {channel!r} has {tensor.shape[0]} nodes")
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
        restored = dict(sources)
        restored[channel] = tensor.index_select(0, inverse)
        return restored

    def _fusion_sources(self, per_channel: dict[str, torch.Tensor]
                        ) -> dict[str, torch.Tensor]:
        """Source-specific ``Z_A``/``Z_B`` of the **last** fusion of this pass."""
        if not self.source_specific:
            raise RuntimeError(f"model {self.name!r} keeps no per-source "
                               "representations (implementation is legacy)")
        misaligned = self._misalign(per_channel)
        if self.fusion_kind == "gate":
            sources = self.fusion.source_representations(misaligned)
        elif self.fusion_kind == "attention":
            sources = self.fusion(misaligned)
        else:                                   # pragma: no cover - constructor guard
            raise RuntimeError(f"model {self.name!r} has no source-specific fusion")
        return self._restore_source_rows(sources)

    def _readout(self, sources: dict[str, torch.Tensor]):
        """``({channel: E_channel}, E_export)`` from the split read-out.

        ``selective_v3`` with ``model.export_gate`` replaces only the exported
        vector; the per-channel parts (what each channel's BCE scores) are returned
        unchanged, so the gate cannot change the supervision.
        """
        if self.readout is None:                # pragma: no cover - constructor guard
            raise RuntimeError(f"model {self.name!r} has no source read-out")
        parts, export = self.readout(sources)
        if self.export_gate is not None:
            parts, export = self.export_gate(parts, sources)
        return parts, export

    @property
    def has_export_gate(self) -> bool:
        """True when the export is a learned per-gene view selection (v3 only)."""
        return self.export_gate is not None

    def forward_with_export(self, x: torch.Tensor,
                            adjacencies: dict[str, torch.Tensor]):
        """``(channel -> scoring tensor, export vector or None)`` in **one** pass.

        Same arithmetic as :meth:`forward` -- both call :meth:`_run` -- but it also
        returns the vector :meth:`encode` would hand downstream, so the trainer can
        put the export into the loss without a second encoder run or a second
        dropout draw (the D-021 "untrained projection" failure mode).
        """
        return self._run(x, adjacencies)

    def export_view_weights(self, x: torch.Tensor,
                            adjacencies: dict[str, torch.Tensor]
                            ) -> dict[str, torch.Tensor] | None:
        """``{channel: 1 +/- s}`` of the export gate (``None`` without the gate).

        Inspection only: this re-runs the encoding, exactly like
        :meth:`fusion_representations`, and is never part of the training graph.
        """
        if self.export_gate is None:
            return None
        if self.feedback is not None:
            sources = self._fusion_sources(self._feedback_pass_sources(x))
        else:
            sources = self._fusion_sources(self._encode(x, adjacencies))
        return self.export_gate.view_weights(sources)

    def _first_round(self, x: torch.Tensor):
        """The vector each channel head scores *before* the weight update.

        Shared by the training forward pass and the Week 7 case export so the two
        cannot drift: ``legacy`` scores ``H_c^(1)`` (the first GCN pass), ``v2``
        scores ``E_c^(1)`` (the read-out of the fused first round). Only the graphs
        registered through :meth:`set_encoding_graphs` are read here.
        """
        if self._base_adjacency is None or self._encoder_graphs is None \
                or self._num_graph_nodes is None:
            raise RuntimeError(
                f"model {self.name!r} needs feedback: call set_encoding_graphs("
                "encode_edges, encode_weights, num_nodes) before forward()")
        first = self._encode(x, self._base_adjacency)
        if not self.source_specific:
            return first, None
        sources = self._fusion_sources(first)
        vectors, _export = self._readout(sources)
        return vectors, sources

    def _feedback_pass(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """B6/B7: encode -> score training edges -> reweight -> encode again.

        Both passes share the same encoders (no new parameters). The weight update
        is detached (see :mod:`cofi_gene.models.feedback`), so gradients only flow
        through the second encoding and the scoring head, never through the
        structure edit. Only the graphs registered via
        :meth:`set_encoding_graphs` -- i.e. each channel's masked training graph --
        are ever read here.

        The reweighting scores ``H_c^(1)``, i.e. each view's own first GCN pass.
        ``source_specific_v2`` uses :meth:`_feedback_pass_sources` instead, where the
        score comes from the cross-view representation.
        """
        vectors, _sources = self._first_round(x)
        second = {}
        for channel in self.channels:
            _, adjacency = self.feedback(
                vectors[channel], self._encoder_graphs[channel],
                (None if self._encoder_weights is None
                 else self._encoder_weights.get(channel)),
                self.head_for(channel), self._num_graph_nodes)
            second[channel] = self.encoders[channel](x, adjacency)
        return second

    def _feedback_pass_sources(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """B6/B7 (v2 order): fuse -> score ``E_c^(1)`` -> reweight -> encode again.

        The study question is "can the information a view received from the other
        view guide *its own* edge weights?", so the score must be taken **after**
        fusion: ``A`` still only ever adjusts ``A``'s registered ``encode_edges``
        (with ``A``'s head), but the representation it is scored on already contains
        ``B``. The second encoding uses the same GCN module and the same fusion.

        ``alpha == 0`` short-circuits **before** any extra encoding or dropout draw
        and returns the first-pass encodings, so the caller's single fusion makes
        B6(v2) bit-identical to B5(v2) (and B7(v2) to B4(v2)) on the same effective
        base adjacency.
        """
        if self.feedback is None:               # pragma: no cover - guarded upstream
            raise RuntimeError(f"model {self.name!r} has no feedback step")
        if self._base_adjacency is None or self._encoder_graphs is None \
                or self._num_graph_nodes is None:
            raise RuntimeError(
                f"model {self.name!r} needs feedback: call set_encoding_graphs("
                "encode_edges, encode_weights, num_nodes) before forward()")
        if float(self.feedback.alpha) == 0.0:
            return self._encode(x, self._base_adjacency)
        vectors, _sources = self._first_round(x)
        second = {}
        for channel in self.channels:
            _, adjacency = self.feedback(
                vectors[channel], self._encoder_graphs[channel],
                (None if self._encoder_weights is None
                 else self._encoder_weights.get(channel)),
                self.head_for(channel), self._num_graph_nodes)
            second[channel] = self.encoders[channel](x, adjacency)
        return second

    def fusion_representations(self, x: torch.Tensor,
                               adjacencies: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Source-specific ``{channel: [N, hidden_dim]}`` representations.

        Which stage/round is returned is fixed here rather than left implicit:

        * ``source_specific_v2``: the **final** fusion of the pass that produces the
          scoring tensors -- for B6/B7 that is the *second* round (after the weight
          update and re-encoding); the first round is never silently returned. Rows
          are in the original gene order (the misalignment is undone).
        * ``legacy``: the single fusion of B5/B6's first (and only) encoding pass;
          B3/B4/B7 keep no per-source representation and raise.

        Inspection only: the trainer scores the projected read-out, and this call is
        not part of the training graph.
        """
        if not self.source_specific:
            if self.name not in SOURCE_SPECIFIC_MODELS:
                raise NotImplementedError(
                    f"model {self.name!r} keeps no per-source representations "
                    f"(only {SOURCE_SPECIFIC_MODELS} do; enable "
                    f"model.implementation={SOURCE_SPECIFIC_IMPLEMENTATION!r} for "
                    f"B4-B7)")
            missing = [channel for channel in self.channels if channel not in adjacencies]
            if missing:
                raise KeyError(f"model {self.name} needs adjacency for channel(s) {missing}")
            per_channel = {channel: self.encoders[channel](x, adjacencies[channel])
                           for channel in self.channels}
            return self.fusion(self._misalign(per_channel))
        if self.feedback is not None:
            return self._fusion_sources(self._feedback_pass_sources(x))
        return self._fusion_sources(self._encode(x, adjacencies))

    def encode(self, x: torch.Tensor, adjacencies: dict[str, torch.Tensor]) -> torch.Tensor:
        """The single ``[N, output_dim]`` embedding handed to the downstream MLP.

        ``legacy``: the shared fused vector (``outputs[self.channels[0]]``).
        ``source_specific_v2``: ``E_export = E_A + E_B``, i.e. the concat projection
        of ``[Z_A ; Z_B]`` with one trained weight block per source, in the original
        gene order. It is produced by the *same* pass as :meth:`forward` (no second
        encoder run, no second dropout draw).
        """
        outputs, export = self._run(x, adjacencies)
        if export is not None:
            return export
        # Legacy models (and the single-view B1/B2) return one shared vector.
        return outputs[self.channels[0]]

    # -------------------------------------------------------------- scoring
    def head_for(self, channel: str | None = None) -> nn.Module:
        """Per-channel head for B4/B5, otherwise the single shared head."""
        if channel is not None and self.channel_heads is not None:
            try:
                return self.channel_heads[channel]
            except KeyError as exc:
                raise KeyError(f"model {self.name} has no channel head for {channel!r}; "
                               f"available: {tuple(self.channel_heads)}") from exc
        return self.head

    def score_edges(self, embeddings: torch.Tensor, edge_index: torch.Tensor,
                    channel: str | None = None) -> torch.Tensor:
        return decode_pairs(self.head_for(channel), embeddings, edge_index)

    def feedback_edge_state(self, x: torch.Tensor, channel: str) -> dict:
        """Exact first-round tensors of one feedback step (B6/B7 case export).

        Returns what the forward pass consumes for ``channel``: the vector the
        channel head scored (``legacy: H_c^(1)``, ``v2: E_c^(1)``), the raw logits on
        the *registered* encoder edges, the weight vector before and after
        :func:`cofi_gene.models.feedback.feedback_weights`, the resulting normalised
        adjacency, and the source representation the score was taken from.

        Training and the Week 7 case export both go through
        :meth:`_first_round`, so a report cannot describe a look-alike formula. Runs
        under ``no_grad`` and reads nothing but the masked training graphs; the
        caller still owns the ``eval()``/``train()`` mode (dropout draws happen in
        the encoders).
        """
        if self.feedback is None:
            raise RuntimeError(f"model {self.name!r} has no feedback step")
        if channel not in self.channels:
            raise ValueError(f"channel {channel!r} is not used by model {self.name!r}; "
                             f"available: {self.channels}")
        edges = self.encoding_graphs()[channel]
        weight = (self.encoding_weights() or {}).get(channel)
        with torch.no_grad():
            vectors, sources = self._first_round(x)
            scores = self.score_edges(vectors[channel], edges, channel=channel)
            updated = feedback_weights(weight, scores, self.feedback.alpha,
                                       self.feedback.margin)
            if weight is None:
                before = torch.ones_like(updated)
            else:
                before = torch.as_tensor(weight).reshape(-1).to(
                    device=updated.device, dtype=updated.dtype)
            adjacency = normalized_adjacency(edges, updated, self._num_graph_nodes)
        return {
            "channel": channel,
            "model": self.name,
            "implementation": self.implementation,
            "alpha": float(self.feedback.alpha),
            "margin": float(self.feedback.margin),
            "edge_index": edges,
            "scores": scores,
            "weights_before": before,
            "weights_after": updated,
            "adjacency": adjacency,
            "source_representation": (None if sources is None else sources[channel]),
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())



def build_model(name: str, feature_dim: int, **kwargs) -> UpstreamModel:
    """Factory used by the trainer and by the tests."""
    return UpstreamModel(name=name, feature_dim=feature_dim, **kwargs)


def build_adjacencies(encode_edges: dict[str, torch.Tensor],
                      encode_weights: dict[str, torch.Tensor] | None,
                      num_nodes: int) -> dict[str, torch.Tensor]:
    """Normalised sparse adjacency per channel, built once per run."""
    adjacencies = {}
    for channel, edges in encode_edges.items():
        weights = None if encode_weights is None else encode_weights.get(channel)
        adjacencies[channel] = normalized_adjacency(edges, weights, num_nodes)
    return adjacencies
