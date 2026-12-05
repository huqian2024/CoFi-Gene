"""Cross-view fusion modules.

M2 (Week 2) needs the concatenation baseline (B3). M3 (Week 3) adds the gated
fusion baseline (B4). The source-aware attention (B5) lives in
:mod:`cofi_gene.models.attention` because it is a larger module; B6/B7 (Week 4)
re-use B5/B4 plus :mod:`cofi_gene.models.feedback`, without touching these maths.

B3 replaces both channel embeddings with one shared vector; B4 does the same but
learns the mixing weight, and B5 keeps two source-specific vectors that the model
projects back to 128 dims. In every case the model scores the *final* embedding
with one edge head per channel (see `cofi_gene.models.UpstreamModel`).

``model.implementation: source_specific_v2`` changes *how* B4-B7 hand a vector to
each channel head, without changing the fusion mathematics:

* :meth:`GatedFusion.source_representations` keeps the same gate ``g`` but returns
  ``Z_A = H_A + M`` and ``Z_B = H_B + M`` instead of one shared ``M``;
* :class:`SourceReadout` splits the concat projection into one weight block per
  source, so each channel's BCE supervises its own half and the downstream export
  ``E_A + E_B`` is exactly the concat projection of ``[Z_A ; Z_B]``.

The legacy (default) path of every class below is untouched, so old configs,
run names and checkpoints keep their recorded semantics.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ConcatFusion", "GatedFusion", "SourceReadout"]


class ConcatFusion(nn.Module):
    """B3: concatenate the per-channel embeddings, then project back to ``out_dim``.

    Keeping the output width equal to a single encoder's width is what makes
    B3/B4/B5 comparable at the same downstream cost.
    """

    def __init__(self, in_dim: int, num_sources: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        if num_sources < 1:
            raise ValueError("num_sources must be >= 1")
        self.in_dim = in_dim
        self.num_sources = num_sources
        self.out_dim = out_dim
        self.projection = nn.Linear(in_dim * num_sources, out_dim, bias=bias)

    def forward(self, embeddings) -> torch.Tensor:
        if len(embeddings) != self.num_sources:
            raise ValueError(f"expected {self.num_sources} embeddings, got {len(embeddings)}")
        return self.projection(torch.cat(list(embeddings), dim=-1))


class GatedFusion(nn.Module):
    """B4: feature-wise gate between exactly two evidence channels.

    Approved Week 3 design (``docs/WEEK3_IMPLEMENTATION_REPORT.md`` §5)::

        H_cat = [H_A ; H_B]                  # [N, 2d]
        g     = sigmoid(Linear(H_cat))       # [N, d]  - one value per gene AND feature
        H     = g * H_A + (1 - g) * H_B      # [N, d]

    Deliberately the smallest possible gating network: a single ``Linear(2d -> d)``
    plus ``Sigmoid``, no hidden layer and no ReLU, so B4 stays a fair "learned
    weighting" baseline between B3 (fixed concat) and B5 (cross-graph attention).
    ``g = 0.5`` at initialisation (zero bias, zero weights) gives the plain average,
    so the gate never starts from an extreme.

    The gate is differentiable and *feature-wise*: every gene gets its own d gate
    values, which can be inspected with :meth:`gate_weight`.
    """

    def __init__(self, dim: int, num_sources: int = 2, bias: bool = True) -> None:
        super().__init__()
        if num_sources != 2:
            raise ValueError("GatedFusion implements the two-channel gate only, "
                             f"got num_sources={num_sources}")
        if dim < 1:
            raise ValueError("gate dim must be >= 1")
        self.dim = dim
        self.num_sources = num_sources
        self.gate = nn.Linear(dim * num_sources, dim, bias=bias)

    def gate_weight(self, embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        """The gate ``g`` in ``(0, 1)``, shape ``[N, d]`` (exposed for tests/analysis)."""
        first, second = self._pair(embeddings)
        return torch.sigmoid(self.gate(torch.cat([first, second], dim=-1)))

    def _fused(self, embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        """``M = g * H_A + (1 - g) * H_B`` -- the single vector B4 started with."""
        first, second = self._pair(embeddings)
        gate = torch.sigmoid(self.gate(torch.cat([first, second], dim=-1)))
        return gate * first + (1.0 - gate) * second

    def source_representations(self, embeddings: dict[str, torch.Tensor]
                               ) -> dict[str, torch.Tensor]:
        """Source-specific v2 output: ``Z_A = H_A + M``, ``Z_B = H_B + M``.

        ``forward`` keeps returning one shared ``M`` (the documented B4 design and
        what every existing checkpoint was trained with). The source-specific
        revision uses this method instead, because the two channel heads must score
        *different* tensors for a per-channel loss to say anything about its own
        graph. The gate itself is unchanged, so the only difference is the residual
        that keeps each view's own representation visible.
        """
        fused = self._fused(embeddings)
        return {name: embeddings[name] + fused for name in embeddings}

    def forward(self, embeddings: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return the single fused embedding under every input channel name.

        Both keys map to the *same* vector: B4 produces one ``H`` and the two
        graphs then differ only through their independent edge heads.
        """
        fused = self._fused(embeddings)
        return {name: fused for name in embeddings}

    def _pair(self, embeddings: dict[str, torch.Tensor]):
        if len(embeddings) != self.num_sources:
            raise ValueError(f"expected {self.num_sources} embeddings, got {len(embeddings)}")
        first, second = (embeddings[name] for name in list(embeddings))
        if first.shape != second.shape:
            raise ValueError(f"channel embeddings must share a shape, "
                             f"got {tuple(first.shape)} vs {tuple(second.shape)}")
        if first.shape[-1] != self.dim:
            raise ValueError(f"expected embedding width {self.dim}, got {first.shape[-1]}")
        return first, second


class SourceReadout(nn.Module):
    """Trainable read-out with **one weight block per source** (v2 B4-B7).

    ``ConcatFusion`` applies a single ``Linear(2d -> out_dim)`` to ``[Z_A ; Z_B]``:
    the two halves already get different weights, but there is only one output, so
    a per-channel edge loss cannot tell which half produced the logit, and the
    exported vector is driven by one shared tensor. Splitting the same weight
    matrix by input columns keeps the concat form::

        E_A      = Z_A W_A            (bias=None)
        E_B      = Z_B W_B            (bias=None)
        E_export = E_A + E_B + b      (b is added as b/2 to each half)

    With ``bias=False`` the two ``b/2`` terms are omitted. Because
    ``E_export = W_A Z_A + W_B Z_B + b`` is exactly the concat projection of
    ``[Z_A ; Z_B]``, the downstream embedding stays the documented "concat + linear
    projection to ``fusion_dim``" -- but now *both* blocks receive gradient from
    that channel's BCE, so the export can never rest on an untrained projection
    (D-021's open risk). No extra projection is created for ``encode()``.
    """

    def __init__(self, in_dim: int, channels, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        channels = tuple(channels)
        if not channels:
            raise ValueError("SourceReadout needs at least one source channel")
        if len(set(channels)) != len(channels):
            raise ValueError(f"duplicate channel names in {channels}")
        if in_dim < 1 or out_dim < 1:
            raise ValueError("SourceReadout dimensions must be >= 1")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.channels = channels
        self.projection = nn.ModuleDict({
            channel: nn.Linear(self.in_dim, self.out_dim, bias=False)
            for channel in channels})
        self.bias = nn.Parameter(torch.zeros(self.out_dim)) if bias else None

    def forward(self, sources: dict[str, torch.Tensor]) -> tuple[dict, torch.Tensor]:
        """Return ``({channel: E_channel}, E_export)`` for one gene batch."""
        if set(sources) != set(self.channels):
            raise ValueError(f"expected sources for channels {self.channels}, "
                             f"got {tuple(sorted(sources))}")
        parts: dict[str, torch.Tensor] = {}
        for channel in self.channels:
            tensor = sources[channel]
            if tensor.shape[-1] != self.in_dim:
                raise ValueError(f"source {channel!r} is {tensor.shape[-1]}-wide, "
                                 f"expected {self.in_dim}")
            parts[channel] = self.projection[channel](tensor)
        if self.bias is not None:
            share = self.bias / len(parts)
            parts = {channel: part + share for channel, part in parts.items()}
        export = parts[self.channels[0]]
        for channel in self.channels[1:]:
            export = export + parts[channel]
        return parts, export

    def extra_repr(self) -> str:  # pragma: no cover - debugging aid
        return (f"in_dim={self.in_dim}, out_dim={self.out_dim}, "
                f"channels={self.channels}, bias={self.bias is not None}")
