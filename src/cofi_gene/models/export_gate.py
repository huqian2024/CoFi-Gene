"""Per-gene view-selection read-out (``model.implementation: selective_v3``).

Why this module exists
----------------------
``source_specific_v2`` exports ``E_A + E_B``: a **fixed** 1:1 weighting of the two
source read-outs. On the real data that sum never beat the stronger single view --
B7 reached ``0.9593`` / ``0.9619`` AP while B1/B2 reached ``0.9612`` / ``0.9669`` --
and a fixed equal weighting *must* lose whenever one view describes a given gene
pair better than the other. The two-view models therefore had no way to express
"for this gene, trust view A".

``ViewSelectionReadout`` keeps everything the channel heads are trained on (the
per-source ``E_A``/``E_B`` vectors and their own BCE terms) and replaces only the
*combination* with a signed, feature-wise, per-gene relative weight::

    s        = tanh(W_g [Z_A ; Z_B] + b_g)      # [N, out_dim], zero-initialised
    E_export = (1 + s) * E_A + (1 - s) * E_B    # [N, out_dim]

Properties that make this a safe extension rather than a new model
-----------------------------------------------------------------
* ``s = 0`` at initialisation (zero weights, zero bias), so ``E_export`` is
  **exactly** ``E_A + E_B``. Enabling the gate without training it cannot move a
  single number: ``selective_v3 + export_gate=true`` reproduces
  ``source_specific_v2`` bit for bit, with or without feedback.
* ``s -> +1`` gives ``2 E_A`` and ``s -> -1`` gives ``2 E_B``, so the module can
  express "this gene is better described by one view" per gene *and* per feature,
  which is precisely the failure mode of the fixed sum.
* It adds one ``Linear(2 * source_dim -> out_dim)`` and nothing else, so the budget
  of B4/B7 grows only when the switch is on, and no ``state_dict`` key appears
  unless the gate is constructed.
* The gate is zero-initialised, hence it has **no gradient** unless the export
  vector enters the loss. The trainer therefore has an optional auxiliary term
  (``optim.export_loss_weight``, default ``0``) that scores the export against the
  observed **training** edges of both channels; with the default ``0`` the gate
  stays at the identity (see :mod:`cofi_gene.train`).

The read-out is *not* a fusion mechanism: ``Z_A``/``Z_B`` still come from
:class:`~cofi_gene.models.fusion.GatedFusion` or
:class:`~cofi_gene.models.attention.CrossGraphAttention`, and the per-channel
scoring tensors stay exactly the ones that channel's BCE supervises.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ViewSelectionReadout"]


class ViewSelectionReadout(nn.Module):
    """``E_export = (1 + s) * E_A + (1 - s) * E_B`` with a zero-initialised gate."""

    def __init__(self, source_dim: int, out_dim: int, channels, bias: bool = True) -> None:
        super().__init__()
        channels = tuple(channels)
        if len(channels) != 2:
            raise ValueError("ViewSelectionReadout implements the two-view selection "
                             f"only, got channels={channels}")
        if int(source_dim) < 1 or int(out_dim) < 1:
            raise ValueError("ViewSelectionReadout dimensions must be >= 1")
        self.source_dim = int(source_dim)
        self.out_dim = int(out_dim)
        self.channels = channels
        # Gate reads the fused per-source representations Z_A/Z_B and emits one
        # relative weight per output feature.
        self.gate = nn.Linear(self.source_dim * len(channels), self.out_dim, bias=bias)
        # Zero init: the export starts as the v2 sum, and the gate only moves once
        # the auxiliary export loss (or a downstream gradient) actually trains it.
        nn.init.zeros_(self.gate.weight)
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)

    # ------------------------------------------------------------------ gates
    def relative_weight(self, sources: dict[str, torch.Tensor]) -> torch.Tensor:
        """``s`` in ``(-1, 1)``, shape ``[N, out_dim]`` (exposed for analysis)."""
        first, second = self._pair(sources)
        return torch.tanh(self.gate(torch.cat([first, second], dim=-1)))

    def view_weights(self, sources: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Per-view weights ``{first: 1 + s, second: 1 - s}``; ``1.0`` is the v2 sum."""
        weight = self.relative_weight(sources)
        first, second = self.channels
        return {first: 1.0 + weight, second: 1.0 - weight}

    # ----------------------------------------------------------------- forward
    def forward(self, parts: dict[str, torch.Tensor],
                sources: dict[str, torch.Tensor]):
        """Return ``({channel: E_channel}, E_export)`` with the selected export."""
        if set(parts) != set(self.channels):
            raise ValueError(f"expected read-out parts for channels {self.channels}, "
                             f"got {tuple(sorted(parts))}")
        for channel in self.channels:
            if parts[channel].shape[-1] != self.out_dim:
                raise ValueError(f"read-out part {channel!r} is "
                                 f"{parts[channel].shape[-1]}-wide, expected {self.out_dim}")
        weight = self.relative_weight(sources)
        if weight.shape[0] != parts[self.channels[0]].shape[0]:
            raise ValueError("gate and read-out disagree on the number of genes: "
                             f"{weight.shape[0]} vs {parts[self.channels[0]].shape[0]}")
        first, second = self.channels
        export = (1.0 + weight) * parts[first] + (1.0 - weight) * parts[second]
        return parts, export

    def _pair(self, sources: dict[str, torch.Tensor]):
        if set(sources) != set(self.channels):
            raise ValueError(f"expected sources for channels {self.channels}, "
                             f"got {tuple(sorted(sources))}")
        first, second = (sources[name] for name in self.channels)
        if first.shape != second.shape:
            raise ValueError("per-source representations must share a shape, "
                             f"got {tuple(first.shape)} vs {tuple(second.shape)}")
        if first.shape[-1] != self.source_dim:
            raise ValueError(f"expected source width {self.source_dim}, "
                             f"got {first.shape[-1]}")
        return first, second

    def extra_repr(self) -> str:  # pragma: no cover - debugging aid
        return (f"source_dim={self.source_dim}, out_dim={self.out_dim}, "
                f"channels={self.channels}")
