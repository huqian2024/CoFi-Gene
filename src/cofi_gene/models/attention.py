"""B5: symmetric bidirectional cross-graph attention over two evidence channels.

Approved Week 3 design (``docs/WEEK3_IMPLEMENTATION_REPORT.md`` §6): four heads of
32 dimensions each (``d = 128``), both channels acting as Query sources.

Why this exact shape (AGENTS.md 4.2 / Week 3 instruction 6)
----------------------------------------------------------
* Each Query must see at least two candidate Key/Value representations, otherwise
  the softmax over candidates is identically 1 and carries no information. Here
  every gene ``i`` offers **two** candidates: its own-graph representation and its
  other-graph representation. The softmax therefore has exactly two options and
  learns a genuine relative preference ``(own, other)``.
* Attention is **symmetric**: both channels act as Query sources and both are
  attended, so information flows A -> B and B -> A instead of one view merely
  reading the other.
* Keys/Values use **source-specific projections**, so the same node representation
  is not forced to play the same role in both graphs.
* The attention runs *per gene over the two evidence views*; neighbourhood
  information already entered through the GCN encoders. This is deliberately not
  all-gene Transformer attention (out of scope).

Equations (one node ``i``, query source ``s``, candidate source ``t``, head ``m``)::

    q^m_{s,i} = h_{s,i} W_q^{s,m}                    (d -> d_head = d / H)
    k^m_{t,i} = h_{t,i} W_k^{t,m}
    v^m_{t,i} = h_{t,i} W_v^{t,m}
    e^m_{s,t,i} = (q^m_{s,i} . k^m_{t,i}) / sqrt(d_head)      s, t in {A, B}
    a^m_{s,.,i} = softmax_t e^m_{s,.,i}                       (softmax over 2 candidates)
    o^m_{s,i}   = sum_t a^m_{s,t,i} v^m_{t,i}
    z^m_{s,i}   = o^m_{s,i}                                   (residual=False, default)
    z^m_{s,i}   = h^m_{s,i} + o^m_{s,i}                       (residual=True, opt-in)
    Z_{s,i}     = [ z^1_{s,i} ; ... ; z^H_{s,i} ]             d_head * H = d

``Z_A`` and ``Z_B`` are then concatenated by the model and projected back to 128
dimensions (see `cofi_gene.models.UpstreamModel`).

Tensor shapes: ``h`` is ``[N, 2, d]`` (stacked over the two channels),
``q, k, v`` are ``[N, 2, H, d_head]``, scores/weights are ``[N, 2, H, 2]``
(query channel, head, key channel) and both outputs are ``[N, d]``.

Candidate bank (``candidate_mode="bank"``, ``model.implementation=selective_v3``)
--------------------------------------------------------------------------------
With two candidates the softmax has exactly one degree of freedom, and the real-data
runs showed the attention route trailing the gate route by 0.016-0.026 AP *while
using twice the parameters*. The bank widens the selection space instead of the
model: each query keeps its two source-specific keys and gains two **derived**
candidates built from the same gene's two representations::

    c_mean = (h_A + h_B) / 2        agreement of the two views
    c_diff = h_A - h_B              contrast between the two views

so ``k, v`` are ``[N, 4, H, d_head]`` and the softmax is over four options
(``own``, ``cross``, ``mean``, ``diff``). The two derived candidates get their own
key/value projections (``mean``/``diff``), which are the **only** new parameters;
they are never constructed in ``"two"`` mode, so every existing checkpoint keeps
its ``state_dict`` keys and its exact arithmetic.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["CrossGraphAttention", "CANDIDATE_MODES"]

#: ``two``: own + cross view (the Week 3 design, default). ``bank``: adds the
#: view-agreement and view-contrast candidates (see the module docstring).
CANDIDATE_MODES = ("two", "bank")
#: Derived candidates, in the order they are appended to the key/value stack.
DERIVED_CANDIDATES = ("mean", "diff")


class CrossGraphAttention(nn.Module):
    """Source-aware, symmetric attention between two channels and 2-4 candidates."""

    def __init__(self, dim: int, channels, num_heads: int = 4, dropout: float = 0.0,
                 residual: bool = False, bias: bool = True,
                 candidate_mode: str = "two") -> None:
        super().__init__()
        channels = tuple(channels)
        if len(channels) != 2:
            raise ValueError("CrossGraphAttention needs exactly two channels, "
                             f"got {channels}")
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if candidate_mode not in CANDIDATE_MODES:
            raise ValueError(f"candidate_mode must be one of {CANDIDATE_MODES}, "
                             f"got {candidate_mode!r}")
        self.dim = dim
        self.channels = channels
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.dropout = float(dropout)
        self.residual = bool(residual)
        self.candidate_mode = candidate_mode
        # Source-specific projections: a node's role differs per evidence channel.
        self.query = nn.ModuleDict({channel: nn.Linear(dim, dim, bias=bias)
                                    for channel in channels})
        self.key = nn.ModuleDict({channel: nn.Linear(dim, dim, bias=bias)
                                  for channel in channels})
        self.value = nn.ModuleDict({channel: nn.Linear(dim, dim, bias=bias)
                                    for channel in channels})
        # Only the bank mode creates modules, so ``"two"`` keeps the exact parameter
        # set (and therefore the state_dict keys) of the Week 3 checkpoint.
        self.extra_key = nn.ModuleDict()
        self.extra_value = nn.ModuleDict()
        if candidate_mode == "bank":
            self.extra_key = nn.ModuleDict({name: nn.Linear(dim, dim, bias=bias)
                                            for name in DERIVED_CANDIDATES})
            self.extra_value = nn.ModuleDict({name: nn.Linear(dim, dim, bias=bias)
                                              for name in DERIVED_CANDIDATES})
        #: Candidate order of the key/value stack (own, cross, then derived).
        self.candidate_names = (self.channels +
                                (DERIVED_CANDIDATES if candidate_mode == "bank" else ()))


    # ------------------------------------------------------------- internals
    def _stack(self, embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        """``{channel: [N, d]}`` -> ``[N, 2, d]`` in the registered channel order."""
        if set(embeddings) != set(self.channels):
            raise ValueError(f"expected embeddings for channels {self.channels}, "
                             f"got {tuple(sorted(embeddings))}")
        return torch.stack([embeddings[channel] for channel in self.channels], dim=1)

    def _split_heads(self, tensor: torch.Tensor,
                     count: int | None = None) -> torch.Tensor:
        nodes = tensor.shape[0]
        stack = len(self.channels) if count is None else int(count)
        return tensor.view(nodes, stack, self.num_heads, self.head_dim)

    def candidate_stack(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[N, 2, d]`` -> ``[N, C, d]`` key/value candidates of this mode.

        ``two`` returns the stack unchanged (bit-identical to the Week 3 path);
        ``bank`` appends the view agreement ``(h_A + h_B)/2`` and the view contrast
        ``h_A - h_B``, both of which are *functions of the same two vectors* rather
        than new inputs.
        """
        if self.candidate_mode == "two":
            return hidden
        first, second = hidden[:, 0], hidden[:, 1]
        mean = 0.5 * (first + second)
        diff = first - second
        return torch.cat([hidden, mean.unsqueeze(1), diff.unsqueeze(1)], dim=1)

    def _candidate_projections(self, candidates: torch.Tensor):
        """Key/value tensors ``[N, C, d]`` in :attr:`candidate_names` order."""
        keys, values = [], []
        for index, name in enumerate(self.candidate_names):
            column = candidates[:, index]
            if name in self.extra_key:
                keys.append(self.extra_key[name](column))
                values.append(self.extra_value[name](column))
            else:
                keys.append(self.key[name](column))
                values.append(self.value[name](column))
        return torch.stack(keys, dim=1), torch.stack(values, dim=1)

    def _project(self, embeddings: dict[str, torch.Tensor]):
        hidden = self._stack(embeddings)
        queries = self._split_heads(
            torch.stack([self.query[c](hidden[:, i]) for i, c in enumerate(self.channels)],
                        dim=1))
        if self.candidate_mode == "two":
            keys = self._split_heads(
                torch.stack([self.key[c](hidden[:, i]) for i, c in enumerate(self.channels)],
                            dim=1))
            values = self._split_heads(
                torch.stack([self.value[c](hidden[:, i]) for i, c in enumerate(self.channels)],
                            dim=1))
            return hidden, queries, keys, values
        candidates = self.candidate_stack(hidden)
        key_vectors, value_vectors = self._candidate_projections(candidates)
        count = len(self.candidate_names)
        return (hidden, queries, self._split_heads(key_vectors, count),
                self._split_heads(value_vectors, count))

    def _weights(self, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """Softmax over the candidates -> ``[N, 2, H, C]`` (``C`` = 2 or 4)."""
        scores = torch.einsum("nqhd,nkhd->nqhk", queries, keys) / math.sqrt(self.head_dim)
        return torch.softmax(scores, dim=-1)

    # ---------------------------------------------------------------- public
    def attention_weights(self, embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        """Rank-4 attention weights ``[N, query_channel, head, candidate]``.

        The last axis holds one entry per candidate (``own`` and ``cross`` in
        ``"two"`` mode, plus ``mean`` and ``diff`` in ``"bank"`` mode) and sums to 1,
        so a degenerate "single candidate" attention (weight pinned to 1) is
        impossible by construction. :attr:`candidate_names` names the axis.
        """
        _, queries, keys, _ = self._project(embeddings)
        return self._weights(queries, keys)

    def forward(self, embeddings: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hidden, queries, keys, values = self._project(embeddings)
        weights = self._weights(queries, keys)
        context = torch.einsum("nqhk,nkhd->nqhd", weights, values)
        # concat the H heads of each direction -> [N, 2, d]
        context = context.reshape(hidden.shape[0], len(self.channels), self.dim)
        outputs = {}
        for index, channel in enumerate(self.channels):
            update = nn.functional.dropout(context[:, index], p=self.dropout,
                                          training=self.training)
            outputs[channel] = hidden[:, index] + update if self.residual else update
        return outputs


