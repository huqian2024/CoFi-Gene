"""Downstream DE prediction: frozen gene embeddings -> per-target DE ranking.

Why this module exists (``docs/STATUS.md`` index rows 4-5, D-035/D-043)
------------------------------------------------------------------------
The M6 reports could not be reproduced from this repository: the downstream entry
point lived only on the training server. This module implements the *documented*
protocol from ``AGENTS.md`` §4.4 with the three problems those reports exposed
built in, not bolted on:

1. **The strongest baseline is not a neural model.** Training-fold DE frequency by
   ``(cell line, response gene)`` reached a higher per-target AP than every frozen
   embedding (0.3239 vs 0.3171). A downstream number is therefore only meaningful
   next to that baseline, so :class:`FrequencyBaseline` lives in this harness and
   is fitted on **training targets only**.
2. **The target end carries the signal, the response end can hurt.** The role
   experiment showed B6-on-target + B0-on-response beats B0/B0, while swapping the
   response end to B6 loses 0.026. The design matrix therefore names which
   embedding goes on which end (``target`` / ``response``) instead of assuming one.
3. **"Is it the embedding or just the gene?"** A zero target vector and a gene
   permutation control both score the same rows, so a gain can be attributed to the
   *correct* target representation rather than to the response gene or cell line.

Leakage rules that this module enforces (not merely documents):

* Rows are grouped by perturbation target; train/val/test targets are disjoint
  (``assert_target_groups_disjoint``).
* Upstream weights are frozen: no gradient ever reaches the GCN/fusion model.
* The frequency baseline is a function of training targets only; evaluation labels
  are never read while scoring (asserted in the tests).
* Features are materialised per batch from the frozen embedding matrices, so a real
  24M-row table does not have to become a 25 GB design matrix.

``torch`` is imported lazily: the row assembly, the baselines and the metrics are
pure numpy and run on a torch-less CI job.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gene_ids import normalize_symbol
from .metrics import average_precision
from .pie_io import DEFAULT_P_ADJ_THRESHOLD, de_labels, load_de_table, unique_targets

__all__ = [
    "DEFAULT_MLP",
    "DownstreamRows",
    "FrequencyBaseline",
    "assert_target_groups_disjoint",
    "build_rows",
    "compare_scores",
    "evaluate_scores",
    "load_de_rows",
    "per_target_ap",
    "permute_target_assignment",
    "score_rows",
    "split_masks",
    "target_context_ap",
    "train_mlp",
]

#: The MLP the reports used (261 = 128 + 128 + 1 + 4 cell lines on real data).
DEFAULT_MLP = {"hidden": (128, 64), "lr": 1e-3, "epochs": 12, "patience": 3,
               "batch_size": 65536, "dropout": 0.0}


@dataclass(frozen=True)
class DownstreamRows:
    """One DE row per candidate ``(target, context, response)`` triple.

    Indices point into the **dataset gene order** (``gene_ids``), so the same row
    set can be scored with any frozen embedding matrix without re-reading the DE
    tables. ``label`` is the unified DE rule from :mod:`cofi_gene.pie_io`.
    """

    target_index: np.ndarray
    response_index: np.ndarray
    context_index: np.ndarray
    ref_mean: np.ndarray
    label: np.ndarray
    contexts: tuple[str, ...]
    gene_ids: tuple[str, ...]
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.label.size)

    @property
    def positive_rate(self) -> float:
        return float(self.label.mean()) if self.label.size else float("nan")

    def subset(self, mask) -> "DownstreamRows":
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.label.shape:
            raise ValueError(f"mask must have shape {self.label.shape}, got {mask.shape}")
        return DownstreamRows(
            target_index=self.target_index[mask], response_index=self.response_index[mask],
            context_index=self.context_index[mask], ref_mean=self.ref_mean[mask],
            label=self.label[mask], contexts=self.contexts, gene_ids=self.gene_ids,
            stats=self.stats)

    def context_one_hot(self, indices=None) -> np.ndarray:
        """Canonical one-hot block: column order is ``sorted(contexts)``."""
        index = self.context_index if indices is None else self.context_index[indices]
        block = np.zeros((index.size, len(self.contexts)), dtype=np.float32)
        block[np.arange(index.size), index] = 1.0
        return block

    def design_matrix(self, target_matrix, response_matrix, indices=None,
                      chunk_size: int | None = None) -> np.ndarray:
        """``[target_emb, response_emb, ref_mean, context_one_hot]`` for these rows.

        ``chunk_size`` builds the matrix in slices so a large table never needs the
        whole block in memory at once.
        """
        target_matrix = _as_matrix(target_matrix, len(self.gene_ids), "target")
        response_matrix = _as_matrix(response_matrix, len(self.gene_ids), "response")
        if target_matrix.shape[1] != response_matrix.shape[1]:
            raise ValueError("target and response embeddings must share a width, got "
                             f"{target_matrix.shape[1]} vs {response_matrix.shape[1]}")
        selection = (np.arange(len(self)) if indices is None
                     else np.asarray(indices, dtype=np.int64))
        width = 2 * target_matrix.shape[1] + 1 + len(self.contexts)
        out = np.empty((selection.size, width), dtype=np.float32)
        step = int(chunk_size or selection.size or 1)
        for start in range(0, selection.size, step):
            rows = selection[start:start + step]
            block = out[start:start + step]
            embedding = target_matrix.shape[1]
            block[:, :embedding] = target_matrix[self.target_index[rows]]
            block[:, embedding:2 * embedding] = response_matrix[self.response_index[rows]]
            block[:, 2 * embedding] = self.ref_mean[rows]
            block[:, 2 * embedding + 1:] = self.context_one_hot(rows)
        return out


def _as_matrix(matrix, num_nodes: int, label: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{label} embedding matrix must be [N, D], got {array.shape}")
    if array.shape[0] != num_nodes:
        raise ValueError(f"{label} embedding matrix has {array.shape[0]} rows for "
                         f"{num_nodes} genes")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} embedding matrix contains non-finite values")
    return array


def load_de_rows(de_tables: dict, max_rows: int | None = None, loader=None,
                 p_adj_threshold: float = DEFAULT_P_ADJ_THRESHOLD,
                 min_abs_log2fc: float | None = None) -> dict:
    """Read every ``de/<cell_line>`` table into one flat dict of arrays.

    ``de_tables`` maps a context name to a parquet path (``configs/data.yaml``).
    Only the columns the downstream model needs are kept, and the label rule is the
    single one from :mod:`cofi_gene.pie_io` (never per model).
    """
    if not de_tables:
        raise ValueError("no DE tables given; downstream needs at least one context")
    loader = loader or load_de_table
    target, feature, contexts_col, ref_mean, label = [], [], [], [], []
    per_context: dict = {}
    for name in sorted(de_tables):
        table = loader(str(de_tables[name]), context=name)
        labels = de_labels(table, p_adj_threshold, min_abs_log2fc)
        if max_rows is not None and labels.size > max_rows:
            keep = np.zeros(labels.size, dtype=bool)
            keep[:max_rows] = True
            table = {key: (np.asarray(value)[keep] if hasattr(value, "__len__") else value)
                     for key, value in table.items()}
            labels = labels[keep]
        target.append(np.asarray(table["target"], dtype=object))
        feature.append(np.asarray(table["feature"], dtype=object))
        contexts_col.append(np.asarray([name] * labels.size, dtype=object))
        ref_mean.append(np.asarray(table["ref_mean"], dtype=np.float32))
        label.append(labels)
        per_context[name] = {
            "source": str(de_tables[name]),
            "n_rows": int(labels.size),
            "n_positive": int(labels.sum()),
            "positive_rate": float(labels.mean()) if labels.size else None,
            "n_targets": len(unique_targets(table)),
        }
    return {
        "target": np.concatenate(target),
        "feature": np.concatenate(feature),
        "context": np.concatenate(contexts_col),
        "ref_mean": np.concatenate(ref_mean),
        "label": np.concatenate(label),
        "contexts": tuple(sorted(de_tables)),
        "per_context": per_context,
        "label_rule": {"p_adj_threshold": float(p_adj_threshold),
                       "min_abs_log2fc": min_abs_log2fc},
    }


def build_rows(flat: dict, gene_ids, target_splits: dict | None = None,
               embedding_dim: int | None = None) -> DownstreamRows:
    """Turn the flat DE arrays into index rows aligned with the dataset gene order.

    Rows whose target or response gene is outside the graph are dropped and counted
    (the coverage the reports had to quote); rows with a non-finite ``ref_mean`` are
    dropped for the same reason. The target group split is *not* recomputed here: it
    comes from the processed dataset, so upstream and downstream agree.
    """
    gene_ids = tuple(str(gene) for gene in gene_ids)
    index_of = {normalize_symbol(gene): position
                for position, gene in enumerate(gene_ids)}
    if len(index_of) != len(gene_ids):
        raise ValueError("gene_ids collapse to duplicate symbols after normalisation")
    targets = np.array([normalize_symbol(str(value)) for value in flat["target"]],
                       dtype=object)
    features = np.array([normalize_symbol(str(value)) for value in flat["feature"]],
                        dtype=object)
    ref_mean = np.asarray(flat["ref_mean"], dtype=np.float32)
    label = np.asarray(flat["label"], dtype=bool)
    finite = np.isfinite(ref_mean)
    if "p_adj" in flat:
        finite &= np.isfinite(np.asarray(flat["p_adj"], dtype=np.float32))
    target_lookup = np.array([index_of.get(symbol, -1) for symbol in targets],
                             dtype=np.int64)
    response_lookup = np.array([index_of.get(symbol, -1) for symbol in features],
                               dtype=np.int64)
    keep = finite & (target_lookup >= 0) & (response_lookup >= 0)
    dropped = {
        "non_finite": int((~finite).sum()),
        "target_outside_graph": int(((target_lookup < 0) & finite).sum()),
        "response_outside_graph": int(((response_lookup < 0) & finite).sum()),
        "all_rows_dropped": bool(not keep.any()),
    }
    contexts = tuple(flat["contexts"])
    context_lookup = {name: position for position, name in enumerate(contexts)}
    context_index = np.array([context_lookup[str(name)] for name in flat["context"]],
                             dtype=np.int8)
    return DownstreamRows(
        target_index=target_lookup[keep].astype(np.int32),
        response_index=response_lookup[keep].astype(np.int32),
        context_index=context_index[keep],
        ref_mean=ref_mean[keep],
        label=label[keep],
        contexts=contexts,
        gene_ids=gene_ids,
        stats={"n_input_rows": int(label.size), "n_kept_rows": int(keep.sum()),
               "dropped": dropped,
               "embedding_dim": (None if embedding_dim is None else int(embedding_dim)),
               "target_splits": {name: len(values)
                                 for name, values in (target_splits or {}).items()}})


def split_masks(rows: DownstreamRows, target_splits: dict) -> dict:
    """Boolean row masks for ``train`` / ``val`` / ``test`` by **perturbation target**.

    Every row of one target gene lands in exactly one split (``AGENTS.md`` §4.4:
    "the same target gene across cell environments must stay in one group"). Targets
    outside the recorded split are reported as ``unassigned`` instead of silently
    joining the training set.
    """
    index_of = {normalize_symbol(gene): position
                for position, gene in enumerate(rows.gene_ids)}
    masks: dict = {}
    assigned = np.zeros(len(rows), dtype=bool)
    for name in ("train", "val", "test"):
        indices = [index_of[symbol] for symbol in
                   (normalize_symbol(target) for target in target_splits.get(name, ()))
                   if symbol in index_of]
        mask = (np.isin(rows.target_index, indices) if indices
                else np.zeros(len(rows), dtype=bool))
        masks[name] = mask
        assigned |= mask
    masks["unassigned"] = ~assigned
    return masks


def assert_target_groups_disjoint(rows: DownstreamRows, masks: dict) -> None:
    """Fail loudly if one perturbation target appears in two evaluation splits."""
    groups = {name: set(np.unique(rows.target_index[masks[name]]).tolist())
              for name in ("train", "val", "test")}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups[first] & groups[second]
        if overlap:
            raise ValueError(f"perturbation target(s) in both {first} and {second}: "
                             f"{sorted(overlap)[:5]} (ungrouped leakage)")


# --------------------------------------------------------------------- baselines
class FrequencyBaseline:
    """Training-fold DE frequency per ``(cell line, response gene)``.

    This is the baseline that beat every frozen embedding in the M6 reports, so it
    ships inside the harness. Two details make it honest:

    * it is fitted on **training targets only** -- evaluation labels never touch it;
    * counts are shrunk toward that cell line's own positive rate with ``smoothing``
      pseudo-counts, so a gene seen twice cannot outrank one seen thousands of times.

    A row whose ``(cell line, response gene)`` pair was never seen in training gets
    exactly the cell line's prior rate, i.e. the honest fallback rather than a zero.
    """

    def __init__(self, positives: np.ndarray, totals: np.ndarray, priors: np.ndarray,
                 smoothing: float, n_genes: int) -> None:
        self.positives = positives
        self.totals = totals
        self.priors = priors
        self.smoothing = float(smoothing)
        self.n_genes = int(n_genes)

    @classmethod
    def fit(cls, rows: DownstreamRows, mask, smoothing: float = 2.0) -> "FrequencyBaseline":
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            raise ValueError("FrequencyBaseline needs at least one training row")
        n_contexts = len(rows.contexts)
        positives = np.zeros((n_contexts, len(rows.gene_ids)), dtype=np.float64)
        totals = np.zeros((n_contexts, len(rows.gene_ids)), dtype=np.float64)
        np.add.at(positives, (rows.context_index[mask], rows.response_index[mask]),
                  rows.label[mask].astype(np.float64))
        np.add.at(totals, (rows.context_index[mask], rows.response_index[mask]), 1.0)
        per_context = positives.sum(axis=1) / np.maximum(totals.sum(axis=1), 1.0)
        return cls(positives=positives, totals=totals, priors=per_context,
                   smoothing=smoothing, n_genes=len(rows.gene_ids))

    def score(self, rows: DownstreamRows) -> np.ndarray:
        """Frequency score per row (never reads ``rows.label``)."""
        priors = self.priors[rows.context_index]
        positives = self.positives[rows.context_index, rows.response_index]
        totals = self.totals[rows.context_index, rows.response_index]
        return ((positives + self.smoothing * priors)
                / (totals + self.smoothing)).astype(np.float32)

    def as_dict(self) -> dict:
        return {"kind": "frequency", "smoothing": self.smoothing,
                "prior_by_context": {name: float(value) for name, value
                                     in enumerate(self.priors)},
                "n_seen_pairs": int((self.totals > 0).sum())}


def permute_target_assignment(rows: DownstreamRows, mask, seed: int = 42) -> np.ndarray:
    """Target index per row after a fixed-point-free permutation of the *targets*.

    ``AGENTS.md`` §6 experiment 3 in downstream form: the response gene, cell line and
    control expression stay correct, only the target representation is swapped with
    another target (consistent across cell lines). If the model still scores as well,
    it is not using the target embedding at all.
    """
    mask = np.asarray(mask, dtype=bool)
    unique = np.unique(rows.target_index[mask])
    if unique.size < 2:
        raise ValueError("a target permutation needs at least two evaluation targets")
    # Reuse the tested derangement generator: permuting *positions* of a strictly
    # increasing array can never leave a target in place, and the mapping is stable
    # across cell lines because it is keyed on the target index only.
    from .perturbation import cross_view_permutation

    positions = cross_view_permutation(unique.size, int(seed))
    shuffled = unique[positions]
    mapping = dict(zip(unique.tolist(), shuffled.tolist()))
    permuted = rows.target_index.copy()
    for original, replacement in mapping.items():
        permuted[rows.target_index == original] = replacement
    return permuted


# ----------------------------------------------------------------------- metrics
def _target_name(rows: DownstreamRows, index: int) -> str:
    return str(rows.gene_ids[int(index)])


def per_target_ap(rows: DownstreamRows, scores) -> dict:
    """Average precision per perturbation target, macro-averaged.

    This is the **primary** downstream metric (``AGENTS.md`` §4.4). Targets without a
    single positive label have no AP; they are excluded from the mean and counted, so
    a table can state how many of the reported targets were actually scorable.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.shape != rows.label.shape:
        raise ValueError(f"scores must have shape {rows.label.shape}, got {scores.shape}")
    per_target: dict[str, float] = {}
    without_positive: list[str] = []
    for target in np.unique(rows.target_index):
        mask = rows.target_index == target
        labels = rows.label[mask]
        if not labels.any():
            without_positive.append(_target_name(rows, target))
            continue
        per_target[_target_name(rows, target)] = average_precision(scores[mask], labels)
    values = list(per_target.values())
    return {
        "macro_target_ap": float(np.mean(values)) if values else None,
        "n_targets_scored": len(values),
        "n_targets_without_positive": len(without_positive),
        "targets_without_positive": without_positive[:20],
        "per_target": per_target,
    }


def target_context_ap(rows: DownstreamRows, scores) -> dict:
    """AP within each ``(target, cell line)`` group, equal weight, no-positive = 0.

    The reports used exactly this convention ("无阳性组按 AP=0 处理") because a target
    that is undetectable in one cell line is part of that method's performance, not a
    row to be dropped.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.shape != rows.label.shape:
        raise ValueError(f"scores must have shape {rows.label.shape}, got {scores.shape}")
    groups: dict[tuple[int, int], float] = {}
    empty = 0
    for target in np.unique(rows.target_index):
        for context in range(len(rows.contexts)):
            mask = (rows.target_index == target) & (rows.context_index == context)
            if not mask.any():
                continue
            labels = rows.label[mask]
            if labels.any():
                groups[(int(target), int(context))] = average_precision(scores[mask],
                                                                        labels)
            else:
                groups[(int(target), int(context))] = 0.0
                empty += 1
    values = list(groups.values())
    return {
        "target_context_ap": float(np.mean(values)) if values else None,
        "n_groups": len(values),
        "n_groups_without_positive": empty,
    }


def evaluate_scores(rows: DownstreamRows, scores, *, include_per_target: bool = True) -> dict:
    """All three metric levels plus the positive rate, for one score vector."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.shape != rows.label.shape:
        raise ValueError(f"scores must have shape {rows.label.shape}, got {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    block = {
        "n_rows": int(len(rows)),
        "n_positive": int(rows.label.sum()),
        "positive_rate": rows.positive_rate,
        "n_targets": int(np.unique(rows.target_index).size),
        "n_contexts": len(rows.contexts),
    }
    block.update(per_target_ap(rows, scores))
    block.update(target_context_ap(rows, scores))
    if rows.label.any():
        block["overall_ap"] = average_precision(scores, rows.label)
    else:                              # pragma: no cover - degenerate slice
        block["overall_ap"] = None
    if not include_per_target:
        block.pop("per_target", None)
    return block


def compare_scores(rows: DownstreamRows, candidate, baseline) -> dict:
    """Paired per-target difference ``candidate - baseline`` (same targets, same rows).

    ``AGENTS.md`` §6: differences are computed per target **before** averaging, so a
    single lucky target cannot dominate the mean. Direction counts and the median are
    reported because the reports' "+0.0004 mean, three seeds disagreeing" needed
    exactly that context.
    """
    candidate_eval = per_target_ap(rows, candidate)
    baseline_eval = per_target_ap(rows, baseline)
    shared = sorted(set(candidate_eval["per_target"]) & set(baseline_eval["per_target"]))
    deltas = {name: candidate_eval["per_target"][name] - baseline_eval["per_target"][name]
              for name in shared}
    values = np.array(list(deltas.values()), dtype=np.float64)
    return {
        "n_targets": len(shared),
        "macro_ap_candidate": candidate_eval["macro_target_ap"],
        "macro_ap_baseline": baseline_eval["macro_target_ap"],
        "mean_delta": float(values.mean()) if values.size else None,
        "median_delta": float(np.median(values)) if values.size else None,
        "std_delta": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "n_up": int((values > 0).sum()),
        "n_down": int((values < 0).sum()),
        "n_flat": int((values == 0).sum()),
        "per_target_delta": {name: float(value) for name, value in deltas.items()},
    }


# --------------------------------------------------------------------- MLP part
def _require_torch():
    try:
        import torch

        return torch
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "downstream training needs torch: python -m pip install -e '.[train]'"
        ) from exc


def _build_mlp(width: int, hidden, dropout: float):
    torch = _require_torch()
    import torch.nn as nn

    layers: list = []
    previous = width
    for size in hidden:
        layers += [nn.Linear(previous, int(size)), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(float(dropout)))
        previous = int(size)
    layers.append(nn.Linear(previous, 1))
    return nn.Sequential(*layers)


def _checked_mask(rows: DownstreamRows, mask, name: str):
    array = np.asarray(mask, dtype=bool)
    if array.shape != rows.label.shape:
        raise ValueError(f"mask {name!r} must have shape {rows.label.shape}, "
                         f"got {array.shape}")
    return array


def score_rows(model, rows: DownstreamRows, mask, target_matrix, response_matrix,
               batch_size: int = 65536, device: str = "cpu") -> np.ndarray:
    """Logits for the selected rows (``no_grad``; upstream weights stay frozen)."""
    torch = _require_torch()
    indices = np.flatnonzero(_checked_mask(rows, mask, "score"))
    if indices.size == 0:
        return np.zeros(0, dtype=np.float32)
    model.eval()
    out = np.empty(indices.size, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, indices.size, int(batch_size)):
            block = indices[start:start + int(batch_size)]
            features = rows.design_matrix(target_matrix, response_matrix, indices=block)
            tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
            logits = model(tensor).reshape(-1)
            out[start:start + block.size] = logits.cpu().numpy()
    return out


def train_mlp(rows: DownstreamRows, masks: dict, target_matrix, response_matrix, *,
              hidden=(128, 64), lr: float = 1e-3, epochs: int = 12, patience: int = 3,
              batch_size: int = 65536, dropout: float = 0.0, seed: int = 42,
              device: str = "cpu", verbose: bool = False) -> dict:
    """Train the shared downstream MLP on frozen embeddings.

    Model selection uses the **validation macro per-target AP**, never the test
    split; the test split is scored once by the caller after this returns. The
    optimizer/regularisation budget is small on purpose: it must be identical for
    every B0-B7 embedding, otherwise the comparison measures tuning, not
    representations.
    """
    torch = _require_torch()
    import torch.nn.functional as F

    train_mask = _checked_mask(rows, masks["train"], "train")
    val_mask = _checked_mask(rows, masks["val"], "val")
    if not train_mask.any():
        raise ValueError("no training rows: check the target split")
    width = rows.design_matrix(target_matrix, response_matrix, indices=[0]).shape[1]
    torch.manual_seed(int(seed))
    model = _build_mlp(width, hidden, dropout).to(torch.device(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))

    train_indices = np.flatnonzero(train_mask)
    generator = torch.Generator().manual_seed(int(seed))
    history: list[dict] = []
    best = {"epoch": 0, "val_macro_ap": float("-inf"), "state": None}
    stale = 0
    batch = max(1, int(batch_size))
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = train_indices[torch.randperm(train_indices.size, generator=generator).numpy()]
        total_loss, seen = 0.0, 0
        for start in range(0, order.size, batch):
            block = order[start:start + batch]
            features = rows.design_matrix(target_matrix, response_matrix, indices=block)
            inputs = torch.as_tensor(features, dtype=torch.float32, device=device)
            labels = torch.as_tensor(rows.label[block].astype(np.float32), device=device)
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(inputs).reshape(-1), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * block.size
            seen += block.size
        record = {"epoch": epoch, "train_loss": total_loss / max(seen, 1)}
        val_ap = None
        if val_mask.any():
            scores = score_rows(model, rows, val_mask, target_matrix, response_matrix,
                                batch_size=batch, device=device)
            subset = rows.subset(val_mask)
            val_ap = per_target_ap(subset, scores)["macro_target_ap"]
            record["val_macro_ap"] = val_ap
        history.append(record)
        if verbose:
            print(f"[downstream] epoch {epoch}: loss={record['train_loss']:.4f} "
                  f"val_macro_ap={val_ap}", flush=True)
        if val_ap is not None and (best["state"] is None or val_ap > best["val_macro_ap"]):
            best = {"epoch": epoch, "val_macro_ap": val_ap,
                    "state": {key: value.detach().clone()
                              for key, value in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if val_ap is not None and stale >= int(patience):
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"model": model, "history": history, "best_epoch": best["epoch"],
            "val_macro_ap": best["val_macro_ap"], "feature_width": int(width),
            "params": int(sum(parameter.numel() for parameter in model.parameters())),
            "budget": {"epochs": int(epochs), "patience": int(patience),
                       "batch_size": batch, "lr": float(lr),
                       "hidden": [int(size) for size in hidden],
                       "dropout": float(dropout), "seed": int(seed)}}
