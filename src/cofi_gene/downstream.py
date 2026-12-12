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

Two downstream modes share this harness (``train_mlp(downstream_mode=...)``):

``plain_mlp`` (default)
    the historical MLP: ``logit = mlp(features)``.

``frequency_residual``
    ``logit = prior_logit + mlp(features)``, where ``prior_logit`` is the fixed
    frequency-based offset from :func:`out_of_fold_logit_prior` (out-of-fold on the
    training targets, full-training fit on validation/test) and the MLP's last layer
    starts at zero, so epoch 0 reproduces the baseline. This is what makes "how much
    does the frozen target representation add *on top of* the strong frequency
    baseline" a directly measurable number instead of an inference.

A third, **training-free** mode lives next to them (``NEIGHBOR_MODE``):

``neighbor_frequency``
    correct the frequency baseline ``P(c, r)`` with the response spectra of the
    most similar **training** targets (:func:`build_neighbor_reference` /
    :func:`score_neighbor_rows`). Missing observations are ``nan`` and abstain; a
    query with no usable neighbour predicts exactly ``P``. It is a validation-only
    diagnostic (P / N / shuffled-target S), not a trained model, and it never reads
    the labels of the split it scores.

``torch`` is imported lazily: the row assembly, the baselines and the metrics are
pure numpy and run on a torch-less CI job.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gene_ids import normalize_symbol
from .metrics import average_precision
from .pie_io import (DE_COLUMNS, DEFAULT_P_ADJ_THRESHOLD, de_labels, load_de_table,
                     unique_targets)

__all__ = [
    "DEFAULT_MLP",
    "DEFAULT_FOLDS",
    "DEFAULT_FOLD_SEED",
    "DEFAULT_NEIGHBORS",
    "DEFAULT_NEIGHBOR_SEED",
    "DEFAULT_TAU",
    "DOWNSTREAM_MODES",
    "DOWNSTREAM_RUN_MODES",
    "NEIGHBOR_MODE",
    "NEIGHBOR_FEATURE_COLUMNS",
    "PRIOR_PROBABILITY_CLIP",
    "DownstreamRows",
    "FrequencyBaseline",
    "NeighborReference",
    "assert_target_groups_disjoint",
    "build_neighbor_reference",
    "build_rows",
    "compare_scores",
    "evaluate_scores",
    "l2_normalise_rows",
    "load_de_rows",
    "load_de_rows_restricted",
    "logit_of_probability",
    "neighbor_prior_features",
    "out_of_fold_logit_prior",
    "per_target_ap",
    "permute_target_assignment",
    "score_neighbor_rows",
    "score_rows",
    "split_masks",
    "target_context_ap",
    "train_mlp",
]

#: The MLP the reports used (261 = 128 + 128 + 1 + 4 cell lines on real data).
DEFAULT_MLP = {"hidden": (128, 64), "lr": 1e-3, "epochs": 12, "patience": 3,
               "batch_size": 65536, "dropout": 0.0}

#: Downstream variants. ``plain_mlp`` is the historical MLP; ``frequency_residual``
#: adds the (cell line x response gene) frequency logit as a fixed offset and lets
#: the network learn only the residual on top of it.
DOWNSTREAM_MODES = ("plain_mlp", "frequency_residual")

#: ``neighbor_frequency`` does not train anything: it corrects the *frequency*
#: baseline with the response profiles of the most similar **training** targets.
#: Kept out of ``DOWNSTREAM_MODES`` because ``train_mlp`` must reject it.
NEIGHBOR_MODE = "neighbor_frequency"
#: Modes the CLI accepts (the two trainable ones plus the validation-only one).
DOWNSTREAM_RUN_MODES = DOWNSTREAM_MODES + (NEIGHBOR_MODE,)

#: Fixed first-round neighbour settings. They are *not* tuned on the validation
#: split: K, tau, the similarity (cosine over ``dataset.X``), the response table and
#: the swap seed are chosen before the numbers are looked at.
DEFAULT_NEIGHBORS = 16
DEFAULT_TAU = 4.0
DEFAULT_NEIGHBOR_SEED = 42

#: Probability clip applied before the logit transform. ``logit(0)`` is ``-inf`` and
#: ``logit(1)`` is ``+inf``, so a boundary probability is *interpreted as the clipped
#: value*; every ordinary probability round-trips through ``sigmoid(logit(p)) == p``
#: within float tolerance.
PRIOR_PROBABILITY_CLIP = (1e-6, 1.0 - 1e-6)

#: Fixed seed of the out-of-fold split. It is deliberately independent of the MLP
#: seed so every model and every MLP seed of one dataset shares the same folds.
DEFAULT_FOLD_SEED = 42
DEFAULT_FOLDS = 5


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
                      chunk_size: int | None = None,
                      extra_features=None) -> np.ndarray:
        """``[target_emb, response_emb, ref_mean, context_one_hot, extra]``.

        ``chunk_size`` builds the matrix in slices so a large table never needs the
        whole block in memory at once. ``extra_features`` is an optional
        ``[len(self), k]`` block appended **after** the canonical columns; it carries
        per-row priors that are functions of the *row* rather than of the two frozen
        embeddings (currently the neighbour-prior columns of
        :func:`neighbor_prior_features`). It is ``None`` by default, which reproduces
        the historical width exactly.
        """
        target_matrix = _as_matrix(target_matrix, len(self.gene_ids), "target")
        response_matrix = _as_matrix(response_matrix, len(self.gene_ids), "response")
        if target_matrix.shape[1] != response_matrix.shape[1]:
            raise ValueError("target and response embeddings must share a width, got "
                             f"{target_matrix.shape[1]} vs {response_matrix.shape[1]}")
        extra = None
        if extra_features is not None:
            extra = np.asarray(extra_features, dtype=np.float32)
            if extra.ndim != 2 or extra.shape[0] != len(self):
                raise ValueError(f"extra_features must be [rows, k] with {len(self)} "
                                 f"rows, got {extra.shape}")
            if not np.all(np.isfinite(extra)):
                raise ValueError("extra_features must be finite; a missing prior is "
                                 "encoded as a 0 column plus a support flag, not NaN")
        selection = (np.arange(len(self)) if indices is None
                     else np.asarray(indices, dtype=np.int64))
        embedding = target_matrix.shape[1]
        canonical = 2 * embedding + 1 + len(self.contexts)
        extra_width = 0 if extra is None else extra.shape[1]
        width = canonical + extra_width
        out = np.empty((selection.size, width), dtype=np.float32)
        step = int(chunk_size or selection.size or 1)
        for start in range(0, selection.size, step):
            rows = selection[start:start + step]
            block = out[start:start + step]
            block[:, :embedding] = target_matrix[self.target_index[rows]]
            block[:, embedding:2 * embedding] = response_matrix[self.response_index[rows]]
            block[:, 2 * embedding] = self.ref_mean[rows]
            block[:, 2 * embedding + 1:canonical] = self.context_one_hot(rows)
            if extra is not None:
                block[:, canonical:] = extra[rows]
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


def load_de_rows_restricted(de_tables: dict, allowed_targets, *,
                            p_adj_threshold: float = DEFAULT_P_ADJ_THRESHOLD,
                            min_abs_log2fc: float | None = None,
                            batch_size: int = 1_000_000, loader=None) -> dict:
    """Stream the DE tables and keep only rows of ``allowed_targets``.

    Why not ``load_de_rows(max_rows=...)``: that helper reads the **first row group**
    only, and PIE files are ordered by perturbation, so a capped read is a sample of a
    handful of targets and cannot support a comparison. This reader walks every row
    group in batches and drops the other targets **before** a count, a score or a
    metric exists -- a validation-only run never even materialises a test-target row.

    ``loader`` is for tests: ``(path, context)`` yielding dict-of-arrays batches with
    the :data:`cofi_gene.pie_io.DE_COLUMNS`.
    """
    if not de_tables:
        raise ValueError("no DE tables given; downstream needs at least one context")
    allowed = {normalize_symbol(str(value)) for value in allowed_targets}
    if not allowed:
        raise ValueError("load_de_rows_restricted needs at least one allowed target")
    allowed_array = np.asarray(sorted(allowed), dtype=object)
    if loader is None:
        def loader(path, name):          # noqa: ANN001 - local default reader
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=int(batch_size),
                                              columns=list(DE_COLUMNS)):
                yield batch.to_pydict()

    collected = {key: [] for key in ("target", "feature", "context", "ref_mean", "label")}
    per_context: dict = {}
    contexts = tuple(sorted(de_tables))
    rows_scanned = rows_kept = 0
    for name in contexts:
        scanned = kept = positive = 0
        targets_seen: set[str] = set()
        for data in loader(str(de_tables[name]), name):
            table = {column: np.asarray(data[column]) for column in DE_COLUMNS}
            labels = de_labels(table, p_adj_threshold, min_abs_log2fc)
            # Normalise the *unique* targets only: a PIE file has orders of magnitude
            # fewer targets than rows, so the symbol work stays cheap.
            unique, inverse = np.unique(table["target"], return_inverse=True)
            normalised = np.asarray([normalize_symbol(str(value)) for value in unique],
                                    dtype=object)
            keep = np.isin(normalised, allowed_array)[inverse]
            scanned += int(labels.size)
            if not keep.any():
                continue
            kept += int(keep.sum())
            positive += int(labels[keep].sum())
            targets_seen.update(str(value) for value in table["target"][keep])
            collected["target"].append(table["target"][keep])
            collected["feature"].append(table["feature"][keep])
            collected["ref_mean"].append(np.asarray(table["ref_mean"][keep], dtype=np.float32))
            collected["label"].append(labels[keep])
            collected["context"].append(np.asarray([name] * int(keep.sum()), dtype=object))
        rows_scanned += scanned
        rows_kept += kept
        per_context[name] = {
            "source": str(de_tables[name]),
            "n_rows_scanned": scanned, "n_rows_kept": kept,
            "n_positive": positive,
            "positive_rate": (positive / kept) if kept else None,
            "n_targets": len(targets_seen),
            "n_targets_allowed": int(allowed_array.size),
            "reader": "pyarrow iter_batches, dropped before any statistic",
        }
    if rows_kept == 0:
        raise ValueError("no row of an allowed (train/val) target survived in "
                         f"{list(de_tables)}; check the target symbols and the label rule")
    return {
        "target": np.concatenate(collected["target"]),
        "feature": np.concatenate(collected["feature"]),
        "context": np.concatenate(collected["context"]),
        "ref_mean": np.concatenate(collected["ref_mean"]),
        "label": np.concatenate(collected["label"]),
        "contexts": contexts,
        "per_context": per_context,
        "label_rule": {"p_adj_threshold": float(p_adj_threshold),
                       "min_abs_log2fc": min_abs_log2fc},
        "filter": {"allowed_targets": int(allowed_array.size),
                   "rows_scanned": int(rows_scanned), "rows_kept": int(rows_kept)},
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
def logit_of_probability(probabilities) -> np.ndarray:
    """Numeric-stable ``log(p / (1 - p))`` with the recorded clip applied first.

    ``sigmoid(logit_of_probability(p)) == p`` for every probability inside the clip
    (machine precision), so an ordinary frequency score is recoverable. The two
    boundary values are *interpreted* as ``PRIOR_PROBABILITY_CLIP``; the clip range
    is written into every residual-mode record so a reader can see it.
    """
    low, high = PRIOR_PROBABILITY_CLIP
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), low, high)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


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
                 smoothing: float, n_genes: int,
                 empty_context_fallback: str | None = None,
                 overall_positive_rate: float | None = None) -> None:
        self.positives = positives
        self.totals = totals
        self.priors = priors
        self.smoothing = float(smoothing)
        self.n_genes = int(n_genes)
        # Only the out-of-fold prior sets these; ``fit`` keeps its historical
        # definition (an unseen cell line keeps prior 0) untouched.
        self.empty_context_fallback = empty_context_fallback
        self.overall_positive_rate = overall_positive_rate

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

    @classmethod
    def from_counts(cls, positives, totals, smoothing: float = 2.0,
                    empty_context_fallback: str = "overall_positive_rate"
                    ) -> "FrequencyBaseline":
        """Build from pre-counted cells (used by the out-of-fold prior).

        ``fit`` is the *reported* baseline and keeps its documented definition. The
        out-of-fold prior needs one extra rule: a cell line with no fitting rows at
        all has no own positive rate, so this constructor falls back to the **overall
        positive rate of the fitting rows** -- the only rate that is a function of
        those rows alone. The convention is recorded in :meth:`as_dict`.
        """
        if empty_context_fallback != "overall_positive_rate":
            raise ValueError("the only supported empty-context fallback is "
                             f"'overall_positive_rate', got {empty_context_fallback!r}")
        positives = np.asarray(positives, dtype=np.float64)
        totals = np.asarray(totals, dtype=np.float64)
        if positives.shape != totals.shape or positives.ndim != 2:
            raise ValueError("positives and totals must be two [context, gene] arrays "
                             f"of the same shape, got {positives.shape} / {totals.shape}")
        per_context = positives.sum(axis=1)
        context_total = totals.sum(axis=1)
        grand_total = float(context_total.sum())
        overall = float(per_context.sum() / grand_total) if grand_total > 0 else 0.0
        priors = np.where(context_total > 0,
                          per_context / np.maximum(context_total, 1.0), overall)
        return cls(positives=positives, totals=totals, priors=priors,
                   smoothing=smoothing, n_genes=positives.shape[1],
                   empty_context_fallback=empty_context_fallback,
                   overall_positive_rate=overall)

    def score(self, rows: DownstreamRows) -> np.ndarray:
        """Frequency score per row (never reads ``rows.label``)."""
        priors = self.priors[rows.context_index]
        positives = self.positives[rows.context_index, rows.response_index]
        totals = self.totals[rows.context_index, rows.response_index]
        return ((positives + self.smoothing * priors)
                / (totals + self.smoothing)).astype(np.float32)

    def logit_prior(self, rows: DownstreamRows) -> np.ndarray:
        """The fixed prior *logit* per row (``logit(score)``, clipped; label-free)."""
        return logit_of_probability(self.score(rows))

    def as_dict(self) -> dict:
        block = {"kind": "frequency", "smoothing": self.smoothing,
                 "prior_by_context": {name: float(value) for name, value
                                      in enumerate(self.priors)},
                 "n_seen_pairs": int((self.totals > 0).sum())}
        if self.empty_context_fallback is not None:
            block["empty_context_fallback"] = self.empty_context_fallback
            block["overall_positive_rate"] = self.overall_positive_rate
        return block


def _frequency_counts(rows: DownstreamRows, mask) -> tuple[np.ndarray, np.ndarray]:
    """``[context, gene]`` positive and total counts of the selected rows."""
    mask = np.asarray(mask, dtype=bool)
    positives = np.zeros((len(rows.contexts), len(rows.gene_ids)), dtype=np.float64)
    totals = np.zeros_like(positives)
    np.add.at(positives, (rows.context_index[mask], rows.response_index[mask]),
              rows.label[mask].astype(np.float64))
    np.add.at(totals, (rows.context_index[mask], rows.response_index[mask]), 1.0)
    return positives, totals


def out_of_fold_logit_prior(rows: DownstreamRows, masks: dict, n_folds: int = DEFAULT_FOLDS,
                            seed: int = DEFAULT_FOLD_SEED, smoothing: float = 2.0) -> dict:
    """Per-row prior logit: out-of-fold on training targets, full fit elsewhere.

    Why out of fold: a row's own label must not help build its own prior, otherwise
    the residual model starts from a partially supervised base and every later
    comparison against the frequency baseline is optimistic. Training targets are
    split into ``min(n_folds, n_train_targets)`` folds by a **fixed** seed shared by
    every model and every MLP seed of one dataset, and *all* rows of a target (every
    cell line, every response gene) fall into the same fold.

    Counts are kept per fold, so "the other folds" is ``all - fold`` on **counts**;
    the probability is then recomputed with the same two pseudo-counts of shrinkage
    (subtracting two smoothed probabilities would not be the same thing). Nothing
    here multiplies the DE table: only a ``float32`` array of length ``len(rows)``
    and one integer fold index per target are retained.

    Validation/test rows always use the baseline fitted on **all** training targets.
    No validation/test label ever updates a count, a smoothing term or a fallback.
    """
    train_mask = np.asarray(masks["train"], dtype=bool)
    if train_mask.shape != rows.label.shape:
        raise ValueError(f"mask 'train' must have shape {rows.label.shape}, "
                         f"got {train_mask.shape}")
    if not train_mask.any():
        raise ValueError("frequency_residual needs at least one training row")
    train_targets = np.unique(rows.target_index[train_mask])
    if train_targets.size < 2:
        raise ValueError("frequency_residual needs at least two training targets for "
                         f"the out-of-fold prior, got {train_targets.size} "
                         "(plain_mlp does not need them)")
    folds = int(min(int(n_folds), int(train_targets.size)))
    if folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    # Deterministic assignment of *targets* to folds, then mapped onto the rows, so
    # one target can never straddle two folds.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xF01D]))
    order = rng.permutation(int(train_targets.size))
    fold_of_target = np.empty(int(train_targets.size), dtype=np.int64)
    fold_of_target[order] = np.arange(int(train_targets.size)) % folds
    fold_by_gene = np.full(len(rows.gene_ids), -1, dtype=np.int64)
    fold_by_gene[train_targets] = fold_of_target
    fold_per_row = fold_by_gene[rows.target_index]        # -1 outside training targets

    total_positives, total_totals = _frequency_counts(rows, train_mask)
    logit = np.zeros(len(rows), dtype=np.float32)
    fold_sizes: dict[str, int] = {}
    for fold in range(folds):
        mask = train_mask & (fold_per_row == fold)
        fold_sizes[str(fold)] = int(mask.sum())
        if not mask.any():
            continue
        positives, totals = _frequency_counts(rows, mask)
        others = FrequencyBaseline.from_counts(total_positives - positives,
                                               total_totals - totals, smoothing)
        logit[mask] = others.logit_prior(rows.subset(mask))
    full = FrequencyBaseline.from_counts(total_positives, total_totals, smoothing)
    held_out = ~train_mask
    if held_out.any():
        logit[held_out] = full.logit_prior(rows.subset(held_out))
    if not np.all(np.isfinite(logit)):
        raise ValueError("the frequency prior produced a non-finite logit")
    return {
        "logit": logit,
        "fold_per_row": fold_per_row,
        "n_folds": folds,
        "fold_seed": int(seed),
        "smoothing": float(smoothing),
        "probability_clip": [float(value) for value in PRIOR_PROBABILITY_CLIP],
        "train_source": "out_of_fold",
        "val_source": "all_training_targets",
        "test_source": "all_training_targets",
        "empty_context_fallback": "overall_positive_rate_of_fitting_rows",
        "n_train_targets": int(train_targets.size),
        "fold_sizes": fold_sizes,
        "n_held_out_rows": int(held_out.sum()),
        "full_training_baseline": full.as_dict(),
    }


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


# ------------------------------------------- neighbour-corrected frequency baseline
@dataclass(frozen=True)
class NeighborReference:
    """Training-side material of the neighbour correction (query labels never enter).

    ``baseline`` is the reported frequency baseline, fitted on every training row.
    ``profiles[c]`` is ``[n_targets, n_genes]`` with ``positive_count / observed_count``
    per (target, response) cell and ``nan`` where the pair was never measured;
    ``targets[c]`` holds the reference target ids of that cell line **in ascending
    (stable gene-id) order**, and the similarity matrix uses exactly that order, so
    ties are reproducible.
    """

    baseline: FrequencyBaseline
    feature_norm: np.ndarray
    targets: dict
    profiles: dict
    smoothing: float
    stats: dict

    def context_targets(self, context: int) -> np.ndarray | None:
        return self.targets.get(int(context))


def l2_normalise_rows(matrix) -> np.ndarray:
    """Rows scaled to unit L2 norm (float64); a zero-norm row stays all-zero.

    Cosine similarity is a dot product of these rows, so a zero query vector gets
    similarity 0 with every candidate -- it can only lose weight, never gain a
    neighbour.
    """
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"a feature matrix must be [N, D], got {array.shape}")
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    scaled = np.zeros_like(array)
    np.divide(array, norm, out=scaled, where=norm > 0)
    return scaled


def build_neighbor_reference(train_rows: DownstreamRows, features,
                             smoothing: float = 2.0) -> NeighborReference:
    """Response spectra of the training targets, one table per cell line.

    ``train_rows`` must hold training rows only. The reported frequency baseline is
    fitted here with :meth:`FrequencyBaseline.fit` on an all-true mask (same counts,
    same two pseudo-counts of shrinkage -- no second smoothing implementation), and
    each ``(target, cell line, response)`` cell becomes ``positive_count /
    observed_count``: one positive -> 1, one negative -> 0, one of each -> 0.5, never
    measured -> ``nan``. ``features`` is ``dataset.X`` in the project gene order and
    is only L2-normalised; NaN/Inf is rejected instead of being turned into a zero
    vector.
    """
    if len(train_rows) == 0:
        raise ValueError("build_neighbor_reference needs at least one training row")
    n_genes = len(train_rows.gene_ids)
    matrix = _as_matrix(features, n_genes, "feature")     # rejects NaN/Inf
    feature_norm = l2_normalise_rows(matrix)
    baseline = FrequencyBaseline.fit(train_rows, np.ones(len(train_rows), dtype=bool),
                                     smoothing=smoothing)
    targets: dict = {}
    profiles: dict = {}
    for context in range(len(train_rows.contexts)):
        cell = train_rows.context_index == context
        if not cell.any():
            continue
        context_targets = np.unique(train_rows.target_index[cell])   # ascending, stable
        position = np.searchsorted(context_targets, train_rows.target_index[cell])
        # Flat bincount instead of np.add.at: the DE table has tens of millions of
        # rows, and one cell index per (target, response) pair sums duplicates.
        flat = (position.astype(np.int64) * n_genes
                + train_rows.response_index[cell].astype(np.int64))
        cells = int(context_targets.size) * n_genes
        observed_count = np.bincount(flat, minlength=cells).reshape(
            context_targets.size, n_genes)
        positive_count = np.bincount(flat,
                                     weights=train_rows.label[cell].astype(np.float64),
                                     minlength=cells).reshape(context_targets.size, n_genes)
        block = np.full((context_targets.size, n_genes), np.nan, dtype=np.float32)
        measured = observed_count > 0
        # ``where=`` keeps the pre-filled nan in every unmeasured cell; dividing by a
        # zero count (or replacing nan by 0 first) would turn "not measured" into a
        # negative vote.
        np.divide(positive_count, observed_count.astype(np.float64, copy=False),
                  out=block, where=measured)
        targets[context] = context_targets
        profiles[context] = block
    stats = {
        "n_train_rows": int(len(train_rows)),
        "n_genes": int(n_genes),
        "smoothing": float(smoothing),
        "contexts": {
            train_rows.contexts[context]: {
                "n_reference_targets": int(targets[context].size),
                "n_measured_cells": int(np.isfinite(profiles[context]).sum()),
            }
            for context in sorted(targets)
        },
    }
    return NeighborReference(baseline=baseline, feature_norm=feature_norm,
                             targets=targets, profiles=profiles,
                             smoothing=float(smoothing), stats=stats)


def _top_neighbors(similarity, k: int):
    """Highest-cosine candidates and ``max(cosine, 0) ** 2`` weights (not renormalised).

    ``argsort`` is stable and the reference columns are in ascending target-id order,
    so equal similarities are broken by that fixed order. Lower weights are not
    scaled up: a query with few or weak neighbours moves less than a strong one.
    """
    similarity = np.asarray(similarity, dtype=np.float64)
    if similarity.ndim != 2:
        raise ValueError(f"similarity must be [Q, N_ref], got {similarity.shape}")
    take = min(int(k), similarity.shape[1])
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :take]
    cosine = np.take_along_axis(similarity, order, axis=1)
    return order, np.square(np.maximum(cosine, 0.0))


def score_neighbor_rows(reference: NeighborReference, val_rows: DownstreamRows, *,
                        query_target_index=None, k: int = DEFAULT_NEIGHBORS,
                        tau: float = DEFAULT_TAU, batch_size: int = 8192,
                        allow_overlap: bool = False):
    """``(p, n, support)`` for the evaluation rows, in ``val_rows`` order.

    ``p`` is :meth:`FrequencyBaseline.score` on these rows, ``n`` adds the neighbours'
    measured responses on top of that same ``p``, and ``support`` is the summed weight
    of the neighbours that actually measured the row's response. ``query_target_index``
    changes **only** which target vector is used for retrieval (that is how the
    shuffled-target control ``S`` is built); the evaluated target ids, responses, cell
    lines and row order always come from ``val_rows``.

    ``allow_overlap=False`` (default) refuses a query target that is also present in the
    reference bank, because that row would retrieve itself. The **shuffled** control is
    the one legitimate exception: its query targets are a fixed-point-free permutation,
    so a deranged target may coincide with *another* bank member, which is exactly the
    information we want to destroy. Pass ``allow_overlap=True`` only for that control.

    Neighbours are retrieved once per ``(query target, cell line)`` -- never per
    response -- and rows are processed in batches, so the temporary neighbour array is
    ``[batch_size, k]`` instead of ``[n_queries, k, n_genes]``.
    """
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if float(tau) <= 0.0:
        # tau == 0 would divide by zero exactly at the "no usable neighbour" case.
        raise ValueError(f"tau must be > 0, got {tau}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    p = reference.baseline.score(val_rows).astype(np.float64)
    n = p.copy()
    support = np.zeros(len(val_rows), dtype=np.float64)
    if len(val_rows) == 0:
        return p, n, support
    query = (val_rows.target_index if query_target_index is None
             else np.asarray(query_target_index, dtype=np.int64).reshape(-1))
    if query.size != len(val_rows):
        raise ValueError(f"query_target_index must have {len(val_rows)} entries, "
                         f"got {query.size}")
    if int(query.min()) < 0 or int(query.max()) >= reference.feature_norm.shape[0]:
        raise ValueError("query_target_index points outside the feature matrix")

    for context in np.unique(val_rows.context_index):
        context = int(context)
        row_index = np.flatnonzero(val_rows.context_index == context)
        context_targets = reference.context_targets(context)
        if context_targets is None or context_targets.size == 0:
            continue                       # no bank here: the prediction stays exactly P
        query_targets = np.unique(query[row_index])
        overlap = np.intersect1d(query_targets, context_targets)
        if overlap.size and not allow_overlap:
            raise ValueError(
                "training and validation targets overlap in the reference bank "
                f"({overlap[:5].tolist()}); refusing to score a self-retrieving target "
                "(pass allow_overlap=True only for the shuffled-target control)")
        similarity = (reference.feature_norm[query_targets]
                      @ reference.feature_norm[context_targets].T)
        order, weight = _top_neighbors(similarity, k)
        position = np.searchsorted(query_targets, query[row_index])
        profiles = reference.profiles[context]
        for start in range(0, row_index.size, int(batch_size)):
            vi = row_index[start:start + int(batch_size)]
            rows_position = position[start:start + int(batch_size)]
            neighbour = order[rows_position]                  # [B, K]
            rows_weight = weight[rows_position]               # [B, K]
            response = val_rows.response_index[vi]
            local = profiles[neighbour, response[:, None]]     # [B, K]
            measured = np.isfinite(local)
            denominator = np.sum(rows_weight * measured, axis=1, dtype=np.float64)
            hit = np.sum(rows_weight * np.where(measured, local, 0.0), axis=1,
                         dtype=np.float64)
            support[vi] = denominator
            # denominator == 0 returns ``p`` exactly: the numerator is 0 as well.
            n[vi] = p[vi] + (hit - denominator * p[vi]) / (float(tau) + denominator)
    return p, n, support
#: Columns of :func:`neighbor_prior_features`, in order. ``supported`` is a 0/1 flag
#: so a row with no measured neighbour is representable without a NaN in the MLP input.
NEIGHBOR_FEATURE_COLUMNS = ("p", "n", "n_minus_p", "supported")


def neighbor_prior_features(rows: DownstreamRows, masks: dict, features, *,
                            k: int = DEFAULT_NEIGHBORS, tau: float = DEFAULT_TAU,
                            smoothing: float = 2.0, n_folds: int = DEFAULT_FOLDS,
                            fold_seed: int = DEFAULT_FOLD_SEED,
                            batch_size: int = 8192, query_target_index=None) -> dict:
    """Per-row neighbour-prior columns for the residual head (``--residual-features``).

    The midterm results had two separate positives that were never combined: the
    frequency prior plus a residual MLP (``+0.0067`` test per-target AP) and the
    retrieval-augmented prior on validation (``+0.0324``), both built on the same
    feature space. This function makes the retrieval signal an **input column** of the
    residual MLP instead of a separate scorer: ``[p, n, n - p, supported]`` per row.

    Leakage contract -- every row is scored by a bank that does **not** contain its own
    target:

    * validation and test rows use the full training bank
      (``split_masks`` already guarantees disjoint target groups);
    * training rows are scored **out-of-fold**: the training targets are split into
      ``n_folds`` groups with the fixed ``fold_seed``, and each group is scored by a
      bank built from the other folds. ``score_neighbor_rows`` refuses an overlapping
      query target, so a self-retrieval cannot slip through silently.

    Unmeasured cells abstain inside the scorer (``nan``), and a row with no supporting
    neighbour keeps ``n = p`` with ``supported = 0``, so nothing is turned into a
    spurious negative vote. The cost is ``n_folds + 1`` reference builds, each one a
    ``[n_targets, n_genes]`` table per cell line.

    ``query_target_index`` is the **shuffled-target control**: a per-row array of query
    target ids (normally ``permute_target_assignment(rows, all_rows, seed)``). Labels,
    rows and banks stay exactly as they are; only the vector used to *retrieve* is
    replaced, so the columns answer "how much of this signal is the correct target
    pairing?". Because a deranged target may coincide with another bank member, the
    scorer runs with ``allow_overlap=True`` in that mode -- a fixed-point-free
    permutation still guarantees no row retrieves its own target.
    """
    query = None
    if query_target_index is not None:
        query = np.asarray(query_target_index, dtype=np.int64).reshape(-1)
        if query.size != len(rows):
            raise ValueError(f"query_target_index must have {len(rows)} entries, "
                             f"got {query.size}")
        if int(query.min()) < 0 or int(query.max()) >= len(rows.gene_ids):
            raise ValueError("query_target_index points outside the gene order")
    train_mask = _checked_mask(rows, masks["train"], "train")
    if not train_mask.any():
        raise ValueError("neighbor_prior_features needs at least one training row")
    folds = int(n_folds)
    if folds < 2:
        raise ValueError("n_folds must be >= 2 (a single fold would retrieve from the "
                         "query target itself)")
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if float(tau) <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    out = np.zeros((len(rows), len(NEIGHBOR_FEATURE_COLUMNS)), dtype=np.float32)
    filled = np.zeros(len(rows), dtype=bool)

    def _write(mask, p, n, support) -> None:
        block = out[mask]
        block[:, 0] = p
        block[:, 1] = n
        block[:, 2] = n - p
        block[:, 3] = (support > 0).astype(np.float32)
        out[mask] = block
        filled[mask] = True

    reference = build_neighbor_reference(rows.subset(train_mask), features,
                                         smoothing=float(smoothing))
    for name in ("val", "test"):
        if name not in masks:
            continue
        mask = _checked_mask(rows, masks[name], name)
        if not mask.any():
            continue
        p, n, support = score_neighbor_rows(
            reference, rows.subset(mask), k=int(k), tau=float(tau),
            batch_size=int(batch_size),
            query_target_index=(None if query is None else query[mask]),
            allow_overlap=(query is not None))
        _write(mask, p, n, support)
    del reference                 # free the [n_targets, n_genes] tables before the folds

    train_targets = np.unique(rows.target_index[train_mask])
    if train_targets.size < folds:
        raise ValueError(f"neighbor_prior_features needs at least {folds} training "
                         f"targets, got {train_targets.size}")
    rng = np.random.default_rng(int(fold_seed))
    shuffled = train_targets[rng.permutation(train_targets.size)]
    fold_stats = []
    for fold in range(folds):
        held = np.sort(shuffled[fold::folds])
        fold_mask = train_mask & np.isin(rows.target_index, held)
        rest = train_mask & ~fold_mask
        if not fold_mask.any() or not rest.any():
            fold_stats.append({"fold": fold, "n_targets": int(held.size), "rows": 0})
            continue
        fold_reference = build_neighbor_reference(rows.subset(rest), features,
                                                  smoothing=float(smoothing))
        p, n, support = score_neighbor_rows(
            fold_reference, rows.subset(fold_mask), k=int(k), tau=float(tau),
            batch_size=int(batch_size),
            query_target_index=(None if query is None else query[fold_mask]),
            allow_overlap=(query is not None))
        _write(fold_mask, p, n, support)
        fold_stats.append({"fold": fold, "n_targets": int(held.size),
                           "rows": int(fold_mask.sum())})
        del fold_reference

    if not filled.all():
        raise RuntimeError(f"{int((~filled).sum())} rows were left unscored; every row "
                           "must belong to exactly one of train/val/test")
    return {
        "features": out,
        "columns": list(NEIGHBOR_FEATURE_COLUMNS),
        "k": int(k),
        "tau": float(tau),
        "smoothing": float(smoothing),
        "n_folds": folds,
        "fold_seed": int(fold_seed),
        "folds": fold_stats,
        "rows": int(len(rows)),
        "query": ("swapped" if query is not None else "target"),
        "fraction_supported": float(out[:, 3].mean()) if len(rows) else None,
        "mean_n_minus_p": float(out[:, 2].mean()) if len(rows) else None,
    }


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


def _build_residual_mlp(width: int, hidden, dropout: float):
    """Residual MLP whose last layer starts at **zero**.

    ``final_logit = prior_logit + mlp(features)``; with a zero last layer the residual
    is exactly 0, so epoch 0 reproduces the frequency baseline's ordering. The prior
    is added after the network, so it is a fixed offset and receives no gradient.
    Defined inside the factory so this module still imports without torch.
    """
    torch = _require_torch()
    import torch.nn as nn

    class _PriorResidual(nn.Module):
        """``prior_logit + residual_mlp(features)`` (training and scoring alike)."""

        def __init__(self, mlp: nn.Module) -> None:
            super().__init__()
            self.mlp = mlp

        def forward(self, features, prior_logit=None):
            if prior_logit is None:
                raise ValueError("the frequency-residual model needs the per-row "
                                 "prior logit; use score_rows(..., prior_logit=...)")
            return prior_logit.reshape(-1) + self.mlp(features).reshape(-1)

    mlp = _build_mlp(width, hidden, dropout)
    last = [module for module in mlp if isinstance(module, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return _PriorResidual(mlp)


def _forward_logits(model, inputs, prior=None):
    """One composition rule for training *and* scoring (never prior-only)."""
    output = model(inputs) if prior is None else model(inputs, prior)
    return output.reshape(-1)


def _checked_prior(prior_logit, rows: DownstreamRows) -> np.ndarray | None:
    """Validate the per-row prior array (``None`` in ``plain_mlp`` mode)."""
    if prior_logit is None:
        return None
    prior = np.asarray(prior_logit, dtype=np.float32).reshape(-1)
    if prior.size != len(rows):
        raise ValueError(f"prior_logit must have one entry per row ({len(rows)}), "
                         f"got {prior.size}")
    if not np.all(np.isfinite(prior)):
        raise ValueError("prior_logit contains non-finite values")
    return prior


def _checked_mask(rows: DownstreamRows, mask, name: str):
    array = np.asarray(mask, dtype=bool)
    if array.shape != rows.label.shape:
        raise ValueError(f"mask {name!r} must have shape {rows.label.shape}, "
                         f"got {array.shape}")
    return array


def score_rows(model, rows: DownstreamRows, mask, target_matrix, response_matrix,
               batch_size: int = 65536, device: str = "cpu",
               prior_logit=None, extra_features=None) -> np.ndarray:
    """Logits for the selected rows (``no_grad``; upstream weights stay frozen).

    ``prior_logit`` is the per-row fixed offset required by the
    ``frequency_residual`` model; it is indexed by the same ``rows`` positions the
    design matrix uses, so a permuted-target control keeps each row's *real*
    (cell line, response gene) prior. ``extra_features`` is the optional per-row
    block produced by :func:`neighbor_prior_features`; it must be the same array the
    model was trained with, otherwise the input width would silently differ.
    """
    torch = _require_torch()
    prior = _checked_prior(prior_logit, rows)
    indices = np.flatnonzero(_checked_mask(rows, mask, "score"))
    if indices.size == 0:
        return np.zeros(0, dtype=np.float32)
    model.eval()
    out = np.empty(indices.size, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, indices.size, int(batch_size)):
            block = indices[start:start + int(batch_size)]
            features = rows.design_matrix(target_matrix, response_matrix,
                                          indices=block,
                                          extra_features=extra_features)
            tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
            prior_block = (None if prior is None else
                           torch.as_tensor(prior[block], dtype=torch.float32,
                                           device=device))
            logits = _forward_logits(model, tensor, prior_block)
            out[start:start + block.size] = logits.cpu().numpy()
    return out


def train_mlp(rows: DownstreamRows, masks: dict, target_matrix, response_matrix, *,
              hidden=(128, 64), lr: float = 1e-3, epochs: int = 12, patience: int = 3,
              batch_size: int = 65536, dropout: float = 0.0, seed: int = 42,
              device: str = "cpu", verbose: bool = False,
              downstream_mode: str = "plain_mlp", prior_logit=None,
              extra_features=None) -> dict:
    """Train the shared downstream MLP on frozen embeddings.

    Model selection uses the **validation macro per-target AP**, never the test
    split; the test split is scored once by the caller after this returns. The
    optimizer/regularisation budget is small on purpose: it must be identical for
    every B0-B7 embedding, otherwise the comparison measures tuning, not
    representations.

    ``downstream_mode="frequency_residual"`` turns the same MLP into a residual on
    top of the fixed frequency prior (``final_logit = prior_logit + mlp(...)``, at
    training *and* scoring time). Its last layer starts at zero, so **epoch 0** is a
    real candidate: the freshly initialised model is scored on the validation split
    and kept unless a later epoch is strictly better (ties keep the earlier state).
    Without that, a first epoch that happens to be worse would force the model to
    abandon the baseline it started from.

    ``extra_features`` (``[rows, k]``, optional) appends the per-row neighbour prior
    of :func:`neighbor_prior_features` to the design matrix, i.e. the retrieval signal
    becomes an input column of the residual instead of a separate scorer. It defaults
    to ``None``, so every existing call keeps its exact feature width and arithmetic.
    """
    torch = _require_torch()
    import torch.nn.functional as F

    if downstream_mode not in DOWNSTREAM_MODES:
        raise ValueError(f"downstream_mode must be one of {DOWNSTREAM_MODES}, "
                         f"got {downstream_mode!r}")
    residual = downstream_mode == "frequency_residual"
    prior = _checked_prior(prior_logit, rows)
    if residual and prior is None:
        raise ValueError("frequency_residual needs prior_logit (out-of-fold on the "
                         "training targets, full training fit elsewhere)")
    if not residual and prior is not None:
        raise ValueError("prior_logit is only used by frequency_residual; plain_mlp "
                         "would silently ignore it")

    train_mask = _checked_mask(rows, masks["train"], "train")
    val_mask = _checked_mask(rows, masks["val"], "val")
    if not train_mask.any():
        raise ValueError("no training rows: check the target split")
    width = rows.design_matrix(target_matrix, response_matrix, indices=[0],
                               extra_features=extra_features).shape[1]
    torch.manual_seed(int(seed))
    build = _build_residual_mlp if residual else _build_mlp
    model = build(width, hidden, dropout).to(torch.device(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))

    train_indices = np.flatnonzero(train_mask)
    generator = torch.Generator().manual_seed(int(seed))
    history: list[dict] = []
    best = {"epoch": 0, "val_macro_ap": float("-inf"), "state": None}
    epoch0_val_ap = None
    stale = 0
    batch = max(1, int(batch_size))

    def validation_scores():
        if not val_mask.any():
            return None
        return score_rows(model, rows, val_mask, target_matrix, response_matrix,
                          batch_size=batch, device=device,
                          prior_logit=(prior if residual else None),
                          extra_features=extra_features)

    if residual and val_mask.any():
        # Epoch 0 is the frequency baseline itself (zero residual). It is scored
        # *before* any update and participates in the selection.
        scores = validation_scores()
        epoch0_val_ap = per_target_ap(rows.subset(val_mask), scores)["macro_target_ap"]
        best = {"epoch": 0, "val_macro_ap": epoch0_val_ap,
                "state": {key: value.detach().clone()
                          for key, value in model.state_dict().items()}}
        history.append({"epoch": 0, "val_macro_ap": epoch0_val_ap,
                        "note": "initial state: residual is exactly the prior"})

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = train_indices[torch.randperm(train_indices.size, generator=generator).numpy()]
        total_loss, seen = 0.0, 0
        for start in range(0, order.size, batch):
            block = order[start:start + batch]
            features = rows.design_matrix(target_matrix, response_matrix,
                                          indices=block,
                                          extra_features=extra_features)
            inputs = torch.as_tensor(features, dtype=torch.float32, device=device)
            labels = torch.as_tensor(rows.label[block].astype(np.float32), device=device)
            prior_block = (None if prior is None else
                           torch.as_tensor(prior[block], dtype=torch.float32,
                                           device=device))
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                _forward_logits(model, inputs, prior_block), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * block.size
            seen += block.size
        record = {"epoch": epoch, "train_loss": total_loss / max(seen, 1)}
        val_ap = None
        if val_mask.any():
            scores = validation_scores()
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
            "extra_feature_width": (0 if extra_features is None else
                                    int(np.asarray(extra_features).shape[1])),
            "params": int(sum(parameter.numel() for parameter in model.parameters())),
            "downstream_mode": downstream_mode,
            "epoch0_val_macro_ap": epoch0_val_ap,
            "budget": {"epochs": int(epochs), "patience": int(patience),
                       "batch_size": batch, "lr": float(lr),
                       "hidden": [int(size) for size in hidden],
                       "dropout": float(dropout), "seed": int(seed)}}
