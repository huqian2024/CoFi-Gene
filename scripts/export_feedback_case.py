#!/usr/bin/env python3
"""Export one local graph-feedback case (B6/B7) for the Week 7 case figure.

    python scripts/export_feedback_case.py \\
        --checkpoint runs/week7/stage1/s1_b7_xfer_drop00_adj_seed42/model.pt \\
        --dataset data/processed/real_v1_1 --channel A --top-k 12 \\
        --out runs/week7/case_b7_A.json

The numbers are produced by the same feedback formula the model trains with
(``cofi_gene.models.feedback.feedback_weights``) on the encoder graph the model is
allowed to see. Nothing is trained or written back to the dataset; the output JSON
is the input of ``scripts/make_figures.py --kind feedback``.

``--focus-genes`` restricts the case to edges incident to those symbols, which is
what a report figure normally wants (otherwise the top-|Δw| edges may come from
four unrelated corners of the graph).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without installation
    sys.path.insert(0, str(ROOT / "src"))

from cofi_gene.dataset import CoFiDataset  # noqa: E402
from cofi_gene.manifest import git_commit, sha256_file, utc_timestamp  # noqa: E402

# ``cofi_gene.evaluate`` / ``feedback_report`` pull in torch only when their
# functions run, and are imported inside ``main()`` for the same reason: this
# module must stay importable (``--help``, tests) on a torch-less CI job.


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="model.pt of a B6/B7 run")
    parser.add_argument("--dataset", required=True, help="processed dataset directory")
    parser.add_argument("--channel", default="A", help="channel to report (default A)")
    parser.add_argument("--top-k", type=int, default=12,
                        help="keep this many largest |Δw| edges (default 12)")
    parser.add_argument("--focus-genes", nargs="+", default=None,
                        help="only keep edges incident to these gene symbols")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--protocol", default=None,
                        help="optional visibility protocol to apply before reporting")
    parser.add_argument("--edge-removal-mode", default=None,
                        help="optional edge-removal mode to apply before reporting")
    parser.add_argument("--edge-drop-fraction", type=float, default=None)
    parser.add_argument("--out", required=True, help="output JSON path")
    args = parser.parse_args(argv)

    from cofi_gene.evaluate import prepare_checkpoint_inputs
    from cofi_gene.feedback_report import feedback_edge_table

    dataset = CoFiDataset.load(args.dataset)
    # One shared preparation path (same one Stage 3 and the M6 export use): the
    # checkpoint's own protocol, its non-persistent gene shuffle and the channel
    # encodings it may read. Building them here again would let the case describe a
    # different graph than the training forward pass.
    prepared = prepare_checkpoint_inputs(
        dataset, args.checkpoint, device=args.device, protocol=args.protocol,
        edge_removal_mode=args.edge_removal_mode,
        edge_drop_fraction=args.edge_drop_fraction)
    model = prepared["model"]
    perturbed = prepared["dataset"]
    case = feedback_edge_table(model, prepared["x"], args.channel,
                               perturbed.num_nodes, gene_ids=perturbed.gene_ids,
                               top_k=args.top_k, focus_genes=args.focus_genes)
    npz = Path(args.dataset) / "dataset.npz"
    payload = {
        "created_at": utc_timestamp(),
        "git_commit": git_commit(),
        "checkpoint": str(args.checkpoint),
        "model": model.name,
        "model_implementation": prepared["implementation"],
        "feedback_input": case.get("feedback_input"),
        "alpha": case["alpha"],
        "margin": case["margin"],
        "dataset": {"processed_dir": str(args.dataset),
                    "sha256": sha256_file(npz) if npz.exists() else None},
        "protocol": {
            "visibility_protocol": prepared["protocol"],
            "edge_removal_mode": prepared["edge_removal_mode"],
            "edge_drop_fraction": prepared["edge_drop_fraction"],
            "drop_channels": prepared["drop_channels"],
            "restored_from_checkpoint": True,
            "overrides": prepared["overrides"],
            "reproduces_checkpoint": prepared["reproduces_checkpoint"],
            "misalign_cross_view": prepared["misalign_cross_view"],
        },
        "case": case,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")

    summary = case["summary"]
    print(f"[feedback-case] model={model.name} channel={args.channel} "
          f"selected={summary['num_selected_edges']}/"
          f"{summary['num_candidate_edges']} "
          f"up={summary['num_up']} down={summary['num_down']} "
          f"max|Δw|={summary['max_abs_delta']:.4f} "
          f"(α={case['alpha']}, m={case['margin']})")
    print(f"[feedback-case] wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
