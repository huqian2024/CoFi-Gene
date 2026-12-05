"""YAML configuration loading with ``base:`` inheritance and strict validation.

A run must be reproducible from one file, so validation is strict: unknown keys
raise instead of being silently ignored, and every value that ends up in the run
log is explicitly named here.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

__all__ = ["DEFAULTS", "load_config", "validate_config", "dump_config", "resolved_config_hash",
           "MODEL_IMPLEMENTATIONS", "SOURCE_SPECIFIC_IMPLEMENTATION"]

DEFAULTS: dict = {
    "model": {
        "name": "b3",
        "hidden_dim": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "channels": ["A", "B"],
        "fusion_dim": 128,
        "edge_head": "dot",
    },
    "optim": {
        "lr": 0.01,
        "weight_decay": 0.0,
        "epochs": 200,
        "negatives_ratio": 1.0,
        "eval_every": 10,
        "early_stop_patience": 50,
        "grad_clip": 5.0,
    },
    "data": {
        "processed_dir": "data/processed/synthetic_v1",
        "weight_mode": "none",
    },
    "runtime": {
        "seed": 42,
        "device": "cpu",
        "out_dir": "runs",
        "run_name": None,
        "log_every": 10,
    },
}

_ALLOWED = {
    "model": {"name", "hidden_dim", "num_layers", "dropout", "channels", "fusion_dim",
              "edge_head",
              # Optional Week 3 keys (B5). They are deliberately *not* in DEFAULTS:
              # keeping them out means the resolved B0-B4 configs - and therefore
              # their run names and recorded hashes - stay unchanged.
              "attention_heads", "attention_dropout", "attention_residual",
              # Optional Week 4 keys (B6/B7 one-step edge-weight feedback). Same
              # rule: absent from DEFAULTS so B0-B5 hashes are untouched.
              "feedback_alpha", "feedback_margin",
              # Optional model-semantics key (Task A): ``legacy`` (default when
              # absent) or ``source_specific_v2``. Absent from DEFAULTS so every
              # recorded config hash of the legacy runs stays reproducible.
              "implementation"},
    "optim": {"lr", "weight_decay", "epochs", "negatives_ratio", "eval_every",
              "early_stop_patience", "grad_clip"},
    "data": {"processed_dir", "weight_mode",
             # Optional Week 5 (M5) perturbation keys. Deliberately absent from
             # DEFAULTS so every B0-B7 config hash, run name and metrics.json
             # stays byte-identical unless an experiment explicitly opts in.
             "edge_drop_fraction", "mask_other_view", "misalign_cross_view",
             # Optional M5.1 protocol keys (same rule: never in DEFAULTS).
             "visibility_protocol", "edge_removal_mode", "drop_channels"},
    "runtime": {"seed", "device", "out_dir", "run_name", "log_every"},
}

MODEL_NAMES = ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")
CHANNEL_SETS = {
    "b0": ("A", "B"),   # feature baseline: evaluated on both graphs, no message passing
    "b1": ("A",),
    "b2": ("B",),
    "b3": ("A", "B"),
    "b4": ("A", "B"),
    "b5": ("A", "B"),
    "b6": ("A", "B"),
    "b7": ("A", "B"),
}

#: Models with a real cross-view interaction: the only place where the Week 5
#: gene-correspondence shuffle (``data.misalign_cross_view``) is meaningful.
#: B0 has no fusion and B1/B2 encode a single view. Defined here (not imported
#: from ``cofi_gene.models``) to avoid a circular import.
CROSS_VIEW_MODELS = ("b3", "b4", "b5", "b6", "b7")

#: Model implementation revisions. ``legacy`` is every run recorded before the
#: source-specific revision (and the default, so B0-B7 keep their semantics);
#: ``source_specific_v2`` is the version in which B4-B7 hand each channel head its
#: own representation and B6/B7 fuse *before* the feedback reweighting. The name is
#: deliberately not the server branch name: this is a re-implementation, not the
#: server artefact (see ``docs/STATUS.md``).
MODEL_IMPLEMENTATIONS = ("legacy", "source_specific_v2")
SOURCE_SPECIFIC_IMPLEMENTATION = "source_specific_v2"
#: Only the fused models have a per-source representation to read out.
SOURCE_IMPLEMENTATION_MODELS = ("b4", "b5", "b6", "b7")


#: M5.1 protocol names. Kept as literals here (like ``CROSS_VIEW_MODELS``) to keep
#: ``cofi_gene.config`` free of a data-layer import; ``tests/test_m5_1_protocols.py``
#: asserts they are identical to ``cofi_gene.protocols`` / ``cofi_gene.perturbation``.
VISIBILITY_PROTOCOLS = ("cross_view_transfer", "dual_view_strict_holdout")
EDGE_REMOVAL_MODES = ("adjacency", "supervision_aware")


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load ``path`` (following an optional ``base:`` chain) and merge defaults."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    base_path = loaded.pop("base", None)
    config = DEFAULTS
    if base_path:
        config = load_config((path.parent / base_path).resolve(), None)
    config = _deep_merge(config, loaded)
    if overrides:
        config = _deep_merge(config, overrides)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    """Strictly check structure and value ranges; raise ``ValueError`` otherwise."""
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    unknown_sections = set(config) - set(_ALLOWED)
    if unknown_sections:
        raise ValueError(f"unknown config section(s): {sorted(unknown_sections)}")
    for section, allowed in _ALLOWED.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"section {section!r} must be a mapping")
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown key(s) in {section}: {sorted(unknown)}")

    model = config["model"]
    if model["name"] not in MODEL_NAMES:
        raise ValueError(f"model.name must be one of {MODEL_NAMES}, got {model['name']!r}")
    expected_channels = CHANNEL_SETS[model["name"]]
    if tuple(model["channels"]) != expected_channels:
        raise ValueError(f"model {model['name']} uses channels {expected_channels}, "
                         f"config says {tuple(model['channels'])}")
    for key in ("hidden_dim", "num_layers", "fusion_dim"):
        if not isinstance(model[key], int) or model[key] <= 0:
            raise ValueError(f"model.{key} must be a positive int")
    if not 0.0 <= float(model["dropout"]) < 1.0:
        raise ValueError("model.dropout must be in [0, 1)")
    if model["edge_head"] not in ("dot", "mlp"):
        raise ValueError("model.edge_head must be 'dot' or 'mlp'")
    # Optional Week 3 keys: validated only when present (see _ALLOWED comment).
    if "attention_heads" in model:
        heads = model["attention_heads"]
        if not isinstance(heads, int) or heads < 1:
            raise ValueError("model.attention_heads must be a positive int")
        if model["hidden_dim"] % heads:
            raise ValueError(f"model.hidden_dim ({model['hidden_dim']}) must be divisible "
                             f"by model.attention_heads ({heads})")
    if "attention_dropout" in model and model["attention_dropout"] is not None:
        if not 0.0 <= float(model["attention_dropout"]) < 1.0:
            raise ValueError("model.attention_dropout must be in [0, 1)")
    if "attention_residual" in model and model["attention_residual"] is not None:
        if not isinstance(model["attention_residual"], bool):
            raise ValueError("model.attention_residual must be true or false")
    # Optional Week 4 keys (B6/B7 feedback): validated only when present.
    if "feedback_alpha" in model:
        alpha = float(model["feedback_alpha"])
        if alpha < 0.0:
            raise ValueError("model.feedback_alpha must be >= 0 (0 disables the update)")
    if "feedback_margin" in model:
        margin = float(model["feedback_margin"])
        if not 0.0 <= margin <= 1.0:
            raise ValueError("model.feedback_margin must be in [0, 1]")

    # Optional model-semantics key: validated only when present, so every config
    # without it resolves exactly as before.
    if "implementation" in model:
        implementation = model["implementation"]
        if implementation not in MODEL_IMPLEMENTATIONS:
            raise ValueError(f"model.implementation must be one of "
                             f"{MODEL_IMPLEMENTATIONS}, got {implementation!r}")
        if implementation != "legacy" and model["name"] not in SOURCE_IMPLEMENTATION_MODELS:
            raise ValueError(f"model.implementation={implementation!r} only applies to "
                             f"{SOURCE_IMPLEMENTATION_MODELS}, got model "
                             f"{model['name']!r}")
        # The v2 attention route needs its own-view residual; switching it off would
        # silently drop the source-specific term the read-out is built on.
        if implementation != "legacy" and model.get("attention_residual") is False:
            raise ValueError("model.implementation=source_specific_v2 requires "
                             "model.attention_residual to stay on (drop the key or "
                             "set it to true)")
    optim = config["optim"]
    if float(optim["lr"]) <= 0:
        raise ValueError("optim.lr must be > 0")
    if float(optim["weight_decay"]) < 0:
        raise ValueError("optim.weight_decay must be >= 0")
    if int(optim["epochs"]) < 1:
        raise ValueError("optim.epochs must be >= 1")
    if float(optim["negatives_ratio"]) <= 0:
        raise ValueError("optim.negatives_ratio must be > 0")
    if float(optim["grad_clip"]) < 0:
        raise ValueError("optim.grad_clip must be >= 0")

    if config["data"]["weight_mode"] not in ("none", "minmax"):
        raise ValueError("data.weight_mode must be 'none' or 'minmax'")
    # Optional Week 5 (M5) keys: validated only when present (see _ALLOWED).
    data = config["data"]
    if "edge_drop_fraction" in data and data["edge_drop_fraction"] is not None:
        fraction = float(data["edge_drop_fraction"])
        if not 0.0 <= fraction < 1.0:
            raise ValueError("data.edge_drop_fraction must be in [0, 1)")
    if "mask_other_view" in data and not isinstance(data["mask_other_view"], bool):
        raise ValueError("data.mask_other_view must be true or false")
    if "misalign_cross_view" in data:
        if not isinstance(data["misalign_cross_view"], bool):
            raise ValueError("data.misalign_cross_view must be true or false")
        if data["misalign_cross_view"] and model["name"] not in CROSS_VIEW_MODELS:
            raise ValueError(f"data.misalign_cross_view needs a cross-view model "
                             f"{CROSS_VIEW_MODELS}, got {model['name']!r}")
    # Optional M5.1 protocol keys: validated only when present.
    if data.get("visibility_protocol") is not None:
        if data["visibility_protocol"] not in VISIBILITY_PROTOCOLS:
            raise ValueError(f"data.visibility_protocol must be one of "
                             f"{VISIBILITY_PROTOCOLS}, got {data['visibility_protocol']!r}")
        if "mask_other_view" in data:
            strict = data["visibility_protocol"] == "dual_view_strict_holdout"
            if bool(data["mask_other_view"]) != strict:
                raise ValueError("data.mask_other_view conflicts with "
                                 "data.visibility_protocol; use only visibility_protocol")
    if data.get("edge_removal_mode") is not None:
        if data["edge_removal_mode"] not in EDGE_REMOVAL_MODES:
            raise ValueError(f"data.edge_removal_mode must be one of {EDGE_REMOVAL_MODES}, "
                             f"got {data['edge_removal_mode']!r}")
    if data.get("drop_channels") is not None:
        drop = data["drop_channels"]
        if not isinstance(drop, (list, tuple)) or not drop:
            raise ValueError("data.drop_channels must be a non-empty list of channel names")
        unknown = [name for name in drop if name not in ("A", "B")]
        if unknown:
            raise ValueError(f"data.drop_channels has unknown channel(s) {unknown}")
        if not any(name in model["channels"] for name in drop):
            raise ValueError(f"data.drop_channels must include a channel used by "
                             f"{model['name']} (channels={tuple(model['channels'])})")
    if not str(config["data"]["processed_dir"]):
        raise ValueError("data.processed_dir must not be empty")
    if not str(config["runtime"]["out_dir"]):
        raise ValueError("runtime.out_dir must not be empty")


def dump_config(config: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def resolved_config_hash(config: dict) -> str:
    """Short stable hash of the fully resolved config (used in run names)."""
    import hashlib

    payload = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]
