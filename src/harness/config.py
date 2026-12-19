"""Harness settings from a YAML file, plus the checks and fingerprints that go with them."""

from pathlib import Path

import yaml

from src import runs

ROOT = Path(__file__).resolve().parents[2]
STAGE = "06_harness"
OUT = ROOT / "runs" / "harness"
CLAIM_SPLITS = ("dev", "script_holdout", "script_holdout_v2")  # have labels, so they get a model run
VARIANT_SPLITS = ("name_variants_dev", "name_variants_current_dev")  # retrieval only
SPLITS = CLAIM_SPLITS + VARIANT_SPLITS  # test is not a member, so no code path can load it
RETRIEVERS = ("dense", "bm25", "hybrid", "hybrid_page")
RETRIEVAL_SOURCES = ("saved", "live")
METRIC_GROUPS = ("classification", "retrieval", "citations")
KEYS = ("corpus", "retriever", "matcher", "embed_model", "k_retrieve", "k_prompt", "prompt", "provider", "model",
        "retrieval_source", "metrics")
OPTIONAL_KEYS = ("stat_tool", "router_prompt")  # left out of older configs so their run hashes do not move


def load(path, **overrides):
    """The config as a dict, with any non-None overrides applied, and checked."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.update({key: value for key, value in overrides.items() if value is not None})
    return check(cfg)


def check(cfg):
    unknown = set(cfg) - set(KEYS) - set(OPTIONAL_KEYS)
    missing = set(KEYS) - set(cfg)
    if unknown or missing:
        raise ValueError(f"config keys: unknown {sorted(unknown)}, missing {sorted(missing)}")
    if cfg["retriever"] not in RETRIEVERS:
        raise ValueError(f"retriever must be one of {RETRIEVERS}, not {cfg['retriever']!r}")
    if cfg["retrieval_source"] not in RETRIEVAL_SOURCES:
        raise ValueError(f"retrieval_source must be one of {RETRIEVAL_SOURCES}")
    if not set(cfg["metrics"]) <= set(METRIC_GROUPS):
        raise ValueError(f"metrics must be a subset of {METRIC_GROUPS}")
    if not 0 < cfg["k_prompt"] <= cfg["k_retrieve"] <= 50:
        raise ValueError("need 0 < k_prompt <= k_retrieve <= 50")
    if not isinstance(cfg.get("stat_tool", False), bool):
        raise ValueError("stat_tool must be true or false")
    if "router_prompt" in cfg and not (ROOT / str(cfg["router_prompt"])).is_file():
        raise ValueError(f"router_prompt {cfg['router_prompt']!r} is not a file under the repo")
    if cfg.get("stat_tool") and cfg["retriever"] != "hybrid_page":
        raise ValueError("stat_tool is only defined on top of the hybrid_page retriever")
    return cfg


def check_split(split):
    """Return the split name, or raise for any split that is not one of SPLITS (test included)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    return split


def run_hash(cfg, split, **parts):
    """12-character id of a run: the harness config, the split and the hash parts of what was run.

    The stage name is part of it, so it cannot equal a Stage 5 hash even for the same settings.
    """
    return runs.config_hash(stage=STAGE, harness=cfg, split=check_split(split), **parts)
