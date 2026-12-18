"""Regression gate: a frozen 60-claim slice of dev, scored from saved retrieval and cached replies only.

Retrieval and answers are measured apart. Retrieval re-runs the live local retriever on the 60 claims, so a
change to the index, matcher or fusion shows up (replaying saved ranks could not). Answers replay cached
model replies on the saved top-5. Nothing here calls a model or the network: answers go through CacheOnly,
so a missing reply is counted and reported instead of fetched.
"""

import argparse
import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone

from src import llm
from src.evals import core
from src.harness import citations, config, runner, statarm
from src.harness.cacheonly import CacheOnly
from src.rag import metrics

SUBSET_PATH = config.ROOT / "configs" / "harness" / "regression_dev60.json"
BASELINE_PATH = config.ROOT / "configs" / "harness" / "baseline.json"
DEFAULT_CONFIG = config.ROOT / "configs" / "harness" / "default.yaml"
DEV_PATH = core.EVALS / "dev.jsonl"
SUBSET_SEED = core.SEED
ELIGIBLE_KINDS = ("sentence", "compound", "page_row")  # gold the citation and retrieval scores can use
# (label, source_type, claims with article gold, claims without): 30 stat, 22 text, 8 not_found
STRATA = (
    ("supported", "stat", 10, 5),
    ("contradicted", "stat", 10, 5),
    ("supported", "text", 11, 0),
    ("contradicted", "text", 11, 0),
    ("not_found", "not_found", 0, 8),
)
METRICS = ("macro_f1", "recall_at_5", "citation_precision")
TOLERANCES = {"macro_f1": 0.03, "recall_at_5": 0.03, "citation_precision": 0.05}
EPSILON = 1e-9  # a drop of exactly the tolerance passes despite float rounding in the subtraction


class GateSkipped(RuntimeError):
    """The inputs a check needs are not on this machine, so the check cannot run."""


class GateError(RuntimeError):
    """The inputs are present but do not match what the gate was frozen against."""


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    return _sha_bytes(path.read_bytes())


def _ids_sha(ids):
    return _sha_bytes(json.dumps(list(ids)).encode("utf-8"))


def _eligible(claim):
    return metrics.gold_kind(claim) in ELIGIBLE_KINDS


# --- The frozen subset ------------------------------------------------------

def make_subset(seed, dev=None):
    """The 60-claim subset for a seed. dev is the labelled dev claims (default: the dev split file).

    Sampling runs over claim ids in sorted order, so the same seed and dev list always give the same ids.
    """
    claims = runner.load_claims("dev") if dev is None else dev
    rng = random.Random(seed)
    chosen = []
    for label, source_type, with_gold, without_gold in STRATA:
        pool = sorted((c for c in claims if c["label"] == label and c["source_type"] == source_type),
                      key=lambda c: c["claim_id"])
        eligible = [c for c in pool if _eligible(c)]
        other = [c for c in pool if not _eligible(c)]
        for wanted, group in ((with_gold, eligible), (without_gold, other)):
            if len(group) < wanted:
                raise ValueError(f"{label}/{source_type}: need {wanted} claims, dev has {len(group)}")
            chosen += rng.sample(group, wanted)
    ids = sorted(c["claim_id"] for c in chosen)
    return {"seed": seed, "claim_ids": ids, "dev_sha256": _sha_file(DEV_PATH), "claim_ids_sha256": _ids_sha(ids)}


def save_subset(subset, path=SUBSET_PATH):
    path.write_text(json.dumps(subset, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_subset(path=SUBSET_PATH):
    """The frozen subset, checked against its own id hash and the current dev file."""
    subset = json.loads(path.read_text(encoding="utf-8"))
    if _ids_sha(subset["claim_ids"]) != subset["claim_ids_sha256"]:
        raise GateError(f"{path.name}: the id list does not match its recorded sha256")
    if _sha_file(DEV_PATH) != subset["dev_sha256"]:
        raise GateError("data/evals/dev.jsonl changed since the subset was frozen; re-freeze the subset "
                        "and update the baseline together")
    return subset


def subset_claims(subset):
    """The dev claims named by the subset, in subset order."""
    by_id = {c["claim_id"]: c for c in runner.load_claims("dev")}
    missing = [i for i in subset["claim_ids"] if i not in by_id]
    if missing:
        raise GateError(f"{len(missing)} subset claim ids are not labelled dev claims, for example {missing[0]}")
    return [by_id[i] for i in subset["claim_ids"]]


# --- Measuring --------------------------------------------------------------

def _check_inputs(cfg):
    from src.rag import run as rag_run

    if statarm.enabled(cfg) and not statarm.DB_PATH.exists():
        raise GateSkipped(f"no stat database at {statarm.DB_PATH}; the stat tool arm needs it")
    saved = runner.saved_path(cfg, "dev").exists()
    corpus = (config.ROOT / "data" / "raw" / "wikipedia").is_dir()
    if cfg["retrieval_source"] == "live" and not corpus:
        raise GateSkipped("no corpus under data/raw/wikipedia; the live retrieval gate needs it")
    if not saved and not corpus:
        raise GateSkipped("no saved dev retrieval and no corpus under data/raw/wikipedia; "
                          "the retrieval gate needs one of them")
    if cfg["corpus"] != rag_run.corpus_name():
        raise GateError(f"config corpus {cfg['corpus']!r} is not the live corpus {rag_run.corpus_name()!r}")


def prepare_subset(cfg, subset=None):
    """runner.prepare on the 60 claims. Raises GateSkipped when the inputs are absent."""
    subset = subset or load_subset()
    _check_inputs(cfg)
    try:
        return runner.prepare(cfg, "dev", claims=subset_claims(subset))
    except OSError as error:
        raise GateSkipped(f"retrieval inputs are not readable: {error}") from error


def measure_retrieval(cfg, data=None):
    """Recall at 5 over the eligible claims, from the live local retriever (embeddings and index on this machine)."""
    from src.rag import run as rag_run

    data = data or prepare_subset({**cfg, "retrieval_source": "live"})
    rows, _ = rag_run.retrieval_rows(data["claims"], data["retrieved"], data["sidecar"], data["pages"])
    summary = metrics.summary([row["rank"] for row in rows if row["eligible"]])
    return {"recall_at_5": summary["recall_5"], "recall_at_1": summary["recall_1"],
            "recall_at_20": summary["recall_20"], "mrr": summary["mrr"], "n": len(rows),
            "n_eligible": summary["n_eligible"], "retrieval_source": data["source"]}


def measure_answers(cfg, data):
    """Macro F1 and citation precision from cached replies. A missing reply is counted, never fetched.

    When any reply is missing the two metrics are None, because a partial score would move with the
    cache instead of with the pipeline.
    """
    claims = data["claims"]
    with CacheOnly() as guard:
        replies, missing = runner.answer_all(claims, data["retrieved"], cfg)
    result = {"n": len(claims), "missing_replies": missing, "fresh_calls": guard.fresh_calls,
              "macro_f1": None, "citation_precision": None}
    if missing:
        return result
    found, _ = runner.classification(cfg["provider"], claims, replies)
    records, _ = runner.claim_records(data, replies, cfg)
    result["macro_f1"] = dict(zip(runner.CLASSIFICATION_KEYS, found[0]))["macro_f1"]
    result["citation_precision"] = citations.summarize(records)["precision"]
    return result


def measure(cfg, subset=None):
    """All three gate metrics for the frozen subset: live retrieval, cached answers on the saved top-5."""
    subset = subset or load_subset()
    retrieval = measure_retrieval(cfg, prepare_subset({**cfg, "retrieval_source": "live"}, subset))
    answers = measure_answers(cfg, prepare_subset(cfg, subset))
    return {"n": answers["n"], "recall_at_5": retrieval["recall_at_5"], "n_eligible": retrieval["n_eligible"],
            "macro_f1": answers["macro_f1"], "citation_precision": answers["citation_precision"],
            "missing_replies": answers["missing_replies"], "fresh_calls": answers["fresh_calls"]}


# --- Comparing and the baseline file -----------------------------------------

def cache_present():
    """True when the local model-reply cache folder exists and holds anything."""
    return llm.CACHE_DIR.is_dir() and any(llm.CACHE_DIR.iterdir())


def inputs_changed(cfg, baseline, subset=None):
    """Names of the baseline's recorded inputs that no longer match: the prompt file and the config hash."""
    subset = subset or load_subset()
    changed = []
    if _sha_file(config.ROOT / cfg["prompt"]) != baseline["prompt_sha256"]:
        changed.append("prompt file")
    found = config.run_hash(cfg, "dev", subset_sha256=subset["claim_ids_sha256"], **statarm.hash_parts(cfg))
    if found != baseline["config_hash"]:
        changed.append("config hash")
    return changed


def answers_verdict(cfg, answers, baseline, subset=None):
    """("skip" | "fail" | "ok", message) for the answers gate.

    It skips only when the cache folder is absent, as on CI. Missing replies with a cache present fail the
    gate: a changed prompt or config makes every cached reply miss, and quietly skipping would let that
    change through unchecked.
    """
    if not answers["missing_replies"]:
        return "ok", ""
    if not cache_present():
        return "skip", (f"no model-reply cache at {llm.CACHE_DIR}; the answer gate needs it and never calls a "
                        "model")
    changed = inputs_changed(cfg, baseline, subset)
    if changed:
        return "fail", (f"the {' and '.join(changed)} changed since the baseline and {answers['missing_replies']} of "
                        f"{answers['n']} cached replies are missing, so the answers cannot be replayed. "
                        "Re-baseline deliberately (run the new configuration with --allow-fresh, then "
                        "python -m src.harness baseline --update --reason TEXT) or run with fresh calls.")
    return "fail", (f"{answers['missing_replies']} of {answers['n']} cached replies are missing although the "
                    "prompt and config match the baseline; restore the reply cache (data/raw/llm_cache).")


def compare(measured, baseline, keys=METRICS):
    """Failure messages for every key that dropped more than its tolerance below the baseline. [] means pass."""
    failures = []
    for key in keys:
        recorded = baseline["metrics"][key]
        tolerance = baseline["tolerances"][key]
        value = measured.get(key)
        if value is None:
            failures.append(f"{key}: not measured (baseline {recorded:.4f})")
            continue
        drop = recorded - value
        if drop > tolerance + EPSILON:
            failures.append(f"{key}: {value:.4f} is {drop:.4f} below baseline {recorded:.4f} "
                            f"(tolerance {tolerance})")
    return failures


def _git_short_sha():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, capture_output=True,
                             text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def load_baseline(path=BASELINE_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(reason):
    cfg = config.load(DEFAULT_CONFIG)
    subset = load_subset()
    measured = measure(cfg, subset)
    if measured["missing_replies"]:
        raise SystemExit(f"Baseline not written: {measured['missing_replies']} of {measured['n']} cached "
                         "replies are missing. Nothing written.")
    baseline = {
        "metrics": {key: round(measured[key], 6) for key in METRICS},
        "tolerances": TOLERANCES,
        "n": measured["n"],
        "subset_sha256": subset["claim_ids_sha256"],
        "prompt_sha256": _sha_file(config.ROOT / cfg["prompt"]),
        "config_hash": config.run_hash(cfg, "dev", subset_sha256=subset["claim_ids_sha256"], **statarm.hash_parts(cfg)),
        "updated": datetime.now(timezone.utc).date().isoformat(),
        "reason": reason,
        "git": _git_short_sha(),
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for key in METRICS:
        print(f"{key:<18} {baseline['metrics'][key]:.6f}  tolerance {TOLERANCES[key]}")
    print(f"wrote {BASELINE_PATH}")
    print("Add a DECISIONS.md line for this baseline: date, reason, the three metrics and tolerances.")


def check_baseline():
    baseline = load_baseline()
    subset = load_subset()
    if baseline["subset_sha256"] != subset["claim_ids_sha256"]:
        raise GateError("baseline.json was recorded for a different subset; re-run baseline --update")
    cfg = config.load(DEFAULT_CONFIG)
    measured = measure(cfg, subset)
    status, message = answers_verdict(cfg, measured, baseline, subset)
    if status != "ok":
        raise SystemExit(f"Cannot check: {message}")
    failed = False
    for key in METRICS:
        problems = compare(measured, baseline, keys=(key,))
        failed |= bool(problems)
        status = "FAIL" if problems else "PASS"
        print(f"{status}  {key:<18} measured {measured[key]:.6f}  baseline {baseline['metrics'][key]:.6f}  "
              f"tolerance {baseline['tolerances'][key]}")
    if failed:
        raise SystemExit(1)
    print("baseline check passed")


def add_arguments(parser):
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--update", action="store_true", help="re-measure and record a new baseline")
    action.add_argument("--check", action="store_true", help="measure and compare with the recorded baseline")
    parser.add_argument("--reason", help="why the baseline moves; required with --update")


def main(args):
    if args.update:
        reason = (args.reason or "").strip()
        if not reason:
            raise SystemExit("baseline --update needs --reason TEXT, for example --reason \"Stage 6 initial baseline\"")
        write_baseline(reason)
    else:
        check_baseline()
