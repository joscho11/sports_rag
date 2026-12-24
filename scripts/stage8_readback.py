"""Reprint the Stage 8 dev numbers (7b vs 8) from saved run files. Reads only; makes no model calls.

Usage:
  stage8_readback.py                              newest Stage 8 dev rows from the leaderboard
  stage8_readback.py --after gemini=H ollama=H    explicit Stage 8 dev run hashes
  stage8_readback.py --smoke                      7b on both sides (checks the script, all diffs are zero)
  stage8_readback.py --v21 gemini:stat=H gemini:base=H ollama:stat=H ollama:base=H
                                                  rescore script_holdout_v2 under the v2.1 labels
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.metrics import gold_kind  # noqa: E402

LABELS = ("supported", "contradicted", "not_found")
STAT_ARM = "hybrid_page_stat"
PROVIDERS = ("gemini", "ollama")
BEFORE = {"gemini": "e1c0caa81746", "ollama": "c3f58ee050b6"}
STAGE8_AFTER = "2026-12-20"
ARMS = {"stat": STAT_ARM, "base": "hybrid_page_bge-base_v2b"}


def jsonl(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]


def ratio(hit, total):
    return f"{hit}/{total} ({hit / total:.4f})" if total else "0/0 (n/a)"


def macro_f1(claims):
    f1s = []
    for label in LABELS:
        hit = sum(c["label"] == label and c["predicted"] == label for c in claims)
        said = sum(c["predicted"] == label for c in claims)
        true = sum(c["label"] == label for c in claims)
        f1s.append(2 * hit / (said + true) if said + true else 0.0)
    return sum(f1s) / len(f1s)


def newest_stage8(split, provider):
    with open(ROOT / "runs/leaderboard.csv", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if (r["split"], r["arm"], r["provider"]) == (split, STAT_ARM, provider)
                and r["timestamp"] > STAGE8_AFTER]
    if not rows:
        raise SystemExit(f"no Stage 8 {split} row for {provider} in the leaderboard; pass --after {provider}=HASH")
    return max(rows, key=lambda r: r["timestamp"])["config_hash"]


def load_run(split, run_hash):
    return jsonl(f"runs/harness/{split}-{run_hash}/claims.jsonl")


def tool_log(provider, side, same_as_before):
    """Stage 8 logs sit in runs/stat/stage8; a smoke run reuses the 7b log because no Stage 8 one exists."""
    path = f"runs/stat/dev-{provider}.jsonl" if side == "before" else f"runs/stat/stage8/dev-{provider}.jsonl"
    if side == "after" and same_as_before and not (ROOT / path).exists():
        path = f"runs/stat/dev-{provider}.jsonl"
    return {r["claim_id"]: r for r in jsonl(path)}


def has_stat_gold(claim):
    return any(ref["type"] == "stat" for ref in claim["gold_evidence"])


def show_run(title, claims, gold, log):
    stat_only = [c for c in claims if gold[c["claim_id"]] == "stat_only"]
    errors = Counter((r["result"] or {}).get("error") for r in log.values())
    print(f"  {title}: macro F1 {macro_f1(claims):.4f} | accuracy {ratio(sum(c['correct'] for c in claims), len(claims))}"
          f" | stat_only accuracy {ratio(sum(c['correct'] for c in stat_only), len(stat_only))}"
          f" | unknown_stat {errors['unknown_stat']} | out_of_coverage {errors['out_of_coverage']}")


def declines(log, dev):
    ids = {cid for cid, r in log.items() if not r["request"]["stat_checkable"]}
    return ids, sum(has_stat_gold(dev[cid]) for cid in ids)


def no_gold_chunk(claim):
    """Gold chunk = the claim has article gold text (sentence or page_row) that gold_texts resolved.

    That is claims.jsonl `eligible`, the same flag the retrieval metrics use. Stat-only and
    not_found claims are never eligible, so for them 'no gold chunk' holds by construction.
    """
    return not claim["eligible"]


def compare(provider, before_hash, after_hash, dev):
    gold = {cid: gold_kind(c) for cid, c in dev.items()}
    before, after = load_run("dev", before_hash), load_run("dev", after_hash)
    log_b = tool_log(provider, "before", False)
    log_a = tool_log(provider, "after", before_hash == after_hash)
    print(f"\n=== {provider}: 7b dev-{before_hash} vs Stage 8 dev-{after_hash} ===")
    show_run("7b ", before, gold, log_b)
    show_run("st8", after, gold, log_a)

    by_b, by_a = {c["claim_id"]: c for c in before}, {c["claim_id"]: c for c in after}
    if set(by_b) != set(by_a):
        raise SystemExit("the two runs cover different claims")
    fixed = sorted(i for i in by_b if not by_b[i]["correct"] and by_a[i]["correct"])
    broken = sorted(i for i in by_b if by_b[i]["correct"] and not by_a[i]["correct"])
    print(f"  fixed (wrong to right) {len(fixed)}: {fixed}")
    print(f"  broken (right to wrong) {len(broken)}: {broken}")

    for name, log in (("7b ", log_b), ("st8", log_a)):
        ids, with_gold = declines(log, dev)
        print(f"  router declines {name}: {len(ids)} ({with_gold} have a stat gold reference)")

    no_row_b = {i for i, c in by_b.items() if c.get("n_stat_shown", 0) == 0}
    no_row_a = {i for i, c in by_a.items() if c.get("n_stat_shown", 0) == 0}
    both = sorted(no_row_b & no_row_a)
    differ = [i for i in both if by_b[i]["predicted"] != by_a[i]["predicted"]]
    print(f"  claims with no tool row in both runs: {len(both)}; predictions differ from 7b: {len(differ)} {differ}")

    for name, claims in (("7b ", before), ("st8", after)):
        hits = sorted(c["claim_id"] for c in claims
                      if c["predicted"] == "not_found" and c.get("n_stat_shown", 0) == 0 and no_gold_chunk(c))
        wrong = [i for i in hits if dev[i]["label"] != "not_found"]
        print(f"  not_found with no tool row and no gold chunk {name}: {len(hits)} "
              f"(gold label not_found {len(hits) - len(wrong)}, other {len(wrong)}: {wrong})")


def rescore_v21(split, run_hash, labels):
    """Accuracy, macro F1, contradicted recall and the always-majority baseline of one run under v2.1 labels.

    labels is {claim_id: label}; predictions come from the saved run, so no model is called.
    """
    claims = [dict(c, label=labels[c["claim_id"]]) for c in load_run(split, run_hash) if c["claim_id"] in labels]
    n = len(claims)
    contradicted = [c for c in claims if c["label"] == "contradicted"]
    majority, majority_n = Counter(c["label"] for c in claims).most_common(1)[0]
    return {
        "n": n,
        "accuracy": sum(c["predicted"] == c["label"] for c in claims) / n,
        "macro_f1": macro_f1(claims),
        "contradicted_recall": (sum(c["predicted"] == "contradicted" for c in contradicted), len(contradicted)),
        "majority_label": majority,
        "majority_accuracy": majority_n / n,
    }


def holdout_v21(specs):
    labels = {c["claim_id"]: c["label"] for c in jsonl("data/evals/script_holdout_v2_1.jsonl")}
    print(f"\n=== script_holdout_v2 under v2.1 labels ({len(labels)} claims) ===")
    for spec in specs:
        key, run_hash = spec.split("=")
        provider, arm = key.split(":")
        r = rescore_v21("script_holdout_v2", run_hash, labels)
        hit, total = r["contradicted_recall"]
        print(f"  {provider} {arm} {run_hash}: n {r['n']} | accuracy {r['accuracy']:.4f} | macro F1 {r['macro_f1']:.4f}"
              f" | contradicted recall {ratio(hit, total)} | always-{r['majority_label']} {r['majority_accuracy']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--after", nargs="*", default=[], metavar="PROVIDER=HASH")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--v21", nargs="*", metavar="PROVIDER:ARM=HASH")
    args = parser.parse_args()

    if args.v21:
        holdout_v21(args.v21)
        return
    dev = {c["claim_id"]: c for c in jsonl("data/evals/dev.jsonl")}
    given = dict(a.split("=") for a in args.after)
    for provider in PROVIDERS:
        if args.smoke:
            after = BEFORE[provider]
        else:
            after = given.get(provider) or newest_stage8("dev", provider)
        compare(provider, BEFORE[provider], after, dev)


if __name__ == "__main__":
    main()
