"""Reprint the Stage 7b Part 3 numbers from saved run files. Reads only; makes no model calls."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.metrics import gold_kind  # noqa: E402

LABELS = ("supported", "contradicted", "not_found")
STAT_ARM, BASE_ARM = "hybrid_page_stat", "hybrid_page_bge-base_v2b"
PROVIDERS = ("gemini", "ollama")
RUN_DATE = "2026-12-19"
# D19: these claims shaped the tool, so scores on them are not held out
TUNED = {"c6865ddebf041", "c9306a1172711", "cffd994798399", "c20123dab7a72", "c6e75985887b9", "c2c3f03806f99"}


def jsonl(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]


def leaderboard_run(split, arm, provider, current):
    """Newest leaderboard row for this cell, from RUN_DATE if current, else from before it."""
    with open(ROOT / "runs/leaderboard.csv", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if (r["split"], r["arm"], r["provider"]) == (split, arm, provider)
                and (r["timestamp"].startswith(RUN_DATE) if current else r["timestamp"] < RUN_DATE)]
    row = max(rows, key=lambda r: r["timestamp"])
    folder = f"runs/harness/{split}-{row['config_hash']}"
    metrics = json.loads((ROOT / folder / "metrics.json").read_text(encoding="utf-8"))
    return row["config_hash"], jsonl(f"{folder}/claims.jsonl"), metrics


def ratio(hit, total):
    return f"{hit}/{total} ({hit / total:.4f})" if total else "0/0 (n/a)"


def score(claims):
    per_label, f1s = {}, []
    for label in LABELS:
        hit = sum(c["label"] == label and c["predicted"] == label for c in claims)
        said = sum(c["predicted"] == label for c in claims)
        true = sum(c["label"] == label for c in claims)
        per_label[label] = (ratio(hit, said), ratio(hit, true))
        f1s.append(2 * hit / (said + true) if said + true else 0.0)
    return sum(f1s) / len(f1s), sum(c["correct"] for c in claims), per_label


def show(title, claims, unknown):
    macro, correct, per_label = score(claims)
    print(f"\n{title}\n  macro F1 {macro:.4f} | accuracy {ratio(correct, len(claims))} | unknown_stat {unknown}")
    for label, (precision, recall) in per_label.items():
        print(f"  {label:<13} precision {precision:<16} recall {recall}")


def unknown_ids(split, provider):
    rows = jsonl(f"runs/stat/{split}-{provider}.jsonl")
    return {r["claim_id"] for r in rows if (r["result"] or {}).get("error") == "unknown_stat"}


def correct_of(claims):
    return ratio(sum(c["correct"] for c in claims), len(claims))


def holdout_v2():
    split = "script_holdout_v2"
    gold = {c["claim_id"]: gold_kind(c) for c in jsonl(f"data/evals/{split}.jsonl")}
    print("=== (1) script_holdout_v2 ===")
    for arm in (STAT_ARM, BASE_ARM):
        for provider in PROVIDERS:
            run, claims, metrics = leaderboard_run(split, arm, provider, current=True)
            stat = metrics.get("stat")
            unknown = stat["tool_errors"].get("unknown_stat", 0) if stat else "n/a (no tool)"
            show(f"{arm} {provider} {run}", claims, unknown)
            with_row = [c for c in claims if c.get("n_stat_shown", 0) > 0]
            print(f"  claims with a tool row {len(with_row)}")
            print(f"  gold kind stat_only correct {correct_of([c for c in claims if gold[c['claim_id']] == 'stat_only'])}")
            print(f"  got a stat row correct {correct_of(with_row)}")


def old_holdout():
    split = "script_holdout"
    print("\n=== (2) old script_holdout (partly tuned: 6 claims shaped the tool) ===")
    for provider in PROVIDERS:
        for name, arm, current in (("stat arm 7b", STAT_ARM, True), ("stat arm Stage 7", STAT_ARM, False),
                                   ("5b arm", BASE_ARM, False)):
            run, claims, metrics = leaderboard_run(split, arm, provider, current)
            clean = [c for c in claims if c["claim_id"] not in TUNED]
            stat = metrics.get("stat")
            total = stat["tool_errors"].get("unknown_stat", 0) if stat else "n/a (no tool)"
            clean_unknown = "n/a (no tool)"
            if stat and current:
                clean_unknown = len(unknown_ids(split, provider) - TUNED)
            elif stat:
                # runs/stat is overwritten per run, so an older run has no per-claim tool results
                clean_unknown = "n/a (per-claim results not kept)"
            show(f"{name} {provider} {run}, all {len(claims)} (partly tuned)", claims, total)
            show(f"{name} {provider} {run}, clean {len(clean)}", clean, clean_unknown)


def misses():
    path = ROOT / "runs/stat/holdout_v2_misses.csv"
    with open(path, encoding="utf-8") as handle:
        judged = list(csv.DictReader(handle))
    print("\n=== v2 stat-arm misses by cause (causes are hand judgments in holdout_v2_misses.csv) ===")
    for provider in PROVIDERS:
        run, claims, _ = leaderboard_run("script_holdout_v2", STAT_ARM, provider, current=True)
        wrong = {(c["claim_id"], c["label"], c["predicted"]) for c in claims if not c["correct"]}
        mine = [r for r in judged if r["model"] == provider]
        if wrong != {(r["claim_id"], r["label"], r["predicted"]) for r in mine}:
            raise SystemExit(f"miss table does not match run {run}")
        causes = [r["cause"] for r in mine]
        print(f"{provider}: {len(mine)} misses, " + ", ".join(f"{c} {causes.count(c)}" for c in sorted(set(causes))))


if __name__ == "__main__":
    holdout_v2()
    old_holdout()
    misses()
