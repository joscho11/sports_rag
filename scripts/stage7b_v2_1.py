"""Build script_holdout_v2_1 (three label corrections) and rescore the saved v2 answers. No model calls."""

import csv
import hashlib
import json
from pathlib import Path

from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["supported", "contradicted", "not_found"]
# Official totals exclude two-point tries and include lateral receiving yards (D20 amendment).
FIXES = {
    "c10649e8bb3f0": "player_week 2026 weeks 1-13: 1,337 rushing + 542 receiving = 1,879, not 1,865",
    "cc377b7fd5b60": "pbp 2026 weeks 1-10: 161 carries without two-point tries, not 162",
    "c6b1188d415c3": "pbp Rodgers to Metcalf: 86 (2025) + 73 (2026) = 159 targets without two-point tries, not 160",
}
SRC, OUT = ROOT / "data/evals/script_holdout_v2.jsonl", ROOT / "data/evals/script_holdout_v2_1.jsonl"


def build():
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if row["claim_id"] in FIXES:
            assert row["label"] == "supported"
            row["label"] = "contradicted"
    assert sum(r["claim_id"] in FIXES for r in rows) == len(FIXES)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    OUT.with_suffix(".sha256").write_text(f"{digest}  {OUT.name}\n", encoding="utf-8", newline="\n")
    return {r["claim_id"]: r["label"] for r in rows}, digest


def rescore(gold):
    with open(ROOT / "runs/leaderboard.csv", encoding="utf-8") as handle:
        cells = {}
        for r in csv.DictReader(handle):
            # 7b runs only: later runs of the same split carry later UTC timestamps.
            if r["split"] == "script_holdout_v2" and r["timestamp"] < "2026-12-20":
                cells[(r["arm"], r["provider"])] = r["config_hash"]
    for (arm, provider), config in sorted(cells.items()):
        claims = [json.loads(line) for line in
                  (ROOT / f"runs/harness/script_holdout_v2-{config}/claims.jsonl").read_text(encoding="utf-8").splitlines()]
        y = [gold[c["claim_id"]] for c in claims]
        p = [c["predicted"] for c in claims]
        right = sum(a == b for a, b in zip(y, p))
        contra = [b for a, b in zip(y, p) if a == "contradicted"]
        print(f"{provider:7s} {arm:26s} acc {right}/{len(y)}  macro F1 {f1_score(y, p, labels=LABELS, average='macro', zero_division=0):.4f}"
              f"  contradicted recall {contra.count('contradicted')}/{len(contra)}")
    majority = max(LABELS, key=list(gold.values()).count)
    print(f"always '{majority}': {list(gold.values()).count(majority)}/{len(gold)}")


if __name__ == "__main__":
    labels, sha = build()
    print("v2_1 sha256", sha)
    rescore(labels)
