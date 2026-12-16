"""Fill per-label precision for finished Stage 3 and Stage 4 runs from their saved predictions.

    python scripts/backfill_precision.py

No model is called. A leaderboard row or metrics file is only rewritten when the values recomputed
from the predictions agree with the ones already saved in it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runs  # noqa: E402
from src.evals import core, run as closed_book  # noqa: E402
from src.evals.core import LABELS, ROOT  # noqa: E402

STAGE3 = ROOT / "runs" / "03_evals" / "artifacts"
STAGE4 = ROOT / "runs" / "04_baseline_rag" / "artifacts"
SOURCES = [  # stage, split, predictions file, metrics file
    ("03_closed_book", "dev", STAGE3 / "predictions.csv", STAGE3 / "metrics.csv"),
    ("03_closed_book", "script_holdout", STAGE3 / "predictions_script_holdout.csv",
     STAGE3 / "metrics_script_holdout.csv"),
    ("04_baseline_rag", "dev", STAGE4 / "predictions_gemini.csv", STAGE4 / "metrics_gemini.csv"),
    ("04_baseline_rag", "dev", STAGE4 / "predictions_ollama.csv", STAGE4 / "metrics_ollama.csv"),
]
SUPERSEDED = ("3d5fc8f52721", "ed505b034728")  # closed-book dev runs that cover only 285 claims


def load_predictions(path):
    """{provider: rows shaped the way metric_rows() expects}, in file order."""
    found = {}
    for row in core.read_csv(path):
        row["claim_season"] = int(row["claim_season"]) if row["claim_season"] else None
        found.setdefault(row["provider"], []).append(row)
    return found


def same_as_saved(table, path):
    """True if the recomputed table repeats every value the metrics file already holds."""
    saved = core.read_csv(path)
    return len(saved) == len(table) and all(
        old[name] == str(dict(zip(closed_book.METRIC_COLUMNS, new))[name])
        for old, new in zip(saved, table) for name in old if not name.startswith("precision_"))


def main():
    board = core.read_csv(runs.LEADERBOARD)
    for config_hash in SUPERSEDED:
        runs.update_run(config_hash, superseded="true")
        print(f"superseded: {config_hash}")

    for stage, split, predictions, metrics in SOURCES:
        table = []
        for provider, rows in load_predictions(predictions).items():
            found = closed_book.metric_rows(provider, rows)
            table += found
            scores = closed_book.leaderboard_scores(found[0])
            mine = [r for r in board if (r["stage"], r["split"], r["provider"]) == (stage, split, provider)
                    and r["config_hash"] not in SUPERSEDED]
            for row in mine:
                matches = int(row["n"]) == len(rows) and all(
                    float(row[name]) == scores[name] for name in ("macro_f1", "accuracy"))
                if not matches:
                    print(f"SKIPPED row {row['config_hash']} ({stage} {split} {provider}): saved n={row['n']} "
                          f"does not match the predictions file n={len(rows)} or its scores")
                    continue
                precision = {f"precision_{label}": scores[f"precision_{label}"] for label in LABELS}
                runs.update_run(row["config_hash"], **precision)
                print(f"{row['config_hash']} {stage} {split} {provider}: {precision}")
        if same_as_saved(table, metrics):
            core.write_csv(metrics, closed_book.METRIC_COLUMNS, table)
            print(f"rewrote {metrics.relative_to(ROOT).as_posix()}")
        else:
            print(f"SKIPPED {metrics.relative_to(ROOT).as_posix()}: recomputed values differ from the saved ones")


if __name__ == "__main__":
    main()
