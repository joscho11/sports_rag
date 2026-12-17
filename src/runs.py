"""The leaderboard: one CSV row per run, so results from different stages can be compared."""

import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

LEADERBOARD = Path(__file__).resolve().parents[1] / "runs" / "leaderboard.csv"
COLUMNS = ["run_id", "stage", "arm", "config_hash", "provider", "model", "split", "n",
           "macro_f1", "accuracy", "recall_supported", "recall_contradicted", "recall_not_found",
           "precision_supported", "precision_contradicted", "precision_not_found",
           "latency_s_mean", "tokens_total", "timestamp", "superseded"]


def config_hash(**parts):
    """Return a 12-character fingerprint of a run's settings. Same settings, same result."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def log_run(row_or_rows, path=LEADERBOARD):
    """Add one row (a dict) or a list of rows to the leaderboard, and return them as written.

    A row with a config_hash replaces the earlier rows with that hash, so a re-run
    overwrites itself. Rows with a blank config_hash are always kept.
    Missing run_id and timestamp are filled in, and superseded defaults to "false".
    Missing other columns stay blank.
    """
    now = datetime.now(timezone.utc)
    rows = [row_or_rows] if isinstance(row_or_rows, dict) else row_or_rows
    rows = [dict(row) for row in rows]  # copies, so the caller's dicts stay unchanged
    for row in rows:
        row["run_id"] = row.get("run_id") or now.strftime("%Y%m%dT%H%M%SZ")
        row["timestamp"] = row.get("timestamp") or now.isoformat(timespec="seconds")

    path = Path(path)
    old = _read(path)
    replaced = {row.get("config_hash") for row in rows} - {None, ""}
    kept = [row for row in old if row.get("config_hash") not in replaced]

    _write(path, kept + rows)
    return rows


def update_run(config_hash, path=LEADERBOARD, **fields):
    """Set fields on the row or rows with this config_hash, in place, and return those rows."""
    path = Path(path)
    rows = _read(path)
    found = [row for row in rows if config_hash and row.get("config_hash") == config_hash]
    if not found:
        raise ValueError(f"No leaderboard row has config_hash {config_hash!r}.")
    for row in found:
        row.update(fields)
    _write(path, rows)
    return found


def _read(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _write(path, rows):
    for row in rows:
        row["superseded"] = row.get("superseded") or "false"

    # Build the whole file first. An unknown column raises here, before anything is touched.
    text = io.StringIO()
    writer = csv.DictWriter(text, COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(text.getvalue(), encoding="utf-8", newline="")
    os.replace(temp, path)
