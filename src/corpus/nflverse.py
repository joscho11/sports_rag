"""Pull NFL schedules and player season stats from nflverse into data/raw/nflverse/.

Run from the repo root:
    python -m src.corpus.nflverse [--refresh | --week-stats]

Outputs (all Parquet, plus meta.json):
- schedules.parquet: 1999-2026 games.
- player_stats_reg.parquet and player_stats_post.parquet: 1999-2026 player season stats.

- player_stats_week.parquet: regular season weekly player rows, 1999 through the last 2026 week in
  player_stats_reg. Built only by `--week-stats`, which copies local files and downloads nothing.

Environment:
- NFLVERSE_DIR (optional, read-only): if it holds schedules_1999_2025.parquet, that file is
  reused for 1999-2025 and only 2026 is pulled. Otherwise 1999-2025 is pulled too.
  `--week-stats` needs NFLVERSE_DIR: it reads player_stats_1999_2025.parquet there and the newest
  player_stats_2026_*.parquet in the sibling live_2026 folder.

If every output exists and --refresh is not given, nothing is done.
"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import nflreadpy
import pandas as pd
from dotenv import load_dotenv

# Paths start at the repo root, so they work from any folder.
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "nflverse"
SCHEDULE_SEASONS = range(1999, 2026)
REUSE_FILE = "schedules_1999_2025.parquet"
STAT_SEASONS = range(1999, 2027)
WEEK_FILE = "player_stats_1999_2025.parquet"
LIVE_FOLDER = "live_2026"
WEEK_OUT = "player_stats_week.parquet"
CURRENT_SEASON = 2026
SPORT = "nfl"
SOURCE_TIER = 1


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tag(frame):
    """Add the sport and source tier columns that every table carries."""
    frame["sport"] = SPORT
    frame["source_tier"] = SOURCE_TIER
    return frame


def _pull_schedules():
    """Return (frame, source text) for 1999-2026 schedules."""
    nflverse_dir = os.getenv("NFLVERSE_DIR")
    reuse_path = Path(nflverse_dir) / REUSE_FILE if nflverse_dir else None
    if reuse_path and reuse_path.is_file():
        old = pd.read_parquet(reuse_path)
        new = nflreadpy.load_schedules([CURRENT_SEASON]).to_pandas()
        frame = pd.concat([old, new], ignore_index=True)
        source = f"reused NFLVERSE_DIR file {REUSE_FILE} + nflreadpy 2026"
    else:
        frame = nflreadpy.load_schedules(list(SCHEDULE_SEASONS) + [CURRENT_SEASON]).to_pandas()
        source = "nflreadpy"
    return _tag(frame), source


def _pull_stats(summary_level):
    """Return (frame, source text, missing seasons). Seasons with no published file are skipped."""
    try:
        frame = nflreadpy.load_player_stats(list(STAT_SEASONS), summary_level=summary_level).to_pandas()
        return _tag(frame), "nflreadpy", []
    except ConnectionError:
        # One unpublished season (for example 2026 postseason before playoffs) fails the whole batch.
        # Fall back to one season at a time and skip the ones with no file.
        frames, missing = [], []
        for season in STAT_SEASONS:
            try:
                part = nflreadpy.load_player_stats([season], summary_level=summary_level).to_pandas()
                frames.append(part)
            except ConnectionError:
                missing.append(season)
        if not frames:
            raise
        frame = pd.concat(frames, ignore_index=True)
        return _tag(frame), "nflreadpy", missing


def _through_week(schedules):
    """Max regular-season week of 2026 with a final result."""
    done = schedules[
        (schedules["season"] == CURRENT_SEASON)
        & (schedules["game_type"] == "REG")
        & schedules["result"].notna()
    ]
    return int(done["week"].max()) if len(done) else None


def _write_atomic(frame, path):
    """Write to a temp file, then swap it in, so a crash never leaves a partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def _table_meta(path, frame, source):
    seasons = frame["season"]
    return {
        "file": path.name,
        "rows": int(len(frame)),
        "seasons": {"min": int(seasons.min()), "max": int(seasons.max())},
        "source": source,
        "pulled_at": _utc_now(),
        "sha256": _sha256(path),
    }


def run(refresh=False):
    load_dotenv(ROOT / ".env")  # does not overwrite variables that are already set
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    names = ["schedules.parquet", "player_stats_reg.parquet", "player_stats_post.parquet", "meta.json"]
    if not refresh and all((OUT_DIR / name).exists() for name in names):
        print(f"Outputs already exist in {OUT_DIR}. Use --refresh to pull again.")
        return

    schedules, schedule_source = _pull_schedules()
    reg, reg_source, reg_missing = _pull_stats("reg")
    post, post_source, post_missing = _pull_stats("post")

    tables = {
        "schedules": (OUT_DIR / "schedules.parquet", schedules, schedule_source),
        "player_stats_reg": (OUT_DIR / "player_stats_reg.parquet", reg, reg_source),
        "player_stats_post": (OUT_DIR / "player_stats_post.parquet", post, post_source),
    }
    for path, frame, _ in tables.values():
        _write_atomic(frame, path)

    meta = {name: _table_meta(path, frame, source) for name, (path, frame, source) in tables.items()}
    meta["player_stats_reg"]["missing_seasons"] = reg_missing
    meta["player_stats_post"]["missing_seasons"] = post_missing
    meta["through_week"] = _through_week(schedules)
    meta["through_week_note"] = "max REG week in 2026 schedules with non-null result"
    meta["sport"] = SPORT
    meta["source_tier"] = SOURCE_TIER
    _write_atomic_text(OUT_DIR / "meta.json", json.dumps(meta, indent=2))

    for name, (_, frame, _) in tables.items():
        print(f"{name}: {len(frame)} rows")
    print(f"through_week: {meta['through_week']}")


def build_week_stats():
    """Copy the weekly player rows from the reused NFLVERSE_DIR files into WEEK_OUT and record them in meta.json."""
    load_dotenv(ROOT / ".env")
    nflverse_dir = os.getenv("NFLVERSE_DIR")
    if not nflverse_dir:
        raise SystemExit("--week-stats needs NFLVERSE_DIR")
    history = Path(nflverse_dir) / WEEK_FILE
    live = sorted((Path(nflverse_dir).parent / LIVE_FOLDER).glob("player_stats_2026_*.parquet"))
    if not history.is_file() or not live:
        raise SystemExit(f"missing {history} or a player_stats_2026_*.parquet in {Path(nflverse_dir).parent / LIVE_FOLDER}")
    meta_path = OUT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    last_week = int(meta["through_week"])
    old, new = pd.read_parquet(history), pd.read_parquet(live[-1])
    # The 2026 file is a different export, so only the columns both files carry are kept.
    shared = [c for c in old.columns if c in new.columns]
    frame = pd.concat([old[old["season"] <= 2025][shared], new[new["season"] == CURRENT_SEASON][shared]],
                      ignore_index=True)
    frame = frame[(frame["season_type"] == "REG")
                  & ((frame["season"] < CURRENT_SEASON) | (frame["week"] <= last_week))]
    path = _write_atomic(_tag(frame), OUT_DIR / WEEK_OUT)
    entry = _table_meta(path, frame, f"reused NFLVERSE_DIR file {WEEK_FILE} + {LIVE_FOLDER}/{live[-1].name}")
    entry["through_week"] = last_week
    meta["player_stats_week"] = entry
    _write_atomic_text(meta_path, json.dumps(meta, indent=2))
    print(f"player_stats_week: {len(frame)} rows through 2026 week {last_week}")


def _write_atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Pull nflverse schedules and player stats.")
    parser.add_argument("--refresh", action="store_true", help="pull again even if outputs exist")
    parser.add_argument("--week-stats", action="store_true", help="copy the weekly player rows from NFLVERSE_DIR")
    args = parser.parse_args()
    if args.week_stats:
        build_week_stats()
    else:
        run(refresh=args.refresh)


if __name__ == "__main__":
    main()
