"""Pull nflverse play-by-play, PFR season rushing, and the player ID table into data/raw/nflverse/.

Run from the repo root:
    .venv/Scripts/python -m src.corpus.pbp

Outputs (Parquet, plus meta.json entries):
- pbp/pbp_<season>.parquet for 2015-2026. 2026 keeps only weeks through the latest week in which
  every regular-season game has a score (read from schedules.parquet).
- pfr_rushing_season.parquet: PFR advanced rushing, one row per player-season.
- players.parquet: nflverse player ID table (gsis_id, pfr_id, rookie_season and others).

A season file that already exists is reused, so an interrupted run resumes where it stopped.
2026 is refetched when meta.json records an older through_week.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import nflreadpy
import polars as pl

# Paths start at the repo root, so they work from any folder.
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "nflverse"
PBP_DIR = OUT_DIR / "pbp"
SCHEDULES_PATH = OUT_DIR / "schedules.parquet"
PFR_PATH = OUT_DIR / "pfr_rushing_season.parquet"
PLAYERS_PATH = OUT_DIR / "players.parquet"
META_PATH = OUT_DIR / "meta.json"
PBP_SEASONS = range(2015, 2027)
CURRENT_SEASON = 2026
SOURCE_TIER = 1


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_atomic(frame, path):
    """Write to a temp name and swap it in, so a partial file never sits at the final path."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.write_parquet(tmp)
    os.replace(tmp, path)


def _write_atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _latest_complete_week_2026():
    """Largest regular-season 2026 week in which every game has both scores.

    Requiring every game avoids a cutoff that includes a week still being played.
    """
    games = pl.read_parquet(SCHEDULES_PATH).filter(
        (pl.col("season") == CURRENT_SEASON) & (pl.col("game_type") == "REG")
    )
    by_week = games.group_by("week").agg(
        (pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()).all().alias("complete")
    )
    complete = by_week.filter(pl.col("complete"))["week"]
    if complete.is_empty():
        raise RuntimeError("No fully scored 2026 regular-season week in schedules.parquet")
    return int(complete.max())


def _season_span(frame, column):
    values = frame[column].drop_nulls()
    return {"min": int(values.min()), "max": int(values.max())}


def _pbp_entry(path, pulled_at):
    frame = pl.read_parquet(path, columns=["season", "week"])
    return {
        "file": f"pbp/{path.name}",
        "rows": int(frame.height),
        "seasons": _season_span(frame, "season"),
        "through_week": int(frame["week"].max()),
        "bytes": path.stat().st_size,
        "pulled_at": pulled_at,
        "source_tier": SOURCE_TIER,
    }


def _disk_mtime(path):
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def _pull_pbp(target_week, prior):
    """Fetch missing or stale pbp seasons and return the per-season meta for every file on disk."""
    PBP_DIR.mkdir(parents=True, exist_ok=True)
    per_season = {}
    for season in PBP_SEASONS:
        path = PBP_DIR / f"pbp_{season}.parquet"
        prior_entry = prior.get(str(season))
        if path.exists() and season != CURRENT_SEASON:
            print(f"pbp {season}: reusing {path.name}")
            per_season[str(season)] = prior_entry or _pbp_entry(path, _disk_mtime(path))
            continue
        if path.exists():
            recorded = prior_entry.get("through_week") if prior_entry else None
            if recorded is None:
                recorded = _pbp_entry(path, _disk_mtime(path))["through_week"]
            if recorded >= target_week:
                print(f"pbp {season}: already through week {recorded}")
                per_season[str(season)] = prior_entry or _pbp_entry(path, _disk_mtime(path))
                continue
            print(f"pbp {season}: on disk through week {recorded}, refetching through week {target_week}")

        frame = nflreadpy.load_pbp(season)
        if season == CURRENT_SEASON:
            frame = frame.filter(pl.col("week") <= target_week)
        _write_atomic(frame, path)
        per_season[str(season)] = _pbp_entry(path, _utc_now())
        print(f"pbp {season}: {per_season[str(season)]['rows']} rows, through week {per_season[str(season)]['through_week']}")
    return per_season


def _pull_pfr_rushing():
    frame = nflreadpy.load_pfr_advstats(seasons=True, stat_type="rush", summary_level="season")
    _write_atomic(frame, PFR_PATH)
    return {
        "file": PFR_PATH.name,
        "rows": int(frame.height),
        "seasons": _season_span(frame, "season"),
        "through_week": None,
        "bytes": PFR_PATH.stat().st_size,
        "pulled_at": _utc_now(),
        "source_tier": SOURCE_TIER,
    }


def _pull_players():
    frame = nflreadpy.load_players()
    _write_atomic(frame, PLAYERS_PATH)
    return {
        "file": PLAYERS_PATH.name,
        "rows": int(frame.height),
        "seasons": {
            "min": int(frame["rookie_season"].drop_nulls().min()),
            "max": int(frame["last_season"].drop_nulls().max()),
        },
        "through_week": None,
        "bytes": PLAYERS_PATH.stat().st_size,
        "pulled_at": _utc_now(),
        "source_tier": SOURCE_TIER,
    }


def _load_meta():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return {}


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = _load_meta()
    target_week = _latest_complete_week_2026()
    print(f"2026 through week: {target_week}")

    prior_pbp = meta.get("pbp", {}).get("per_season", {})
    per_season = _pull_pbp(target_week, prior_pbp)
    pbp_frames = list(per_season.values())
    meta["pbp"] = {
        "source": "nflreadpy.load_pbp",
        "file": "pbp/",
        "rows": sum(entry["rows"] for entry in pbp_frames),
        "seasons": {
            "min": min(entry["seasons"]["min"] for entry in pbp_frames),
            "max": max(entry["seasons"]["max"] for entry in pbp_frames),
        },
        "through_week": per_season[str(CURRENT_SEASON)]["through_week"],
        "bytes": sum(entry["bytes"] for entry in pbp_frames),
        "pulled_at": per_season[str(CURRENT_SEASON)]["pulled_at"],
        "source_tier": SOURCE_TIER,
        "per_season": per_season,
    }

    meta["pfr_rushing_season"] = _pull_pfr_rushing()
    print(f"pfr_rushing_season: {meta['pfr_rushing_season']['rows']} rows")
    meta["players"] = _pull_players()
    print(f"players: {meta['players']['rows']} rows")

    _write_atomic_text(META_PATH, json.dumps(meta, indent=2))
    print(f"meta.json updated: {META_PATH}")


def main():
    run()


if __name__ == "__main__":
    main()
