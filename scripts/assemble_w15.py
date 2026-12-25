"""Assemble data/raw/nflverse_w15_build/ from the pinned Week 14 files and the Week 15 copy.

    python scripts/assemble_w15.py
    python -m src.stats.build --raw-dir data/raw/nflverse_w15_build

The Week 14 folder is pinned by the corpus manifest and the nflverse files published after 2026-12-24 already
hold Week 16 games, so neither can be refreshed in place.
"""

import json
import shutil
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "raw" / "nflverse"
NEW = ROOT / "data" / "raw" / "nflverse_2026w15"
OUT = ROOT / "data" / "raw" / "nflverse_w15_build"
SEASON = 2026


def main():
    (OUT / "pbp").mkdir(parents=True, exist_ok=True)
    for name in ("schedules", "players", "pfr_rushing_season"):
        shutil.copyfile(NEW / f"{name}.parquet", OUT / f"{name}.parquet")
    for path in (OLD / "pbp").glob("pbp_*.parquet"):
        if path.name != f"pbp_{SEASON}.parquet":
            shutil.copyfile(path, OUT / "pbp" / path.name)
    shutil.copyfile(NEW / f"pbp_{SEASON}.parquet", OUT / "pbp" / f"pbp_{SEASON}.parquet")
    con = duckdb.connect()
    for name in ("player_stats_reg", "player_stats_week"):
        old, new = (OLD / f"{name}.parquet").as_posix(), (NEW / f"{name}_{SEASON}.parquet").as_posix()
        out = (OUT / f"{name}.parquet").as_posix()
        # the new weekly file has 152 columns and the old one 117
        con.execute(f"COPY (SELECT * FROM read_parquet('{old}') WHERE season <> {SEASON} UNION ALL BY NAME "
                    f"SELECT * FROM read_parquet('{new}')) TO '{out}' (FORMAT parquet)")
        print(name, con.execute(f"SELECT count(*), count(*) FILTER (season = {SEASON}) FROM '{out}'").fetchone())
    meta = json.loads((NEW / "meta.json").read_text(encoding="utf-8"))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("through_week", meta["through_week"])


if __name__ == "__main__":
    main()
