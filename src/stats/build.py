"""Rebuild cache/stats/nfl.duckdb from the raw nflverse files and nothing else.

Run from the repo root:
    python -m src.stats.build

Counting choices (season tables are regular season only):
- pass attempts: pbp pass_attempt, excluding sacks and two-point tries; spikes count.
- rush attempts: pbp rush_attempt, excluding two-point tries; kneels count.
- gross passing yards: pbp passing_yards; net subtracts the yards lost on sacks.
- rushing yards: rushing_yards plus lateral_rushing_yards, excluding two-point tries.
- EPA per play and success rate: pbp pass or rush plays with a non-null epa.
- points: schedules scores, never pbp total_* (D75).
"""

import argparse
import json
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "nflverse"
DB_PATH = ROOT / "cache" / "stats" / "nfl.duckdb"

MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
FIRST_STATS_SEASON = 1999
FIRST_PBP_SEASON = 2015
FIRST_CONTACT_SEASON = 2018

# Columns that player_stats fills with zeros or near zeros in seasons where nflverse has no data.
UNRECORDED = {
    "targets": (2003, 2008),  # D123
    "def_tackles_for_loss": (2003, 2011),  # D112
    "def_qb_hits": (2003, 2005),  # D112
}

PLAYER_COLUMNS = (
    "games", "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
    "sacks_suffered", "passing_epa", "carries", "rushing_yards", "rushing_tds", "rushing_epa",
    "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_epa",
    "def_sacks", "def_interceptions", "def_tackles_solo", "def_tackles_for_loss", "def_qb_hits",
    "def_pass_defended", "def_fumbles_forced", "def_tds", "fg_made", "fg_att",
)

# stat: (player_stats column name if one exists, label, lower is better, source)
PBP = "nflverse play-by-play"
SCHEDULES = "nflverse schedules"
TEAM_STATS = {
    "games": (None, "games played", False, SCHEDULES),
    "points_for": (None, "points scored", False, SCHEDULES),
    "points_against": (None, "points allowed", True, SCHEDULES),
    "points_per_game": (None, "points per game", False, SCHEDULES),
    "points_allowed_per_game": (None, "points allowed per game", True, SCHEDULES),
    "pass_attempts": ("attempts", "pass attempts", False, PBP),
    "rush_attempts": ("carries", "rush attempts", False, PBP),
    "net_passing_yards": (None, "net passing yards", False, PBP),
    "gross_passing_yards": ("passing_yards", "gross passing yards", False, PBP),
    "rushing_yards": ("rushing_yards", "rushing yards", False, PBP),
    "off_epa_per_play": (None, "offensive EPA per play", False, PBP),
    "def_epa_per_play": (None, "defensive EPA per play allowed", True, PBP),
    "off_success_rate": (None, "offensive success rate", False, PBP),
    "def_success_rate": (None, "defensive success rate allowed", True, PBP),
}


def franchise_sql(column):
    cases = " ".join(f"WHEN '{old}' THEN '{new}'" for old, new in MOVED.items())
    return f"CASE {column} {cases} ELSE {column} END"


def team_season_sql(through_week=None):
    """One row per team and season from the regular season games played through the given week."""
    cut = "" if through_week is None else f"AND week <= {int(through_week)}"
    return f"""
    WITH played AS (
        SELECT * FROM game WHERE game_type = 'REG' AND home_score IS NOT NULL
            AND season >= {FIRST_PBP_SEASON} {cut}
    ), sides AS (
        SELECT game_id, season, home_team AS team, home_score AS pf, away_score AS pa FROM played
        UNION ALL
        SELECT game_id, season, away_team, away_score, home_score FROM played
    ), joined AS (
        SELECT s.season, s.team, s.pf, s.pa, o.pass_attempts, o.rush_attempts, o.passing_yards,
            o.sack_yards, o.rushing_yards, o.plays, o.epa, o.successes,
            d.plays AS def_plays, d.epa AS def_epa, d.successes AS def_successes
        FROM sides s
        LEFT JOIN team_week o ON o.game_id = s.game_id AND o.team = s.team
        LEFT JOIN team_week d ON d.game_id = s.game_id AND d.opponent = s.team
    )
    SELECT season, team, count(*) AS games,
        sum(pf)::BIGINT AS points_for, sum(pa)::BIGINT AS points_against,
        sum(pf) / count(*) AS points_per_game, sum(pa) / count(*) AS points_allowed_per_game,
        sum(pass_attempts)::BIGINT AS pass_attempts, sum(rush_attempts)::BIGINT AS rush_attempts,
        (sum(passing_yards) - sum(sack_yards))::BIGINT AS net_passing_yards,
        sum(passing_yards)::BIGINT AS gross_passing_yards, sum(rushing_yards)::BIGINT AS rushing_yards,
        sum(epa) / sum(plays) AS off_epa_per_play, sum(def_epa) / sum(def_plays) AS def_epa_per_play,
        sum(successes) / sum(plays) AS off_success_rate,
        sum(def_successes) / sum(def_plays) AS def_success_rate
    FROM joined GROUP BY season, team
    """


def team_rank_sql(table):
    """Long form of a team_season relation with league ranks; ties share the best rank (1, 2, 2, 4)."""
    parts = []
    for stat, (_, _, ascending, _) in TEAM_STATS.items():
        order = "ASC" if ascending else "DESC"
        parts.append(f"""
        SELECT season, team, '{stat}' AS stat, {stat}::DOUBLE AS value,
            rank() OVER (PARTITION BY season ORDER BY round({stat}, 9) {order}) AS rank,
            count(*) OVER (PARTITION BY season) AS n_ranked
        FROM ({table}) WHERE {stat} IS NOT NULL""")
    return " UNION ALL ".join(parts)


def _quote(path):
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def _pbp_source(raw_dir):
    files = sorted((raw_dir / "pbp").glob("pbp_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no play-by-play files under {raw_dir / 'pbp'}")
    listed = ", ".join(_quote(f) for f in files)
    return f"read_parquet([{listed}], union_by_name=true)"


def _build_game(con, raw_dir):
    con.execute(f"""
    CREATE TABLE game AS
    SELECT game_id, season::INTEGER AS season, week::INTEGER AS week, game_type, gameday::VARCHAR AS gameday,
        {franchise_sql('home_team')} AS home_team, {franchise_sql('away_team')} AS away_team,
        home_score::INTEGER AS home_score, away_score::INTEGER AS away_score
    FROM read_parquet({_quote(raw_dir / 'schedules.parquet')})
    """)


def _build_team_week(con):
    scrimmage = "(\"pass\" = 1 OR rush = 1) AND epa IS NOT NULL"
    real = "coalesce(two_point_attempt, 0) = 0"
    con.execute(f"""
    CREATE TABLE team_week AS
    SELECT season::INTEGER AS season, week::INTEGER AS week, season_type, game_id,
        {franchise_sql('posteam')} AS team, {franchise_sql('defteam')} AS opponent,
        count(*) FILTER (pass_attempt = 1 AND coalesce(sack, 0) = 0 AND {real}) AS pass_attempts,
        count(*) FILTER (rush_attempt = 1 AND {real}) AS rush_attempts,
        coalesce(sum(passing_yards) FILTER ({real}), 0) AS passing_yards,
        coalesce(-sum(yards_gained) FILTER (sack = 1 AND {real}), 0) AS sack_yards,
        coalesce(sum(coalesce(rushing_yards, 0) + coalesce(lateral_rushing_yards, 0))
            FILTER ({real}), 0) AS rushing_yards,
        count(*) FILTER ({scrimmage}) AS plays,
        coalesce(sum(epa) FILTER ({scrimmage}), 0) AS epa,
        coalesce(sum(success) FILTER ({scrimmage}), 0) AS successes
    FROM pbp WHERE posteam IS NOT NULL AND posteam <> ''
    GROUP BY ALL
    """)


def _build_player_season(con, raw_dir):
    selected = []
    for column in PLAYER_COLUMNS:
        expression = f"s.{column}"
        if column in UNRECORDED:
            first, last = UNRECORDED[column]
            expression = f"CASE WHEN s.season BETWEEN {first} AND {last} THEN NULL ELSE s.{column} END"
        selected.append(f"{expression} AS {column}")

    # A lateral moves yards to a second receiver, who gets them as yards after the catch.
    con.execute("""
    CREATE TEMP TABLE yac AS
    SELECT player_id, season, sum(yac)::BIGINT AS yac FROM (
        SELECT receiver_player_id AS player_id, season, yards_after_catch AS yac FROM pbp
        WHERE season_type = 'REG' AND complete_pass = 1 AND coalesce(two_point_attempt, 0) = 0
        UNION ALL
        SELECT lateral_receiver_player_id, season, lateral_receiving_yards FROM pbp
        WHERE season_type = 'REG' AND complete_pass = 1 AND coalesce(two_point_attempt, 0) = 0
    ) WHERE player_id IS NOT NULL GROUP BY ALL
    """)
    # PFR adds a 2TM or 3TM total row beside the per team rows of a traded player.
    con.execute(f"""
    CREATE TEMP TABLE contact AS
    WITH totals AS (
        SELECT pfr_id, season::INTEGER AS season,
            coalesce(max(yac) FILTER (tm LIKE '_TM'), sum(yac)) AS yards_after_contact
        FROM read_parquet({_quote(raw_dir / 'pfr_rushing_season.parquet')})
        WHERE pfr_id IS NOT NULL AND season >= {FIRST_CONTACT_SEASON} GROUP BY ALL
    ), ids AS (
        SELECT DISTINCT pfr_id, gsis_id FROM read_parquet({_quote(raw_dir / 'players.parquet')})
        WHERE pfr_id IS NOT NULL AND gsis_id IS NOT NULL
    )
    SELECT gsis_id AS player_id, season, sum(yards_after_contact)::BIGINT AS yards_after_contact
    FROM totals JOIN ids USING (pfr_id) GROUP BY ALL
    """)
    con.execute(f"""
    CREATE TABLE player_season AS
    SELECT s.player_id, s.player_display_name AS player_name, s.position, s.position_group,
        s.season::INTEGER AS season, {franchise_sql('s.recent_team')} AS team, {', '.join(selected)},
        CASE WHEN s.season >= {FIRST_PBP_SEASON} AND s.receptions > 0 THEN y.yac END
            AS receiving_yards_after_catch,
        s.receiving_yards_after_catch AS source_receiving_yards_after_catch,
        c.yards_after_contact
    FROM read_parquet({_quote(raw_dir / 'player_stats_reg.parquet')}) s
    LEFT JOIN yac y ON y.player_id = s.player_id AND y.season = s.season
    LEFT JOIN contact c ON c.player_id = s.player_id AND c.season = s.season
    WHERE s.player_id IS NOT NULL AND s.player_id <> '0' AND s.season >= {FIRST_STATS_SEASON}
    """)


def _build_meta(con, raw_dir):
    meta = json.loads((raw_dir / "meta.json").read_text(encoding="utf-8"))
    pulled = [v["pulled_at"] for v in meta.values() if isinstance(v, dict) and v.get("pulled_at")]
    rows = [("through_week", str(meta["through_week"])), ("as_of", max(pulled)[:10])]
    con.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
    con.executemany("INSERT INTO meta VALUES (?, ?)", rows)


def build(raw_dir=RAW_DIR, db_path=DB_PATH):
    """Build the database beside the target and swap it in, so a failed build leaves the old one."""
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    staging = db_path.with_name(db_path.name + ".building")
    staging.unlink(missing_ok=True)
    con = duckdb.connect(str(staging))
    try:
        con.execute(f"CREATE TEMP VIEW pbp AS SELECT * FROM {_pbp_source(raw_dir)}")
        _build_game(con, raw_dir)
        _build_team_week(con)
        _build_player_season(con, raw_dir)
        con.execute(f"CREATE TABLE team_season AS {team_season_sql()}")
        con.execute(f"CREATE TABLE team_season_rank AS {team_rank_sql('SELECT * FROM team_season')}")
        _build_meta(con, raw_dir)
        tables = ("player_season", "team_week", "team_season", "team_season_rank", "game")
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
    finally:
        con.close()
    os.replace(staging, db_path)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", default=RAW_DIR)
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args()
    for table, rows in build(args.raw_dir, args.db).items():
        print(f"{table}: {rows:,} rows")


if __name__ == "__main__":
    main()
