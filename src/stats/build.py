"""Rebuild cache/stats/nfl.duckdb from the raw nflverse files and nothing else.

Run from the repo root:
    python -m src.stats.build

Counting choices (season tables are regular season only):
- pass attempts: pbp pass_attempt, excluding sacks and two-point tries; spikes count.
- rush attempts: pbp rush_attempt, excluding two-point tries; kneels count.
- gross passing yards: pbp passing_yards; net subtracts the yards lost on sacks.
- rushing yards: rushing_yards plus lateral_rushing_yards, excluding two-point tries.
- player box-score counts: the player_stats files, which already leave out two-point tries and include lateral yards.
- team EPA per play and success rate (offense and defense): pbp pass or rush plays with a non-null epa, excluding
  two-point tries, kneels and spikes. Penalty plays that nflverse flags pass or rush stay in.
- points: schedules scores, never pbp total_* (D75).
- player_week: the regular season weekly rows of player_stats_week.parquet; its sums rebuild player_season. Where
  the weekly file's targets or rushing yards miss the season row and pbp matches it, pbp supplies the weeks (D131).
- player_week_rate (2015 on): the only source for player EPA and success rates. The player_stats EPA columns count
  two-point tries (D132). Every part excludes two-point tries, kneels, spikes and plays without an epa; a rate is a
  ratio of sums. Carries (a rush is a carry) are rush attempts, scrambles included, with epa and success. Targets
  are pass attempts that name a receiver, with epa and success; receptions are the completed ones, with their epa.
  Lateral receivers and rushers get no carry, target or epa. Dropbacks are qb_dropback plays (attempts, sacks and
  scrambles) with qb_epa, credited to passer_id, or to the rusher on a scramble that has none. Throws are the
  dropbacks that end in a pass attempt, so sacks and scrambles are out.
- defensive touchdowns: def_tds holds interception returns only, and fumble returns sit in fumble_recovery_tds. For
  2015 to 2025 the two never overlap: def_tds equals the pbp interception touchdowns in all 605 defender seasons
  with one, and the sum misses pbp only in 8 seasons whose recovery was on special teams. The column also holds an
  offensive player's recoveries of his own team's fumbles, so it is kept for defenders only.
- connection (2015 on): pass attempts that name a passer and a receiver, excluding two-point tries and spikes. A
  lateral receiver gets the lateral yards and any touchdown under the same passer, with no target or reception.
  Yards from a second or later lateral come from the weekly file (D119).
- pbp player stats (2015 on, grouped by player id per D93): red zone targets and carries are pass or rush
  attempts with yardline_100 <= 20 (two-point tries excluded); rushing success rate counts rush attempts with a
  non-null epa, kneels and two-point tries excluded; CPOE is the mean cpoe over attempts that carry one.
- team turnovers: interceptions charged to the passing team plus lost fumbles charged to the fumbling team
  (fumbled_1_team), two-point tries excluded. Takeaways are the opponent's turnovers; sacks are sack plays.
- team plays and yards per play: rush attempts + pass attempts + sacks; yards are rushing + gross passing - sack yards.
- red zone drives: possessions rebuilt from play order (a kickoff belongs to the receiving team), because the
  nflverse drive id merges possessions in some games (D109). A red zone drive has a pass or run with
  yardline_100 <= 20; it counts as a touchdown drive when the offense scores on a pass or run.
- third down rate counts plays flagged third_down_converted or third_down_failed.
- rate columns are stored as percentages (0 to 100).
"""

import argparse
import json
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "nflverse"
DB_PATH = ROOT / "cache" / "stats" / "nfl.duckdb"

# JAC is the 2001 and 2002 weekly file's code for the team every other file calls JAX (D145)
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX"}
NOT_TWO_POINT = "coalesce(two_point_attempt, 0) = 0"
RATE_PLAY = f"{NOT_TWO_POINT} AND coalesce(qb_kneel, 0) = 0 AND coalesce(qb_spike, 0) = 0 AND epa IS NOT NULL"
RATE_COLUMNS = ("carries", "carry_epa", "carry_successes", "targets", "target_epa", "target_successes", "receptions",
                "reception_epa", "dropbacks", "dropback_epa", "throws", "throw_epa")
FIRST_STATS_SEASON = 1999
FIRST_PBP_SEASON = 2015
FIRST_CONTACT_SEASON = 2018

# Columns that player_stats fills with zeros or near zeros in seasons where nflverse has no data.
UNRECORDED = {
    "targets": (2003, 2008),  # D123, D126
    "receiving_air_yards": (1999, 2008),  # season sums are 0 to 11,000 against 135,000 or more from 2009
    "passing_air_yards": (1999, 2005),  # same check; 2006 on matches the receiving total
    "def_tackles_for_loss": (2003, 2011),  # D112
    "def_qb_hits": (2003, 2005),  # D112
}

# player_stats columns beyond PLAYER_COLUMNS that the weekly and season tables both keep
EXTRA_COLUMNS = ("receiving_air_yards", "passing_air_yards", "special_teams_tds")
DEFENSE_GROUPS = ("DL", "LB", "DB")
FUMBLE_RETURN_TDS = (f"CASE WHEN {{0}}.position_group IN {DEFENSE_GROUPS} THEN coalesce({{0}}.fumble_recovery_tds, 0) "
                     "ELSE 0 END AS fumble_return_tds")
# The weekly file's EPA and rushing first down columns disagree with the season file and with pbp (D129), so
# player_week leaves out the EPA columns and rebuilds rushing first downs from pbp.
WEEKLY_EPA = ("passing_epa", "rushing_epa", "receiving_epa")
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
    "points_for": (None, "points scored by the team", False, SCHEDULES),
    "points_against": (None, "points allowed to opponents", True, SCHEDULES),
    "points_per_game": (None, "points scored per game by the team", False, SCHEDULES),
    "points_allowed_per_game": (None, "points allowed per game to opponents", True, SCHEDULES),
    "pass_attempts": ("attempts", "pass attempts by the offense", False, PBP),
    "rush_attempts": ("carries", "rush attempts by the offense", False, PBP),
    "net_passing_yards": (None, "net passing yards by the offense", False, PBP),
    "gross_passing_yards": ("passing_yards", "gross passing yards by the offense", False, PBP),
    "rushing_yards": ("rushing_yards", "rushing yards by the offense", False, PBP),
    "off_epa_per_play": (None, "offensive EPA per play", False, PBP),
    "def_epa_per_play": (None, "defensive EPA per play allowed", True, PBP),
    "off_success_rate": (None, "offensive success rate (percent)", False, PBP),
    "def_success_rate": (None, "defensive success rate allowed (percent)", True, PBP),
    "plays": (None, "offensive plays (rushes, pass attempts and sacks)", False, PBP),
    "yards_per_play": (None, "yards per play by the offense (rushing plus net passing yards)", False, PBP),
    "third_down_rate": (None, "third down conversion rate by the offense (percent)", False, PBP),
    "red_zone_td_rate": (None, "red zone touchdown rate by the offense (percent of red zone drives)", False, PBP),
    "turnovers": (None, "turnovers by the offense (interceptions thrown plus fumbles lost)", True, PBP),
    "takeaways": (None, "takeaways by the defense (opponent interceptions thrown plus fumbles lost)", False, PBP),
    "sacks": (None, "sacks by the defense", False, PBP),
    "sacks_allowed": (None, "sacks allowed by the offense", True, PBP),
    "pass_attempts_allowed": (None, "pass attempts against the defense", True, PBP),
    "rush_attempts_allowed": (None, "rush attempts against the defense", True, PBP),
    "net_passing_yards_allowed": (None, "net passing yards allowed by the defense", True, PBP),
    "rushing_yards_allowed": (None, "rushing yards allowed by the defense", True, PBP),
    "yards_allowed": (None, "total yards allowed by the defense (rushing plus net passing)", True, PBP),
    "total_yards": (None, "total yards by the offense (rushing plus net passing)", False, PBP),
    "yards_per_play_allowed": (None, "yards per play allowed by the defense (rushing plus net passing yards)", True,
                               PBP),
    "third_down_rate_allowed": (None, "third down conversion rate allowed by the defense (percent)", True, PBP),
    "red_zone_td_rate_allowed": (None, "red zone touchdown rate allowed by the defense (percent of red zone drives)",
                                 True, PBP),
}
# Counting team stats that also answer "per game" through <stat>_per_game.
TEAM_COUNTING = ("points_for", "points_against", "pass_attempts", "rush_attempts", "net_passing_yards", "gross_passing_yards", "rushing_yards",
                 "plays", "turnovers", "takeaways", "sacks", "sacks_allowed", "pass_attempts_allowed",
                 "rush_attempts_allowed", "net_passing_yards_allowed", "rushing_yards_allowed", "yards_allowed",
                 "total_yards")
for _stat in TEAM_COUNTING:
    _column, _label, _lower, _source = TEAM_STATS[_stat]
    TEAM_STATS[f"{_stat}_per_game"] = (None, f"{_label.split(' (')[0]} per game", _lower, _source)


def franchise_sql(column):
    cases = " ".join(f"WHEN '{old}' THEN '{new}'" for old, new in MOVED.items())
    return f"CASE {column} {cases} ELSE {column} END"


def passer_rating_sql(completions, attempts, yards, tds, interceptions):
    """The NFL passer rating; each of the four components is clamped to 0 through 2.375."""
    def clamp(part):
        return f"least(greatest({part}, 0), 2.375)"

    a = f"nullif({attempts}, 0)::DOUBLE"
    parts = (f"({completions} / {a} - 0.3) * 5", f"({yards} / {a} - 3) * 0.25", f"{tds} / {a} * 20",
             f"2.375 - {interceptions} / {a} * 25")
    return f"(({' + '.join(clamp(p) for p in parts)}) / 6 * 100)"


def team_season_sql(through_week=None, keep=None):
    """One row per team and season from the regular season games played through the given week.

    keep is an extra SQL condition over season, week and team, for a team's own subset of games."""
    cut = "" if through_week is None else f"AND week <= {int(through_week)}"
    per_game = ", ".join(f"{c}::DOUBLE / games AS {c}_per_game" for c in TEAM_COUNTING)

    def yards(side):
        return f"(sum({side}.rushing_yards) + sum({side}.passing_yards) - sum({side}.sack_yards))"

    def snaps(side):
        return f"(sum({side}.pass_attempts) + sum({side}.rush_attempts) + sum({side}.sacks))"

    return f"""
    WITH played AS (
        SELECT * FROM game WHERE game_type = 'REG' AND home_score IS NOT NULL
            AND season >= {FIRST_PBP_SEASON} {cut}
    ), sides AS (
        SELECT * FROM (
            SELECT game_id, season, week, home_team AS team, home_score AS pf, away_score AS pa FROM played
            UNION ALL
            SELECT game_id, season, week, away_team, away_score, home_score FROM played
        ) {f"WHERE {keep}" if keep else ""}
    ), totals AS (
        SELECT s.season, s.team, count(*) AS games,
            sum(s.pf)::BIGINT AS points_for, sum(s.pa)::BIGINT AS points_against,
            sum(s.pf) / count(*) AS points_per_game, sum(s.pa) / count(*) AS points_allowed_per_game,
            sum(o.pass_attempts)::BIGINT AS pass_attempts, sum(o.rush_attempts)::BIGINT AS rush_attempts,
            (sum(o.passing_yards) - sum(o.sack_yards))::BIGINT AS net_passing_yards,
            sum(o.passing_yards)::BIGINT AS gross_passing_yards, sum(o.rushing_yards)::BIGINT AS rushing_yards,
            sum(o.epa) / sum(o.plays) AS off_epa_per_play, sum(d.epa) / sum(d.plays) AS def_epa_per_play,
            sum(o.successes) / sum(o.plays) AS off_success_rate,
            sum(d.successes) / sum(d.plays) AS def_success_rate,
            {snaps("o")}::BIGINT AS plays, {yards("o")}::BIGINT AS total_yards,
            {yards("o")}::DOUBLE / nullif({snaps("o")}, 0) AS yards_per_play,
            100.0 * sum(o.third_conv) / nullif(sum(o.third_att), 0) AS third_down_rate,
            100.0 * sum(o.rz_tds) / nullif(sum(o.rz_drives), 0) AS red_zone_td_rate,
            sum(o.turnovers)::BIGINT AS turnovers, sum(d.turnovers)::BIGINT AS takeaways,
            sum(d.sacks)::BIGINT AS sacks, sum(o.sacks)::BIGINT AS sacks_allowed,
            sum(d.pass_attempts)::BIGINT AS pass_attempts_allowed,
            sum(d.rush_attempts)::BIGINT AS rush_attempts_allowed,
            (sum(d.passing_yards) - sum(d.sack_yards))::BIGINT AS net_passing_yards_allowed,
            sum(d.rushing_yards)::BIGINT AS rushing_yards_allowed, {yards("d")}::BIGINT AS yards_allowed,
            {yards("d")}::DOUBLE / nullif({snaps("d")}, 0) AS yards_per_play_allowed,
            100.0 * sum(d.third_conv) / nullif(sum(d.third_att), 0) AS third_down_rate_allowed,
            100.0 * sum(d.rz_tds) / nullif(sum(d.rz_drives), 0) AS red_zone_td_rate_allowed
        FROM sides s
        LEFT JOIN team_week o ON o.game_id = s.game_id AND o.team = s.team
        LEFT JOIN team_week d ON d.game_id = s.game_id AND d.opponent = s.team
        GROUP BY s.season, s.team
    )
    SELECT *, {per_game} FROM totals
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


def target_share_sql(window="", who=""):
    """Percent of team targets in the games he played: his targets over his teams' targets in the weeks where he
    has a player_week row. window and who are extra conditions on those rows."""
    return f"""
    WITH mine AS (
        SELECT player_id, season, team, week, targets FROM player_week WHERE targets IS NOT NULL {window} {who}
    )
    SELECT m.player_id, m.season, sum(m.targets) AS mine, sum(t.targets) AS team_targets,
        100.0 * sum(m.targets) / nullif(sum(t.targets), 0) AS target_share
    FROM mine m JOIN team_target_week t ON t.season = m.season AND t.team = m.team AND t.week = m.week
    GROUP BY ALL
    """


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
        home_score::INTEGER AS home_score, away_score::INTEGER AS away_score,
        coalesce(div_game, 0) = 1 AS div_game, location, weekday, gametime, stadium
    FROM read_parquet({_quote(raw_dir / 'schedules.parquet')})
    """)


def _build_team_week(con):
    scrimmage = f"(\"pass\" = 1 OR rush = 1) AND {RATE_PLAY}"
    real = NOT_TWO_POINT
    con.execute(f"""
    CREATE TEMP TABLE team_week_base AS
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
        coalesce(sum(success) FILTER ({scrimmage}), 0) AS successes,
        count(*) FILTER (sack = 1 AND {real}) AS sacks,
        count(*) FILTER (third_down_converted = 1 AND {real}) AS third_conv,
        count(*) FILTER ((third_down_converted = 1 OR third_down_failed = 1) AND {real}) AS third_att
    FROM pbp WHERE posteam IS NOT NULL AND posteam <> ''
    GROUP BY ALL
    """)
    # A fumble is charged to the fumbling team, which on a kick return is not the team with the ball.
    con.execute(f"""
    CREATE TEMP TABLE turnover_week AS
    SELECT game_id, team, count(*)::BIGINT AS turnovers FROM (
        SELECT game_id, {franchise_sql('posteam')} AS team FROM pbp
        WHERE interception = 1 AND {real} AND posteam IS NOT NULL AND posteam <> ''
        UNION ALL
        SELECT game_id, {franchise_sql('coalesce(fumbled_1_team, posteam)')} FROM pbp
        WHERE fumble_lost = 1 AND {real} AND posteam IS NOT NULL AND posteam <> ''
    ) GROUP BY ALL
    """)
    con.execute(f"""
    CREATE TEMP TABLE red_zone_week AS
    WITH plays AS (
        SELECT game_id, play_id, play_type, yardline_100, touchdown, td_team,
            CASE WHEN play_type = 'kickoff' THEN defteam ELSE posteam END AS owner
        FROM pbp
        WHERE play_type IN ('pass', 'run', 'qb_kneel', 'qb_spike', 'punt', 'field_goal', 'kickoff') AND {real}
            AND posteam IS NOT NULL AND posteam <> ''
    ), flagged AS (
        SELECT *, CASE WHEN owner IS DISTINCT FROM lag(owner) OVER w THEN 1 ELSE 0 END AS starts
        FROM plays WINDOW w AS (PARTITION BY game_id ORDER BY play_id)
    ), numbered AS (
        SELECT *, sum(starts) OVER (PARTITION BY game_id ORDER BY play_id) AS drive_no FROM flagged
    ), drives AS (
        SELECT game_id, drive_no, owner,
            coalesce(bool_or(play_type IN ('pass', 'run') AND yardline_100 <= 20), false) AS red_zone,
            coalesce(bool_or(play_type IN ('pass', 'run') AND touchdown = 1 AND td_team = owner), false) AS scored
        FROM numbered GROUP BY ALL
    )
    SELECT game_id, {franchise_sql('owner')} AS team,
        count(*) FILTER (red_zone)::BIGINT AS rz_drives, count(*) FILTER (red_zone AND scored)::BIGINT AS rz_tds
    FROM drives GROUP BY ALL
    """)
    con.execute("""
    CREATE TABLE team_week AS
    SELECT b.*, coalesce(t.turnovers, 0) AS turnovers, coalesce(r.rz_drives, 0) AS rz_drives,
        coalesce(r.rz_tds, 0) AS rz_tds
    FROM team_week_base b
    LEFT JOIN turnover_week t ON t.game_id = b.game_id AND t.team = b.team
    LEFT JOIN red_zone_week r ON r.game_id = b.game_id AND r.team = b.team
    """)


def _recorded(column, source="w"):
    """The column with its unrecorded seasons nulled."""
    if column not in UNRECORDED:
        return f"{source}.{column}"
    first, last = UNRECORDED[column]
    return f"CASE WHEN {source}.season BETWEEN {first} AND {last} THEN NULL ELSE {source}.{column} END"


def _build_pbp_weeks(con):
    """One row per player, season and week with the pbp counts. Grouped by id, never by name (D93)."""
    real = NOT_TWO_POINT
    counted = "(epa IS NOT NULL AND coalesce(qb_kneel, 0) = 0)::INTEGER"
    zeros = ("yac", "rz_targets", "rz_carries", "rush_successes", "rush_success_plays", "rushes_10", "rushes_20",
             "rush_fd", "cpoe_sum", "cpoe_n")

    def role(player_id, values, where):
        row = {z: "0" for z in zeros} | values
        columns = ", ".join(f"{row[z]} AS {z}" for z in zeros)
        return (f"SELECT {player_id} AS player_id, season, week, {columns} FROM pbp "
                f"WHERE season_type = 'REG' AND {player_id} IS NOT NULL AND {where}")

    parts = (
        role("receiver_player_id", {"yac": "coalesce(yards_after_catch, 0)"}, f"complete_pass = 1 AND {real}"),
        role("receiver_player_id", {"rz_targets": "(yardline_100 <= 20)::INTEGER"},
             f"pass_attempt = 1 AND {real}"),
        role("lateral_receiver_player_id", {"yac": "coalesce(lateral_receiving_yards, 0)"},
             f"complete_pass = 1 AND {real}"),
        role("rusher_player_id", {"rz_carries": "(yardline_100 <= 20)::INTEGER",
                                  "rush_successes": f"coalesce(success, 0)::INTEGER * {counted}",
                                  "rush_success_plays": counted,
                                  "rushes_10": "(rushing_yards >= 10)::INTEGER",
                                  "rushes_20": "(rushing_yards >= 20)::INTEGER",
                                  "rush_fd": "coalesce(first_down_rush, 0)::INTEGER"},
             f"rush_attempt = 1 AND {real}"),
        role("passer_player_id", {"cpoe_sum": "coalesce(cpoe, 0)", "cpoe_n": "(cpoe IS NOT NULL)::INTEGER"},
             f"pass_attempt = 1 AND {real}"),
    )
    con.execute(f"""
    CREATE TEMP TABLE pbp_player_week AS
    SELECT player_id, season::INTEGER AS season, week::INTEGER AS week,
        {', '.join(f'sum({z})::BIGINT AS {z}' for z in zeros if z not in ('cpoe_sum',))},
        sum(cpoe_sum) AS cpoe_sum
    FROM ({' UNION ALL '.join(parts)}) GROUP BY ALL
    """)


WEEK_COLUMNS = tuple(c for c in PLAYER_COLUMNS if c != "games" and c not in WEEKLY_EPA) + EXTRA_COLUMNS
# columns whose weekly sums must rebuild the season row
RECONCILED = WEEK_COLUMNS + ("fumble_return_tds", "receiving_yards_after_catch", "red_zone_targets", "red_zone_carries", "rush_successes",
                             "rush_success_plays", "cpoe_n", "rushes_10_plus", "rushes_20_plus", "rushing_first_downs")


def _gated(season, active, value):
    """A pbp count for players with activity in a pbp season. Null elsewhere, so absent never reads as zero."""
    return f"CASE WHEN {season} >= {FIRST_PBP_SEASON} AND {active} THEN coalesce({value}, 0) END"


def _build_player_week(con, raw_dir):
    selected = ", ".join(f"{_recorded(c)} AS {c}" for c in WEEK_COLUMNS)
    con.execute(f"""
    CREATE TABLE player_week AS
    SELECT w.player_id, w.player_display_name AS player_name, w.position, w.position_group,
        w.season::INTEGER AS season, w.week::INTEGER AS week, {franchise_sql('w.team')} AS team, 1 AS games,
        {selected}, {FUMBLE_RETURN_TDS.format('w')},
        {_gated('w.season', 'w.receptions > 0', 'p.yac')} AS receiving_yards_after_catch,
        {_gated('w.season', 'w.targets > 0', 'p.rz_targets')} AS red_zone_targets,
        {_gated('w.season', 'w.carries > 0', 'p.rz_carries')} AS red_zone_carries,
        {_gated('w.season', 'w.carries > 0', 'p.rush_successes')} AS rush_successes,
        {_gated('w.season', 'w.carries > 0', 'p.rush_success_plays')} AS rush_success_plays,
        {_gated('w.season', 'w.carries > 0', 'p.rush_fd')} AS rushing_first_downs,
        {_gated('w.season', 'w.carries > 0', 'p.rushes_10')} AS rushes_10_plus,
        {_gated('w.season', 'w.carries > 0', 'p.rushes_20')} AS rushes_20_plus,
        {_gated('w.season', 'w.attempts > 0', 'p.cpoe_sum')} AS cpoe_sum,
        {_gated('w.season', 'w.attempts > 0', 'p.cpoe_n')} AS cpoe_n
    FROM read_parquet({_quote(raw_dir / 'player_stats_week.parquet')}) w
    LEFT JOIN pbp_player_week p ON p.player_id = w.player_id AND p.season = w.season AND p.week = w.week
    WHERE w.player_id IS NOT NULL AND w.player_id <> '0' AND w.season >= {FIRST_STATS_SEASON}
        AND w.season_type = 'REG'
    """)
    _repair_week_rows(con, raw_dir)
    con.execute("""
    CREATE TABLE team_target_week AS
    SELECT season, team, week, sum(targets)::BIGINT AS targets FROM player_week WHERE targets IS NOT NULL GROUP BY ALL
    """)


def _repair_week_rows(con, raw_dir):
    """Take a player's weekly targets or rushing yards from pbp where the weekly file misses the season row and
    pbp matches it (D131)."""
    sources = {
        "targets": (("receiver_player_id", "1", "pass_attempt = 1"),),
        "rushing_yards": (
            ("rusher_player_id", "coalesce(rushing_yards, 0)", "rush_attempt = 1"),
            ("lateral_rusher_player_id", "coalesce(lateral_rushing_yards, 0)", "lateral_rushing_yards IS NOT NULL")),
    }
    for column, roles in sources.items():
        events = " UNION ALL ".join(
            f"SELECT {player_id} AS player_id, season, week, {value} AS n FROM pbp "
            f"WHERE season_type = 'REG' AND {NOT_TWO_POINT} AND {player_id} IS NOT NULL AND {where}"
            for player_id, value, where in roles)
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE repair_source AS
        SELECT player_id, season::INTEGER AS season, week::INTEGER AS week, sum(n) AS n FROM ({events}) GROUP BY ALL
        """)
        con.execute(f"""
        UPDATE player_week SET {column} = coalesce((SELECT p.n FROM repair_source p
            WHERE p.player_id = player_week.player_id AND p.season = player_week.season
                AND p.week = player_week.week), 0)
        WHERE (player_id, season) IN (
            SELECT (s.player_id, s.season::INTEGER)
            FROM read_parquet({_quote(raw_dir / 'player_stats_reg.parquet')}) s
            JOIN (SELECT player_id, season, sum({column}) AS n FROM player_week GROUP BY ALL) w
                ON w.player_id = s.player_id AND w.season = s.season
            JOIN (SELECT player_id, season, sum(n) AS n FROM repair_source GROUP BY ALL) p
                ON p.player_id = s.player_id AND p.season = s.season
            WHERE w.n <> s.{column} AND p.n = s.{column})
        """)


def _build_player_week_rate(con):
    """Sums and counts behind EPA and success rates, so any week window is a ratio of sums."""
    def role(player_id, values, where):
        row = ", ".join(f"{values.get(c, '0')} AS {c}" for c in RATE_COLUMNS)
        return (f"SELECT {player_id} AS player_id, season, week, {franchise_sql('posteam')} AS team, {row} FROM pbp "
                f"WHERE season_type = 'REG' AND {RATE_PLAY} AND {player_id} IS NOT NULL AND {where}")

    success = "coalesce(success, 0)"
    complete = "coalesce(complete_pass, 0)"
    # passer_player_id is empty on scrambles, and passer_id is empty on some direct snap scrambles
    dropper = "coalesce(passer_id, CASE WHEN qb_scramble = 1 THEN rusher_player_id END)"
    parts = (
        role("rusher_player_id", {"carries": "1", "carry_epa": "epa", "carry_successes": success},
             "rush_attempt = 1"),
        role("receiver_player_id", {"targets": "1", "target_epa": "epa", "target_successes": success,
                                    "receptions": complete, "reception_epa": f"epa * {complete}"},
             "pass_attempt = 1"),
        role(dropper, {"dropbacks": "1", "dropback_epa": "qb_epa"}, "qb_dropback = 1"),
        role("passer_player_id", {"throws": "1", "throw_epa": "qb_epa"},
             "pass_attempt = 1 AND coalesce(sack, 0) = 0"),
    )
    sums = ", ".join(f"sum({c}){'' if c.endswith('_epa') else '::BIGINT'} AS {c}" for c in RATE_COLUMNS)
    con.execute(f"""
    CREATE TABLE player_week_rate AS
    SELECT player_id, season::INTEGER AS season, week::INTEGER AS week, team, {sums}
    FROM ({' UNION ALL '.join(parts)}) GROUP BY ALL
    """)


def _build_connection(con):
    """One row per passer, receiver, season, week and team. Needs player_week."""
    team = franchise_sql("posteam")
    throws = (f"season_type = 'REG' AND pass_attempt = 1 AND {NOT_TWO_POINT} AND coalesce(qb_spike, 0) = 0 "
              "AND passer_player_id IS NOT NULL")

    def side(receiver, targets, receptions, yards):
        return f"""
        SELECT passer_player_id AS passer_id, {receiver} AS receiver_id, season::INTEGER AS season,
            week::INTEGER AS week, {team} AS team, {targets} AS targets, {receptions} AS receptions,
            coalesce({yards}, 0) AS receiving_yards,
            coalesce(pass_touchdown = 1 AND td_player_id = {receiver}, false)::INTEGER AS receiving_tds
        FROM pbp WHERE {throws} AND {receiver} IS NOT NULL"""

    caught = side("receiver_player_id", "1", "coalesce(complete_pass, 0)", "receiving_yards")
    lateraled = side("lateral_receiver_player_id", "0", "0", "lateral_receiving_yards")
    con.execute(f"""
    CREATE TABLE connection AS
    WITH charted AS ({caught} UNION ALL {lateraled}),
    received AS (
        SELECT receiver_id, season, week, team, sum(receiving_yards) AS yards FROM charted GROUP BY ALL
    ), lateral_passer AS (
        SELECT season::INTEGER AS season, week::INTEGER AS week, {team} AS team,
            any_value(passer_player_id) AS passer_id
        FROM pbp WHERE {throws} AND lateral_reception = 1
        GROUP BY ALL HAVING count(DISTINCT passer_player_id) = 1
    ), uncharted AS (
        SELECT l.passer_id, w.player_id AS receiver_id, w.season, w.week, w.team, 0 AS targets, 0 AS receptions,
            w.receiving_yards - coalesce(r.yards, 0) AS receiving_yards, 0 AS receiving_tds
        FROM lateral_passer l
        JOIN player_week w ON w.season = l.season AND w.week = l.week AND w.team = l.team
        LEFT JOIN received r ON r.receiver_id = w.player_id AND r.season = w.season AND r.week = w.week
            AND r.team = w.team
        WHERE w.receiving_yards <> coalesce(r.yards, 0)
    )
    SELECT passer_id, receiver_id, season, week, team, sum(targets)::BIGINT AS targets,
        sum(receptions)::BIGINT AS receptions, sum(receiving_yards)::BIGINT AS receiving_yards,
        sum(receiving_tds)::BIGINT AS receiving_tds
    FROM (SELECT * FROM charted UNION ALL SELECT * FROM uncharted) GROUP BY ALL
    """)


def _build_player_season(con, raw_dir):
    selected = ", ".join(f"{_recorded(c, 's')} AS {c}" for c in PLAYER_COLUMNS + EXTRA_COLUMNS)
    selected += f", s.rushing_first_downs, {FUMBLE_RETURN_TDS.format('s')}"
    con.execute("""
    CREATE TEMP TABLE pbp_season AS
    SELECT player_id, season, sum(yac) AS yac, sum(rz_targets) AS rz_targets, sum(rz_carries) AS rz_carries,
        sum(rush_successes) AS rush_successes, sum(rush_success_plays) AS rush_success_plays,
        sum(cpoe_sum) AS cpoe_sum, sum(cpoe_n) AS cpoe_n, sum(rushes_10) AS rushes_10, sum(rushes_20) AS rushes_20
    FROM pbp_player_week GROUP BY ALL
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
        s.season::INTEGER AS season, {franchise_sql('s.recent_team')} AS team, {selected},
        s.rushing_10 AS rushes_10_plus, s.rushing_20 AS rushes_20_plus,
        {_gated('s.season', 's.receptions > 0', 'y.yac')} AS receiving_yards_after_catch,
        {_gated('s.season', 's.targets > 0', 'y.rz_targets')} AS red_zone_targets,
        {_gated('s.season', 's.carries > 0', 'y.rz_carries')} AS red_zone_carries,
        {_gated('s.season', 's.carries > 0', 'y.rush_successes')} AS rush_successes,
        {_gated('s.season', 's.carries > 0', 'y.rush_success_plays')} AS rush_success_plays,
        {_gated('s.season', 's.attempts > 0', 'y.cpoe_sum')} AS cpoe_sum,
        {_gated('s.season', 's.attempts > 0', 'y.cpoe_n')} AS cpoe_n,
        t.target_share,
        s.receiving_yards_after_catch AS source_receiving_yards_after_catch,
        c.yards_after_contact
    FROM read_parquet({_quote(raw_dir / 'player_stats_reg.parquet')}) s
    LEFT JOIN pbp_season y ON y.player_id = s.player_id AND y.season = s.season
    LEFT JOIN contact c ON c.player_id = s.player_id AND c.season = s.season
    LEFT JOIN ({target_share_sql()}) t ON t.player_id = s.player_id AND t.season = s.season
    WHERE s.player_id IS NOT NULL AND s.player_id <> '0' AND s.season >= {FIRST_STATS_SEASON}
    """)


def reconcile(con, tolerance=0.001):
    """[(season, column, rows)] where the weekly sums of player_week differ from player_season, plus the
    season rows with no weekly rows (column "no_week_rows") and the weekly players with no season row."""
    sums = ", ".join(f"sum({c}) AS {c}" for c in RECONCILED)
    # rushes of 10 and 20 yards and rushing first downs exist weekly only where pbp does
    since = {c: f"s.season >= {FIRST_PBP_SEASON} AND " for c in ("rushes_10_plus", "rushes_20_plus", "rushing_first_downs")}
    checks = ", ".join(
        f"count(*) FILTER ({since.get(c, '')}abs(coalesce(s.{c}, 0) - coalesce(w.{c}, 0)) > {tolerance}) AS {c}"
        for c in RECONCILED)
    found = con.execute(f"""
        WITH w AS (SELECT player_id, season, count(*) AS games, {sums} FROM player_week GROUP BY ALL)
        SELECT s.season, count(*) FILTER (w.player_id IS NULL) AS no_week_rows,
            count(*) FILTER (abs(coalesce(s.games, 0) - coalesce(w.games, 0)) > 0) AS games, {checks}
        FROM player_season s LEFT JOIN w ON w.player_id = s.player_id AND w.season = s.season
        GROUP BY s.season ORDER BY s.season""")
    names = [d[0] for d in found.description]
    out = [(row[0], column, row[i]) for row in found.fetchall()
           for i, column in enumerate(names) if i > 0 and row[i]]
    orphans = con.execute("""
        SELECT w.season, count(DISTINCT w.player_id) FROM player_week w
        LEFT JOIN player_season s ON s.player_id = w.player_id AND s.season = w.season
        WHERE s.player_id IS NULL GROUP BY w.season ORDER BY w.season""").fetchall()
    return out + [(season, "no_season_row", n) for season, n in orphans]


def _build_person(con, raw_dir):
    """Everyone nflverse knows, with the years that show whether 1999 on is a whole career."""
    con.execute(f"""
    CREATE TABLE person AS
    SELECT gsis_id AS player_id, display_name AS player_name, position,
        rookie_season::INTEGER AS rookie_season, last_season::INTEGER AS last_season,
        {franchise_sql('latest_team')} AS latest_team
    FROM read_parquet({_quote(raw_dir / 'players.parquet')}) WHERE gsis_id IS NOT NULL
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
        _build_pbp_weeks(con)
        _build_player_week(con, raw_dir)
        _build_player_week_rate(con)
        _build_connection(con)
        _build_player_season(con, raw_dir)
        con.execute(f"CREATE TABLE team_season AS {team_season_sql()}")
        con.execute(f"CREATE TABLE team_season_rank AS {team_rank_sql('SELECT * FROM team_season')}")
        _build_person(con, raw_dir)
        _build_meta(con, raw_dir)
        tables = ("player_season", "player_week", "player_week_rate", "connection", "team_week", "team_season",
                  "team_season_rank", "game", "person")
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
        counts["week_sum_mismatches"] = len(reconcile(con))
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
        print(f"{table}: {rows:,}")


if __name__ == "__main__":
    main()
