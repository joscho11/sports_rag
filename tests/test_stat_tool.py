import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.stats import build, tool

SCRATCH = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "cowork_OS" / "sports_rag"

PLAY = {"season_type": "REG", "play_type": "x", "pass_attempt": 0, "rush_attempt": 0, "sack": 0,
        "two_point_attempt": 0, "complete_pass": 0, "pass": 0, "rush": 0, "epa": 0.0, "success": 0,
        "passing_yards": None, "rushing_yards": None, "lateral_rushing_yards": None, "yards_gained": 0,
        "yards_after_catch": None, "receiver_player_id": None, "lateral_receiver_player_id": None,
        "lateral_receiving_yards": None, "qb_spike": 0, "qb_kneel": 0, "yardline_100": None, "first_down_rush": 0,
        "third_down_converted": 0, "third_down_failed": 0, "interception": 0, "fumble_lost": 0,
        "fumbled_1_team": None, "cpoe": None, "touchdown": 0, "td_team": None, "rusher_player_id": None,
        "passer_player_id": None, "play_id": None, "qb_dropback": 0, "qb_scramble": 0, "passer_id": None,
        "qb_epa": None, "receiving_yards": None, "pass_touchdown": 0, "td_player_id": None, "lateral_reception": 0,
        "lateral_rusher_player_id": None}
SCHEDULE = {"div_game": 0, "location": "Home", "weekday": "Sunday", "gametime": "13:00", "stadium": "Test Field"}
_PLAY_IDS = iter(range(1, 10**6))


def _play(game, posteam, defteam, **values):
    season, week = int(game[:4]), int(game[5:7])
    return {**PLAY, "game_id": game, "season": season, "week": week, "posteam": posteam,
            "defteam": defteam, "play_id": next(_PLAY_IDS), **values}


def _completion(game, off, deff, yards, yac, receiver, epa):
    return _play(game, off, deff, pass_attempt=1, complete_pass=1, passing_yards=yards, yards_after_catch=yac,
                 receiver_player_id=receiver, epa=epa, success=int(epa > 0), **{"pass": 1})


def _run(game, off, deff, yards, epa):
    return _play(game, off, deff, rush_attempt=1, rushing_yards=yards, rush=1, epa=epa, success=int(epa > 0))


def _game(game_id, week, away, home, away_score, home_score, **details):
    return {"game_id": game_id, "season": int(game_id[:4]), "week": week, "game_type": "REG",
            "gameday": "2000-01-01", "home_team": home, "away_team": away,
            "home_score": home_score, "away_score": away_score, **SCHEDULE, **details}


def _person(pid, name, position, rookie, last, team, pfr_id=None):
    return {"pfr_id": pfr_id, "gsis_id": pid, "display_name": name, "position": position, "rookie_season": rookie,
            "last_season": last, "latest_team": team}


def _player(pid, name, position, season, team, **stats):
    group = {"LB": "LB"}.get(position, position)
    row = {c: 0 for c in build.PLAYER_COLUMNS}
    row.update({c: 0 for c in (*build.EXTRA_COLUMNS, "rushing_first_downs", "rushing_10", "rushing_20",
                               "target_share", "fumble_recovery_tds")})
    row.update(player_id=pid, player_display_name=name, position=position, position_group=group,
               season=season, recent_team=team, receiving_yards_after_catch=0, passing_epa=None,
               rushing_epa=None, receiving_epa=None)
    row.update(stats)
    return row


def _week_rows(season_rows, extra=()):
    """One week 1 row per season row, unless extra gives that player's own weekly rows."""
    own = {(r["player_id"], r["season"]) for r in extra}
    weekly = [{**r, "week": 1, "season_type": "REG", "team": r["recent_team"]}
              for r in season_rows if r["player_id"] not in (None, "0") and (r["player_id"], r["season"]) not in own]
    return weekly + [{**r, "season_type": "REG"} for r in extra]


def _plays_2023():
    """Week 1: LV score a touchdown on a red zone drive, then throw an interception in the red zone.
    Week 2: LV run once and LAC throw an interception and take a sack."""
    one, two = "2023_01_LAC_LV", "2023_02_LV_LAC"
    lv = dict(posteam="LV", defteam="LAC", play_type="pass")

    def throw(game, off, deff, receiver, **values):
        return _play(game, off, deff, pass_attempt=1, receiver_player_id=receiver, passer_player_id="qb23",
                     play_type="pass", **{"pass": 1}, **values)

    return [
        _play(one, "LAC", "LV", play_type="kickoff"),
        throw(one, "LV", "LAC", "wr23", complete_pass=1, passing_yards=15, yards_after_catch=5, yardline_100=60,
              epa=0.5, success=1, cpoe=10.0, down=3, third_down_converted=1),
        _play(one, "LV", "LAC", rush_attempt=1, rush=1, play_type="run", rusher_player_id="rb23",
              rushing_yards=12, yardline_100=18, epa=0.6, success=1, first_down_rush=1),
        throw(one, "LV", "LAC", "wr23", yardline_100=10, epa=-0.5, cpoe=-20.0, third_down_failed=1),
        _play(one, "LV", "LAC", rush_attempt=1, rush=1, play_type="run", rusher_player_id="rb23",
              rushing_yards=5, yardline_100=5, epa=0.9, success=1, touchdown=1, td_team="LV"),
        _play(one, "LV", "LAC", play_type="extra_point"),
        _play(one, "LV", "LAC", play_type="kickoff"),
        _play(one, "LAC", "LV", rush_attempt=1, rush=1, play_type="run", rushing_yards=3, yardline_100=40,
              epa=-0.2, fumble_lost=1, fumbled_1_team="LAC"),
        throw(one, "LV", "LAC", "wr23", yardline_100=15, epa=-3.0, interception=1),
        _play(one, "LV", "LAC", sack=1, yards_gained=-7, yardline_100=30, epa=-1.0, play_type="pass",
              **{"pass": 1}),
        _play(one, "LAC", "LV", sack=1, yards_gained=-6, play_type="pass", epa=-0.7, **{"pass": 1}),
        _play(two, "LV", "LAC", rush_attempt=1, rush=1, play_type="run", rushing_yards=3, yardline_100=50,
              epa=0.1, success=1),
        _play(two, "LAC", "LV", pass_attempt=1, interception=1, play_type="pass", epa=-2.0, **{"pass": 1}),
        _play(two, "LAC", "LV", sack=1, yards_gained=-4, play_type="pass", epa=-0.5, **{"pass": 1}),
    ]


def _season_2023():
    wr, qb, rb = dict(team="LV"), "qb23", "rb23"
    seasons = [
        _player(qb, "Ned Newstat", "QB", 2023, "LV", games=2, completions=21, attempts=33, passing_yards=265,
                passing_tds=2, passing_interceptions=1, sacks_suffered=3, passing_air_yards=330),
        _player(rb, "Rex Runstat", "RB", 2023, "LV", games=2, carries=12, rushing_yards=57, rushing_tds=1,
                rushing_first_downs=1, rushing_10=1, rushing_20=0, receptions=2, targets=3, receiving_yards=20,
                receiving_tds=0, special_teams_tds=1),
        _player("wr23", "Wes Recstat", "WR", 2023, "LV", games=2, receptions=5, targets=9, receiving_yards=75,
                receiving_air_yards=112),
        _player("te23", "Tim Tightstat", "TE", 2023, "LV", games=2, receptions=3, targets=8, receiving_yards=30,
                receiving_air_yards=40),
        _player("early", "Early Wr", "WR", 2005, "LV", games=16, receptions=20, targets=40, receiving_yards=250,
                receiving_air_yards=300),
    ]

    def week(row, number, **stats):
        return {**row, "week": number, "team": "LV", **stats}

    weekly = [
        week(seasons[0], 1, games=1, completions=1, attempts=3, passing_yards=15, passing_tds=0,
             passing_interceptions=1, sacks_suffered=1, passing_air_yards=30),
        week(seasons[0], 2, games=1, completions=20, attempts=30, passing_yards=250, passing_tds=2,
             passing_interceptions=0, sacks_suffered=2, passing_air_yards=300),
        week(seasons[1], 1, games=1, carries=2, rushing_yards=17, rushing_tds=1, receptions=0, targets=0,
             receiving_yards=0, special_teams_tds=0),
        week(seasons[1], 2, games=1, carries=10, rushing_yards=40, rushing_tds=0, receptions=2, targets=3,
             receiving_yards=20, special_teams_tds=1),
        week(seasons[2], 1, games=1, receptions=1, targets=3, receiving_yards=15, receiving_air_yards=42),
        week(seasons[2], 2, games=1, receptions=4, targets=6, receiving_yards=60, receiving_air_yards=70),
        week(seasons[3], 1, games=1, receptions=1, targets=2, receiving_yards=10, receiving_air_yards=10),
        week(seasons[3], 2, games=1, receptions=2, targets=6, receiving_yards=20, receiving_air_yards=30),
    ]
    return seasons, weekly


def _write_raw(raw):
    (raw / "pbp").mkdir(parents=True)
    pd.DataFrame([
        _game("2016_01_SD_OAK", 1, "SD", "OAK", 14, 17),
        _game("2024_01_LAC_LV", 1, "LAC", "LV", 10, 20),
        _game("2024_02_LV_LA", 2, "LV", "LA", 24, 30),
        _game("2026_01_LA_LV", 1, "LA", "LV", 3, 7),
        _game("2026_02_LV_LA", 2, "LV", "LA", None, None),
        _game("2023_01_LAC_LV", 1, "LAC", "LV", 10, 20),
        _game("2023_02_LV_LAC", 2, "LV", "LAC", 14, 3),
    ]).to_parquet(raw / "schedules.parquet")
    one, two, now = "2024_01_LAC_LV", "2024_02_LV_LA", "2026_01_LA_LV"
    pd.DataFrame([
        _completion(one, "LV", "LAC", 10, 4, "wr", 0.5),
        _play(one, "LV", "LAC", pass_attempt=1, qb_spike=1, epa=-0.1),
        _play(one, "LV", "LAC", pass_attempt=1, sack=1, yards_gained=-7, epa=-1.0, **{"pass": 1}),
        _play(one, "LV", "LAC", rush_attempt=1, qb_kneel=1, rushing_yards=-1, epa=-0.2),
        _run(one, "LV", "LAC", 5, 0.2),
        _play(one, "LV", "LAC", pass_attempt=1, two_point_attempt=1, complete_pass=1, epa=0.3, success=1,
              receiver_player_id="wr", yards_after_catch=9, **{"pass": 1}),
        _completion(one, "LAC", "LV", 20, 6, "other", 1.0),
        _run(one, "LAC", "LV", 2, -0.5),
        _completion(two, "LV", "LA", 30, 11, "wr", 2.0),
        _completion(two, "LA", "LV", 8, 1, "other", -0.4),
    ]).to_parquet(raw / "pbp" / "pbp_2024.parquet")
    pd.DataFrame(_plays_2023()).to_parquet(raw / "pbp" / "pbp_2023.parquet")
    pd.DataFrame([
        _completion(now, "LV", "LA", 12, 5, "wr", 0.1),
        _completion(now, "LA", "LV", 6, 2, "other", 0.2),
    ]).to_parquet(raw / "pbp" / "pbp_2026.parquet")
    players = [
        _player("qb", "Al Passer", "QB", 2024, "LV", games=17, attempts=300, passing_yards=2500, passing_epa=30.0),
        _player("qb", "Al Passer", "QB", 2025, "LV", games=16, attempts=400, passing_yards=3000, passing_epa=20.0),
        _player("qb2", "Bo Thrower", "QB", 2024, "LAC", games=17, attempts=500, passing_yards=4000,
                passing_epa=100.0, sacks_suffered=20),
        _player("qb3", "Cy Backup", "QB", 2024, "LA", games=2, attempts=20, passing_yards=200, passing_epa=8.0),
        _player("rb", "Rae Runner", "RB", 2024, "LV", games=17, carries=150, rushing_yards=750, rushing_epa=5.0),
        _player("rb", "Rae Runner", "RB", 2025, "LV", games=10, carries=50, rushing_yards=150),
        _player("wr", "Will Catch", "WR", 2024, "LV", games=17, receptions=2, targets=60, receiving_yards=40),
        _player("wr", "Will Catch", "WR", 2025, "LV", games=12, receptions=80, targets=120, receiving_yards=1000),
        _player("wr", "Will Catch", "WR", 2026, "LV", games=1, receptions=1, targets=2, receiving_yards=12),
        _player("same1", "Sam Same", "WR", 2024, "LV", receptions=50, targets=70, receiving_yards=600),
        _player("same2", "Sam Same", "LB", 2024, "LAC", def_sacks=3.0),
        _player("dup1", "Jo Dup", "QB", 2024, "LV", attempts=5, passing_yards=40),
        _player("dup2", "Jo Dup", "QB", 2024, "LAC", attempts=6, passing_yards=50),
        _player("old", "Old Timer", "RB", 1999, "STL", carries=10, rushing_yards=30),
        _player("old", "Old Timer", "RB", 2000, "STL", carries=10, rushing_yards=40),
        _player("fast", "Hi Perfg", "QB", 2024, "LV", games=6, attempts=250, passing_yards=1800),
        _player(None, None, None, 2024, "LV"),
        _player("0", "Zero Row", "QB", 2024, "LV"),
    ]
    seasons_2023, weekly_2023 = _season_2023()
    players += seasons_2023
    pd.DataFrame(players).to_parquet(raw / "player_stats_reg.parquet")
    pd.DataFrame(_week_rows(players, weekly_2023)).to_parquet(raw / "player_stats_week.parquet")
    pd.DataFrame([_person("rb", "Rae Runner", "RB", 2024, 2025, "LV", "RunnRa00")]).to_parquet(raw / "players.parquet")
    pd.DataFrame([
        {"season": 2024, "pfr_id": "RunnRa00", "tm": "2TM", "yac": 300.0},
        {"season": 2024, "pfr_id": "RunnRa00", "tm": "LVR", "yac": 100.0},
        {"season": 2024, "pfr_id": "RunnRa00", "tm": "NYG", "yac": 200.0},
        {"season": 2025, "pfr_id": "RunnRa00", "tm": "LVR", "yac": 60.0},
    ]).to_parquet(raw / "pfr_rushing_season.parquet")
    meta = {"schedules": {"pulled_at": "2026-12-18T00:00:00+00:00"}, "through_week": 14}
    (raw / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _resolver(name, context, season):
    if name == "Smith":
        raise tool.AmbiguousName(name)
    return {"Big Al": ["qb"], "Either": ["qb", "qb2"]}.get(name, [])


@pytest.fixture(scope="module")
def paths():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=SCRATCH))
    _write_raw(root / "raw")
    build.build(root / "raw", root / "nfl.duckdb")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def store(paths):
    opened = tool.open_store(paths / "nfl.duckdb", resolver=_resolver)
    yield opened
    opened.close()


def ask(store, name, context="", **args):
    return store.execute(name, args, context=context)


def values(result):
    assert result["error"] is None, result
    return [row["value"] for row in result["rows"]]


def test_missing_database(tmp_path):
    with pytest.raises(tool.StatsUnavailable):
        tool.open_store(tmp_path / "none.duckdb")


def test_build_counting_choices(store):
    def of(stat, team="LV", week=1):
        return values(ask(store, "team_season", team=team, season=2024, stat=stat, through_week=week))[0]

    assert of("pass attempts") == 2  # completion and spike; no sack, no two-point try
    assert of("rush attempts") == 2  # run and kneel
    assert of("gross passing yards") == 10
    assert of("passing yards") == 3
    assert of("rushing yards") == 4
    assert of("epa per play") == pytest.approx((0.5 - 1.0 + 0.2) / 3)  # no two-point try
    assert of("success rate") == pytest.approx(2 / 3)


def test_build_player_rows(store):
    assert ask(store, "player_season", player="Zero Row", season=2024, stat="attempts")["error"] == "not_found"
    yac = ask(store, "player_season", player="Will Catch", season=2024, stat="YAC")
    assert values(yac) == [15]  # the two-point catch does not count
    contact = ask(store, "player_season", player="Rae Runner", season=2024, stat="yards after contact")
    assert values(contact) == [300]
    assert contact["rows"][0]["measure"] == "source_specific"
    assert contact["rows"][0]["column"] is None


def test_player_season(store):
    assert values(ask(store, "player_season", player="Al Passer", season=[2024, 2025],
                      stat="passing yards")) == [2500, 3000]
    assert values(ask(store, "player_season", player="Rae Runner", season=2024, stat="yards per carry")) == [5.0]
    assert values(ask(store, "player_season", player="Big Al", season=2024, stat="pass yds")) == [2500]
    row = ask(store, "player_season", player="Al Passer", season=2024, stat="passing_yards")["rows"][0]
    assert (row["column"], row["measure"], row["entity_id"]) == ("passing_yards", "box_score", "qb")


def test_player_career(store):
    assert values(ask(store, "player_career", player="Al Passer", stat="passing yards")) == [5500]
    assert values(ask(store, "player_career", player="Will Catch", stat="yards per reception")) == [
        pytest.approx(1052 / 83)]
    assert ask(store, "player_career", player="Old Timer", stat="rushing yards")["error"] == "out_of_coverage"


def test_player_rank(store):
    row = ask(store, "player_rank", player="Al Passer", season=2024, stat="yards per attempt")["rows"][0]
    assert (row["value"], row["rank"], row["n_ranked"]) == (pytest.approx(2500 / 300), 1, 3)
    row = ask(store, "player_rank", player="Al Passer", season=2024, stat="yards per attempt",
              min_attempts=10)["rows"][0]
    assert (row["rank"], row["n_ranked"]) == (2, 4)
    backup = ask(store, "player_rank", player="Cy Backup", season=2024, stat="passing yards")["rows"][0]
    assert backup["rank"] is None and "does not qualify" in backup["qualifier"]


def test_team_season_and_rank(store):
    assert values(ask(store, "team_season", team="Raiders", season=2024, stat="ppg")) == [22.0]
    assert values(ask(store, "team_season", team="LV", season=2024, stat="pass attempts")) == [3]
    row = ask(store, "team_rank", team="Las Vegas", season=2024, stat="points per game")["rows"][0]
    assert (row["value"], row["rank"], row["n_ranked"]) == (22.0, 2, 3)
    row = ask(store, "team_rank", team="Rams", season=2024, stat="points allowed", through_week=2)["rows"][0]
    assert (row["value"], row["rank"]) == (24, 2)
    assert ask(store, "team_season", team="Raiders", season=2014, stat="ppg")["error"] == "out_of_coverage"
    # ties share the best rank
    row = ask(store, "team_rank", team="Chargers", season=2024, stat="games", through_week=2)["rows"][0]
    assert row["rank"] == 2


def test_game(store):
    result = ask(store, "game", team="Raiders", season=2024, week=1)
    assert values(result) == [20, 10]
    assert [r["column"] for r in result["rows"]] == ["home_score", "away_score"]
    assert result["rows"][0]["game_id"] == "2024_01_LAC_LV"
    assert values(ask(store, "game", team="OAK", season=2016, week=1)) == [17, 14]
    assert ask(store, "game", team="Raiders", season=2026, week=2)["error"] == "not_found"


def test_leaders(store):
    result = ask(store, "leaders", season=2024, stat="passing yards", n=2)
    assert [(r["entity"], r["value"]) for r in result["rows"]] == [("Bo Thrower", 4000), ("Al Passer", 2500)]
    assert values(ask(store, "leaders", season=2024, stat="yards per attempt", n=1)) == [pytest.approx(2500 / 300)]
    assert ask(store, "leaders", season=2024, stat="ppg", n=1)["rows"][0]["entity_id"] == "LA"


def test_names(store):
    assert ask(store, "player_season", player="Jo Dup", season=2024, stat="passing yards")["error"] \
        == "ambiguous_name"
    assert values(ask(store, "player_season", "the Chargers quarterback", player="Jo Dup", season=2024,
                      stat="passing yards")) == [50]
    assert values(ask(store, "player_season", player="Sam Same", season=2024, stat="receiving yards")) == [600]
    for name in ("Smith", "Either"):
        assert ask(store, "player_season", player=name, season=2024, stat="games")["error"] == "ambiguous_name"
    assert ask(store, "player_season", player="Nobody", season=2024, stat="games")["error"] == "not_found"


def test_stat_words(store):
    def error(player, stat, context=""):
        return ask(store, "player_season", context, player=player, season=2024, stat=stat)["error"]

    assert error("Al Passer", "yards") == "unknown_stat"
    assert error("Al Passer", "yards per route run") == "unknown_stat"
    assert error("Rae Runner", "YAC") == "unknown_stat"
    taken = ask(store, "player_season", player="Bo Thrower", season=2024, stat="sacks")
    assert values(taken) == [20] and taken["rows"][0]["stat"] == "sacks_suffered"
    assert values(ask(store, "player_season", "yards after contact", player="Rae Runner", season=2024,
                      stat="YAC")) == [300]
    assert ask(store, "team_season", team="LV", season=2024, stat="time of possession")["error"] == "unknown_stat"


@pytest.mark.parametrize("name,season,code", [
    ("Oakland Raiders", 2019, "LV"), ("OAK", 2016, "LV"), ("Las Vegas", 2020, "LV"), ("the Raiders", 2024, "LV"),
    ("San Diego", 2016, "LAC"), ("SD", 2012, "LAC"), ("Los Angeles Chargers", 2017, "LAC"),
    ("St. Louis Rams", 2015, "LA"), ("STL", 2003, "LA"), ("LAR", 2022, "LA"), ("Los Angeles", 2016, "LA"),
    ("Washington Football Team", 2021, "WAS"), ("Redskins", 2012, "WAS"),
])
def test_team_aliases(name, season, code):
    assert tool.resolve_team(name, season) == code


@pytest.mark.parametrize("name,season,error", [
    ("New York", 2024, "ambiguous_name"), ("Los Angeles", 2024, "ambiguous_name"),
    ("Oakland", 2021, "not_found"), ("Las Vegas", 2018, "not_found"), ("Redskins", 2024, "not_found"),
])
def test_team_refusals(store, name, season, error):
    assert ask(store, "team_season", team=name, season=season, stat="ppg")["error"] == error


@pytest.mark.parametrize("name,args", [
    ("nope", {}), ("game", {"team": "LV", "season": 2024}), ("leaders", {"season": 2024, "stat": "ppg", "n": 0}),
    ("player_season", {"player": "Al Passer", "season": [2021, 2022, 2023, 2024], "stat": "games"}),
    ("team_season", {"team": "LV", "season": 2024, "stat": "ppg", "extra": 1}),
])
def test_bad_requests(store, name, args):
    assert store.execute(name, args)["error"] == "bad_request"


def test_render_row(store):
    row = ask(store, "team_season", team="Raiders", season=2026, stat="ppg")["rows"][0]
    line = tool.render_row(row)
    assert line == tool.render_row(row)
    assert "through week 14" in line and "in progress" in line
    assert "nflverse schedules" in line and "2026-12-18" in line
    game = ask(store, "game", team="Raiders", season=2026, week=1)["rows"][0]
    assert "in progress through week 14" in tool.render_row(game)


@pytest.mark.skipif(not build.DB_PATH.is_file(), reason="stats database not built")
def test_real_database():
    store = tool.open_store(resolver=lambda *a: [])
    assert values(ask(store, "player_season", player="Derrick Henry", season=2020,
                      stat="yards after contact")) == [1073]
    assert values(ask(store, "player_season", player="Justin Jefferson", season=2024,
                      stat="receiving yards")) == [1533]
    assert values(ask(store, "team_season", team="Cowboys", season=2023, stat="points scored")) == [509]
    store.close()


def test_caught_passes_mean_receiving(store):
    args = {"player": "Will Catch", "season": 2025, "stat": "passes"}
    row = store.execute("player_season", args, "Will Catch caught 80 passes in 2025.")["rows"][0]
    assert (row["column"], row["value"]) == ("receptions", 80)
    args["stat"] = "touchdown passes"
    out = store.execute("player_season", args, "Will Catch caught 3 touchdown passes in 2025.")
    assert [r["column"] for r in out["rows"]] in ([], ["receiving_tds"])
    assert out["error"] != "unknown_stat"


def test_team_claim_wording(store):
    def stat(words, context):
        args = {"team": "Raiders", "season": 2024, "stat": words}
        return store.execute("team_season", args, context)["rows"][0]["stat"]

    assert stat("passes", "The Raiders threw 510 passes in 2024.") == "pass_attempts"
    assert stat("points per game", "The Raiders allowed 12.8 points per game.") == "points_allowed_per_game"
    assert stat("points per game", "The Raiders averaged 30.5 points per game.") == "points_per_game"
    assert stat("points", "The Raiders gave up 301 points.") == "points_against"


def season_value(store, player, stat, season=2023, context="", **window):
    return values(ask(store, "player_season", context, player=player, season=season, stat=stat, **window))[0]


def test_passing_stats(store):
    rating = (((21 / 33 - 0.3) * 5) + ((265 / 33 - 3) * 0.25) + (2 / 33 * 20) + (2.375 - 1 / 33 * 25)) / 6 * 100
    assert season_value(store, "Ned Newstat", "passer rating") == pytest.approx(rating)
    assert season_value(store, "Ned Newstat", "completion percentage") == pytest.approx(100 * 21 / 33)
    assert season_value(store, "Ned Newstat", "ypa") == pytest.approx(265 / 33)
    assert season_value(store, "Ned Newstat", "sack rate") == pytest.approx(100 * 3 / 36)
    assert season_value(store, "Ned Newstat", "air yards per attempt") == pytest.approx(330 / 33)
    # the mean over the two attempts that carry a cpoe; the attempt without one is not a zero
    assert season_value(store, "Ned Newstat", "cpoe") == pytest.approx(-5.0)


def test_passer_rating_clamps_each_component(store):
    # 1 for 1 with 2 touchdowns and no interception would pass 158.3 unless every part stops at 2.375
    best = build.passer_rating_sql("1", "1", "100", "1", "0")
    low = build.passer_rating_sql("0", "10", "0", "0", "5")
    import duckdb
    assert duckdb.connect().execute(f"SELECT {best}, {low}").fetchone() == (pytest.approx(158.3333333), 0.0)


def test_receiving_stats(store):
    assert season_value(store, "Wes Recstat", "target share") == pytest.approx(100 * 9 / 20)
    assert season_value(store, "Wes Recstat", "adot") == pytest.approx(112 / 9)
    assert season_value(store, "Wes Recstat", "catch rate") == pytest.approx(100 * 5 / 9)
    assert season_value(store, "Wes Recstat", "yards per target") == pytest.approx(75 / 9)
    assert season_value(store, "Wes Recstat", "red zone targets") == 2  # the incompletion and the interception
    assert season_value(store, "Wes Recstat", "receiving air yards") == 112


def test_rushing_and_scrimmage_stats(store):
    assert season_value(store, "Rex Runstat", "rushing first downs") == 1
    assert season_value(store, "Rex Runstat", "rushes of 10 or more yards") == 1
    assert season_value(store, "Rex Runstat", "red zone carries") == 2
    assert season_value(store, "Rex Runstat", "rushing success rate") == pytest.approx(100.0)
    assert season_value(store, "Rex Runstat", "scrimmage yards") == 77
    assert season_value(store, "Rex Runstat", "touches") == 14
    # rushing and receiving touchdowns plus the return touchdown; passing and fumble recovery touchdowns are not counted
    assert season_value(store, "Rex Runstat", "total touchdowns") == 2


def test_target_stats_are_unrecorded_for_2003_to_2008(store):
    for stat in ("catch rate", "yards per target", "target share", "adot", "receiving air yards"):
        result = ask(store, "player_season", player="Early Wr", season=2005, stat=stat)
        assert result["error"] == "out_of_coverage", stat
    assert ask(store, "player_season", player="Early Wr", season=2005, stat="receptions")["error"] is None
    for stat in ("red zone carries", "cpoe", "rushing success rate"):
        assert ask(store, "player_season", player="Old Timer", season=2000, stat=stat)["error"] \
            == "out_of_coverage", stat


def test_per_game_ids(store):
    assert values(ask(store, "player_season", player="Al Passer", season=2024, stat="passing yards per game")) \
        == [pytest.approx(2500 / 17)]
    assert season_value(store, "Rex Runstat", "touches per game") == 7
    assert season_value(store, "Rex Runstat", "scrimmage_yards_per_game") == 38.5
    row = ask(store, "player_season", player="Al Passer", season=2024, stat="passing_yards_per_game")["rows"][0]
    assert (row["stat"], row["column"], row["label"]) == ("passing_yards_per_game", None, "passing yards per game")
    career = ask(store, "player_career", player="Al Passer", stat="passing yards per game")
    assert values(career) == [pytest.approx(5500 / 33)]
    for name, season in (("LV", 2023), ("LV", 2024)):
        assert ask(store, "team_season", team=name, season=season, stat="rushing yards per game")["error"] is None
    assert values(ask(store, "team_season", team="LV", season=2024, stat="points scored per game")) == [22.0]


def test_per_game_rank_floors(store):
    row = ask(store, "player_rank", player="Al Passer", season=2024, stat="passing yards per game")["rows"][0]
    assert (row["rank"], row["n_ranked"]) == (2, 2)
    assert row["qualifier"] == "min 200 pass attempts, min 9 games"
    fast = ask(store, "player_rank", player="Hi Perfg", season=2024, stat="passing yards per game")["rows"][0]
    assert fast["rank"] is None and "does not qualify" in fast["qualifier"]
    # the total has no games floor, so the same player ranks third there
    total = ask(store, "player_rank", player="Hi Perfg", season=2024, stat="passing yards")["rows"][0]
    assert total["rank"] == 3
    leader = ask(store, "leaders", season=2024, stat="passing yards per game", n=1)["rows"][0]
    assert leader["entity"] == "Bo Thrower"
    games_only = ask(store, "player_rank", player="Rex Runstat", season=2023, stat="touches per game")["rows"][0]
    assert games_only["qualifier"] == "min 1 games" and games_only["rank"] == 1


def test_player_through_week_and_weeks(store):
    assert season_value(store, "Ned Newstat", "passing yards") == 265
    assert season_value(store, "Ned Newstat", "passing yards", through_week=1) == 15
    assert season_value(store, "Ned Newstat", "passing yards", weeks=[2, 2]) == 250
    assert season_value(store, "Ned Newstat", "passing yards", weeks=[1, 2]) == 265
    assert season_value(store, "Ned Newstat", "completion percentage", through_week=1) == pytest.approx(100 / 3)
    assert season_value(store, "Ned Newstat", "games", through_week=1) == 1
    assert season_value(store, "Wes Recstat", "target share", through_week=1) == pytest.approx(60.0)
    assert season_value(store, "Wes Recstat", "target share", weeks=[2, 2]) == pytest.approx(100 * 6 / 15)
    assert season_value(store, "Wes Recstat", "targets per game", through_week=1) == 3
    row = ask(store, "player_season", player="Ned Newstat", season=2023, stat="passing yards",
              weeks=[2, 2])["rows"][0]
    assert (row["through_week"], row["from_week"], row["column"]) == (2, 2, None)
    assert "weeks 2 through 2" in tool.render_row(row)
    assert ask(store, "player_season", player="Ned Newstat", season=2023, stat="passing yards",
               weeks=[3, 5])["error"] == "not_found"
    assert season_value(store, "Rex Runstat", "red zone carries", through_week=1) == 2
    assert season_value(store, "Rex Runstat", "rushing first downs", through_week=1) == 1
    assert season_value(store, "Rex Runstat", "rushes of 10 or more yards", through_week=1) == 1


@pytest.mark.parametrize("stat,args", [
    ("yards after contact", {"weeks": [1, 1]}),
    ("passing yards", {"through_week": 1, "weeks": [1, 2]}), ("passing yards", {"weeks": [3, 1]}),
    ("passing yards", {"weeks": [1]}), ("passing yards", {"through_week": 0})])
def test_player_window_refusals(store, stat, args):
    error = ask(store, "player_season", player="Ned Newstat", season=2023, stat=stat, **args)["error"]
    assert error in ("out_of_coverage", "bad_request")


def test_weekly_pbp_stats_start_in_2015(store):
    assert ask(store, "player_season", player="Old Timer", season=2000, stat="rushing first downs",
               through_week=1)["error"] == "out_of_coverage"
    assert ask(store, "player_season", player="Old Timer", season=2000, stat="rushing first downs")["error"] is None


def test_team_new_stats(store):
    def of(stat, team="LV", **window):
        return values(ask(store, "team_season", team=team, season=2023, stat=stat, **window))[0]

    # week 1 for LV: 12 + 5 rushing yards, 15 gross passing yards less a 7 yard sack, over 3 passes + 2 runs + 1 sack
    assert of("yards per play", through_week=1) == pytest.approx((17 + 15 - 7) / 6)
    assert of("plays", through_week=1) == 6 and of("plays per game") == 3.5
    assert of("third down rate", through_week=1) == 50.0
    assert of("red zone touchdown rate", through_week=1) == 50.0  # two red zone drives, one ends in a touchdown
    assert of("turnovers") == 1 and of("takeaways") == 2 and of("turnovers", "LAC") == 2
    assert of("sacks") == 2 and of("sacks allowed") == 1 and of("sacks", "LAC") == 1
    assert of("turnovers per game") == 0.5


def test_team_rank_directions(store):
    def rank(stat, team):
        row = ask(store, "team_rank", team=team, season=2023, stat=stat)["rows"][0]
        return row["rank"], row["qualifier"]

    assert rank("turnovers", "LV") == (1, "all teams, lowest first")
    assert rank("turnovers", "LAC")[0] == 2
    assert rank("takeaways", "LV") == (1, "all teams, highest first")
    assert rank("sacks allowed", "LV")[0] == 1 and rank("sacks allowed", "LAC")[0] == 2
    assert rank("sacks", "LV")[0] == 1 and rank("sacks per game", "LV")[0] == 1
    assert rank("turnovers per game", "LV")[0] == 1
    assert ask(store, "team_rank", team="LV", season=2023, stat="turnovers", through_week=1)["rows"][0]["rank"] == 1


def test_team_stat_wording(store):
    def stat(words, context):
        args = {"team": "LV", "season": 2023, "stat": words}
        return store.execute("team_season", args, context)["rows"][0]["stat"]

    assert stat("sacks", "The Raiders allowed 25 sacks in 2023.") == "sacks_allowed"
    assert stat("sacks", "The Raiders recorded 40 sacks in 2023.") == "sacks"
    assert stat("turnovers", "The Raiders forced 30 turnovers in 2023.") == "takeaways"
    assert stat("sacks per game", "The Raiders gave up 2.5 sacks per game.") == "sacks_allowed_per_game"


def test_sack_leaders_mean_players_unless_the_claim_is_about_teams(store):
    assert ask(store, "leaders", season=2024, stat="sacks", n=1)["rows"][0]["stat"] == "def_sacks"
    team = ask(store, "leaders", "The defense led the league in sacks.", season=2023, stat="sacks", n=1)
    assert team["rows"][0]["entity_id"] == "LV" and team["rows"][0]["stat"] == "sacks"


def test_week_sums_rebuild_the_season_table(store, paths):
    import duckdb
    con = duckdb.connect(str(paths / "nfl.duckdb"), read_only=True)
    found = [(season, column) for season, column, _ in build.reconcile(con) if season == 2023]
    con.close()
    assert found == []


def test_week_table_drops_the_weekly_epa_columns(paths):
    import duckdb
    con = duckdb.connect(str(paths / "nfl.duckdb"), read_only=True)
    names = {row[0] for row in con.execute("DESCRIBE player_week").fetchall()}
    con.close()
    assert not names & set(build.WEEKLY_EPA) and "rushing_first_downs" in names


def test_alias_merge_rules(tmp_path):
    hand = tmp_path / "hand.yaml"
    generated = tmp_path / "generated.yaml"
    hand.write_text("player:\n  carries: [rushes]\n  receptions: [catches]\nteam:\n  turnovers: [giveaways]\n",
                    encoding="utf-8")
    assert tool.load_aliases(hand, tmp_path / "missing.yaml")[1] == []
    generated.write_text("player:\n  carries: [rushes, totes]\n  receptions: [rushes]\n  touches: [catches]\n"
                         "team:\n  turnovers: [giveaways, miscues]\n", encoding="utf-8")
    merged, warnings = tool.load_aliases(hand, generated)
    assert merged["player"]["rushes"] == "carries" and merged["player"]["totes"] == "carries"
    assert merged["player"]["catches"] == "receptions" and merged["team"]["miscues"] == "turnovers"
    assert warnings == ["player: 'rushes' -> receptions skipped, already carries",
                        "player: 'catches' -> touches skipped, already receptions"]
    assert merged["player"]["rushes per game"] == "carries_per_game"
    clash = tmp_path / "clash.yaml"
    clash.write_text("player:\n  carries: [rushes]\n  receptions: [rushes]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tool.load_aliases(clash, tmp_path / "missing.yaml")


def test_shipped_aliases_merge_without_a_crash():
    merged, warnings = tool.load_aliases()
    assert merged["player"]["passer rating"] == "passer_rating" and merged["team"]["ypp"] == "yards_per_play"
    assert isinstance(warnings, list)
    assert merged["player"]["adot"] == "adot" and merged["player"]["cpoe"] == "cpoe"


@pytest.mark.parametrize("words, folded", [
    ("rushes of 20+ yards", "rushes of 20 plus yards"),
    ("Completion %", "completion pct"),
    ("completion percentage", "completion pct"),
    ("red-zone TD percent", "red zone td pct"),
])
def test_fold_keeps_plus_and_percent(words, folded):
    assert tool._fold(words) == folded


def _plays_2022():
    """Week 1 has one play of each kind the rate tables keep or drop. Week 2 has a catch with two laterals, of
    which pbp keeps only the first, and a direct snap scramble with no passer_id."""
    one, two = "2022_01_LAC_LV", "2022_02_LV_LAC"

    def dropback(game, epa, **values):
        row = {"pass_attempt": 1, "pass": 1, "qb_dropback": 1, "passer_player_id": "qb22", "passer_id": "qb22",
               "epa": epa, "qb_epa": epa, "success": int(epa > 0)} | values
        return _play(game, "LV", "LAC", **row)

    def carry(game, rusher, epa, yards, **values):
        row = {"rush_attempt": 1, "rush": 1, "rusher_player_id": rusher, "rushing_yards": yards, "epa": epa,
               "qb_epa": epa, "success": int(epa > 0)} | values
        return _play(game, "LV", "LAC", **row)

    scramble = {"rush": 0, "pass": 1, "qb_dropback": 1, "qb_scramble": 1}
    return [
        dropback(one, 1.5, qb_epa=1.2, complete_pass=1, passing_yards=30, receiver_player_id="wr22",
                 receiving_yards=20, lateral_reception=1, lateral_receiver_player_id="rb22",
                 lateral_receiving_yards=10, pass_touchdown=1, td_player_id="rb22"),
        dropback(one, -0.5, receiver_player_id="wr22"),
        dropback(one, -1.0, sack=1, yards_gained=-7),
        carry(one, "qb22", 0.4, 8, passer_id="qb22", **scramble),
        carry(one, "rb22", 0.3, 6),
        dropback(one, 1.0, complete_pass=1, receiver_player_id="wr22", receiving_yards=2, two_point_attempt=1),
        carry(one, "rb22", 1.0, 2, two_point_attempt=1),
        # real kneels and spikes carry no pass or rush flag; setting one shows the filter does not depend on that
        carry(one, "qb22", -0.4, -1, qb_kneel=1),
        dropback(one, -0.2, qb_spike=1),
        dropback(two, 0.8, complete_pass=1, passing_yards=23, receiver_player_id="wr22", receiving_yards=10,
                 lateral_reception=1, lateral_receiver_player_id="rb22", lateral_receiving_yards=5),
        carry(two, "rb22", -0.6, 3, **scramble),
    ]


def _players_2022():
    def rows(pid, position, season_stats, *weeks):
        season = _player(pid, pid.upper(), position, 2022, "LV", **season_stats)
        return season, [{**season, "season_type": "REG", "team": "LV", "week": n, **stats}
                        for n, stats in enumerate(weeks, start=1)]

    built = [
        rows("qb22", "QB", {}, {}, {}),
        # week 1 targets are wrong in the weekly file; the season row and pbp both say 2 + 1
        rows("wr22", "WR", {"targets": 3, "receptions": 2, "receiving_yards": 30},
             {"targets": 3, "receptions": 1, "receiving_yards": 20},
             {"targets": 1, "receptions": 1, "receiving_yards": 10}),
        rows("rb22", "RB", {"carries": 2, "rushing_yards": 9, "receiving_yards": 15},
             {"carries": 1, "rushing_yards": 4, "receiving_yards": 10},
             {"carries": 1, "rushing_yards": 3, "receiving_yards": 5}),
        # pbp has no target for this player, so it cannot arbitrate and the weekly value stays
        rows("te22", "TE", {"targets": 1, "receiving_yards": 8}, {"targets": 0, "receiving_yards": 0},
             {"targets": 2, "receiving_yards": 8}),
    ]
    return [season for season, _ in built], [week for _, weeks in built for week in weeks]


@pytest.fixture(scope="module")
def rate_path():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=SCRATCH))
    raw = root / "raw"
    _write_raw(raw)
    pd.DataFrame(_plays_2022()).to_parquet(raw / "pbp" / "pbp_2022.parquet")
    games = [_game("2022_01_LAC_LV", 1, "LAC", "LV", 10, 20), _game("2022_02_LV_LAC", 2, "LV", "LAC", 14, 3)]
    path = raw / "schedules.parquet"
    pd.concat([pd.read_parquet(path), pd.DataFrame(games)]).to_parquet(path)
    for name, rows in zip(("player_stats_reg", "player_stats_week"), _players_2022()):
        path = raw / f"{name}.parquet"
        pd.concat([pd.read_parquet(path), pd.DataFrame(rows)]).to_parquet(path)
    build.build(raw, root / "nfl.duckdb")
    yield root / "nfl.duckdb"
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def rate_db(rate_path):
    import duckdb

    con = duckdb.connect(str(rate_path), read_only=True)
    yield con
    con.close()


def test_player_week_rate(rate_db):
    def rate(player, week):
        row = rate_db.execute(f"SELECT {', '.join(build.RATE_COLUMNS)} FROM player_week_rate "
                              "WHERE player_id = ? AND season = 2022 AND week = ?", [player, week]).fetchone()
        return dict(zip(build.RATE_COLUMNS, row))

    qb = rate("qb22", 1)
    # completion, incompletion, sack and scramble; the two-point try and the spike are not dropbacks
    assert (qb["dropbacks"], qb["dropback_epa"]) == (4, pytest.approx(1.2 - 0.5 - 1.0 + 0.4))
    # the scramble is also a carry; the kneel is not
    assert (qb["carries"], qb["carry_epa"], qb["carry_successes"]) == (1, pytest.approx(0.4), 1)
    wr = rate("wr22", 1)
    assert (wr["targets"], wr["target_epa"], wr["target_successes"]) == (2, pytest.approx(1.0), 1)
    assert (wr["receptions"], wr["reception_epa"], wr["carries"]) == (1, pytest.approx(1.5), 0)
    rb = rate("rb22", 1)
    assert (rb["carries"], rb["carry_epa"], rb["targets"]) == (1, pytest.approx(0.3), 0)
    # a direct snap scramble without a passer_id is the rusher's dropback
    assert (rate("rb22", 2)["dropbacks"], rate("rb22", 2)["dropback_epa"]) == (1, pytest.approx(-0.6))


def test_connection(rate_db):
    rows = rate_db.execute("SELECT week, receiver_id, targets, receptions, receiving_yards, receiving_tds "
                           "FROM connection WHERE passer_id = 'qb22' AND season = 2022 AND team = 'LV' "
                           "ORDER BY week, receiver_id").fetchall()
    assert rows == [
        (1, "rb22", 0, 0, 10, 1),  # lateral yards and the touchdown, without a target
        (1, "wr22", 2, 1, 20, 0),  # the two-point catch and the spike are out
        (2, "rb22", 0, 0, 5, 0),
        (2, "te22", 0, 0, 8, 0),  # a second lateral that only the weekly file records
        (2, "wr22", 1, 1, 10, 0),
    ]


def test_team_rates_drop_two_point_tries_kneels_and_spikes(rate_db):
    for column, team in (("team", "LV"), ("opponent", "LAC")):
        plays, epa, successes = rate_db.execute(
            f"SELECT plays, epa, successes FROM team_week WHERE {column} = ? AND season = 2022 AND week = 1",
            [team]).fetchone()
        assert (plays, epa, successes) == (5, pytest.approx(1.5 - 0.5 - 1.0 + 0.4 + 0.3), 3)


def test_weekly_file_rows_repaired_only_where_pbp_settles_them(rate_db):
    def of(player, column):
        return [r[0] for r in rate_db.execute(
            f"SELECT {column} FROM player_week WHERE player_id = ? AND season = 2022 ORDER BY week",
            [player]).fetchall()]

    assert of("wr22", "targets") == [2, 1]
    assert of("rb22", "rushing_yards") == [6, 3]
    assert of("te22", "targets") == [0, 2]


@pytest.fixture(scope="module")
def rate_store(rate_path):
    opened = tool.open_store(rate_path, resolver=lambda *a: [])
    yield opened
    opened.close()


def value_2022(store, player, stat, context="", **window):
    return season_value(store, player, stat, season=2022, context=context, **window)


@pytest.mark.parametrize("player,stat,wanted", [
    ("RB22", "EPA per carry", (0.3 - 0.6) / 2), ("RB22", "EPA per rush", (0.3 - 0.6) / 2),
    ("RB22", "rushing EPA", 0.3 - 0.6), ("RB22", "success rate per carry", 50.0),
    ("WR22", "EPA per target", (1.5 - 0.5 + 0.8) / 3), ("WR22", "EPA per reception", (1.5 + 0.8) / 2),
    ("WR22", "EPA per catch", (1.5 + 0.8) / 2), ("WR22", "receiving EPA", 1.5 - 0.5 + 0.8),
    ("WR22", "success rate per target", 100 * 2 / 3),
    ("QB22", "EPA per dropback", (1.2 - 0.5 - 1.0 + 0.4 + 0.8) / 5),
    ("QB22", "EPA per attempt", (1.2 - 0.5 - 1.0 + 0.4 + 0.8) / 5),
    ("QB22", "passing EPA", 1.2 - 0.5 - 1.0 + 0.4 + 0.8),
])
def test_rate_stats(rate_store, player, stat, wanted):
    row = ask(rate_store, "player_season", player=player, season=2022, stat=stat)["rows"][0]
    assert row["value"] == pytest.approx(wanted)
    assert (row["measure"], row["source"], row["column"]) == ("source_specific", build.PBP, None)


def test_rate_stats_over_windows_career_and_rank(rate_store):
    assert value_2022(rate_store, "RB22", "EPA per carry", through_week=1) == pytest.approx(0.3)
    assert value_2022(rate_store, "RB22", "EPA per carry", weeks=[2, 2]) == pytest.approx(-0.6)
    assert value_2022(rate_store, "WR22", "rushing yards", weeks=[1, 2]) == 0
    career = ask(rate_store, "player_career", player="WR22", stat="EPA per target")
    assert values(career) == [pytest.approx(0.6)]
    row = ask(rate_store, "player_rank", player="RB22", season=2022, stat="EPA per carry",
              min_attempts=0)["rows"][0]
    assert (row["rank"], row["n_ranked"]) == (2, 2)


@pytest.mark.parametrize("player,context,wanted", [
    ("RB22", "RB22 had a 50 percent success rate.", "rushing_success_rate"),
    ("WR22", "WR22 had a 50 percent success rate.", "receiving_success_rate"),
])
def test_bare_success_rate_follows_the_claim_then_the_position(rate_store, player, context, wanted):
    row = ask(rate_store, "player_season", context, player=player, season=2022, stat="success rate")["rows"][0]
    assert row["stat"] == wanted
    assert tool._success_side("His success rate as a receiver.", "RB") == "receiving"
    assert tool._success_side("His success rate.", "QB") is None


def test_rate_stats_start_in_2015(store):
    for stat in ("EPA per carry", "rushing EPA", "success rate per carry"):
        assert ask(store, "player_season", player="Old Timer", season=2000, stat=stat)["error"] == "out_of_coverage"


def stats_of(result):
    assert result["error"] is None, result
    return [(row["stat"], row["value"]) for row in result["rows"]]


def test_bare_touchdowns_are_not_defensive_ones(store):
    def of(player, context="", season=2023, stat="touchdowns"):
        return stats_of(ask(store, "player_season", context, player=player, season=season, stat=stat))

    assert of("Rex Runstat", "Rex Runstat scored 2 touchdowns.") == [("total_tds", 2)]
    assert of("Rex Runstat", "Rex Runstat scored 0 defensive touchdowns.") == [("defensive_tds", 0)]
    assert of("Ned Newstat", "Ned Newstat threw 2 touchdowns.") == [("passing_tds", 2)]
    assert of("Sam Same", "The Chargers linebacker scored a touchdown.", season=2024) == [
        ("total_tds", 0), ("defensive_tds", 0), ("combined_tds", 0)]
    assert of("Rex Runstat", "", stat="TDs per game") == [("total_tds_per_game", 1.0)]
    career = ask(store, "player_career", player="Will Catch", stat="touchdowns")
    assert [r["stat"] for r in career["rows"]] == ["total_tds"]


def test_player_game_by_week(rate_store):
    result = ask(rate_store, "player_game", player="RB22", season=2022, week=1, stat="rushing yards")
    assert stats_of(result) == [("rushing_yards", 6), ("carries", 1), ("rushing_tds", 0), ("receptions", 0),
                                ("receiving_yards", 10)]
    row = result["rows"][0]
    assert (row["week"], row["opponent"], row["column"], row["game_id"]) == (1, "LAC", "rushing_yards",
                                                                             "2022_01_LAC_LV")
    assert "2022 week 1 against the Los Angeles Chargers" in tool.render_row(row)
    epa = ask(rate_store, "player_game", player="RB22", season=2022, week=2, stat="EPA per carry")
    assert epa["rows"][0]["value"] == pytest.approx(-0.6)
    line = ask(rate_store, "player_game", player="WR22", season=2022, week=1)
    assert [r["stat"] for r in line["rows"]] == ["receptions", "targets", "receiving_yards", "receiving_tds"]


def test_player_game_sums_the_meetings_with_an_opponent(rate_store):
    result = ask(rate_store, "player_game", player="WR22", season=2022, opponent="Chargers",
                 stat="receiving yards")
    assert [(r["week"], r["meetings"], r["value"]) for r in result["rows"]] == [
        (None, 2, 30), (1, 1, 20), (2, 1, 10)]
    assert "2 games against the Los Angeles Chargers" in tool.render_row(result["rows"][0])


@pytest.mark.parametrize("args,error", [
    ({}, "bad_request"), ({"week": 9}, "not_found"), ({"opponent": "Rams"}, "not_found"),
    ({"week": 1, "stat": "yards after contact"}, "out_of_coverage"),
])
def test_player_game_refusals(rate_store, args, error):
    assert ask(rate_store, "player_game", player="WR22", season=2022, **args)["error"] == error


def test_connection_lookup(rate_store):
    def of(**args):
        return ask(rate_store, "connection", passer="QB22", receiver="WR22", **args)

    result = of(season=2022)
    assert stats_of(result) == [("targets", 3), ("receptions", 2), ("receiving_yards", 30), ("receiving_tds", 0)]
    assert result["rows"][0]["label"] == "targets from QB22"
    assert values(of(season=2022, through_week=1)) == [2, 1, 20, 0]
    both = of(season=[2021, 2022])["rows"][0]
    assert (both["season"], both["seasons"], both["value"]) == (None, [2021, 2022], 3)
    assert "2021 and 2022 regular seasons combined" in tool.render_row(both)
    assert values(of())[0] == 3
    assert of(season=2014)["error"] == "out_of_coverage"
    assert of(season=[2021, 2022], through_week=1)["error"] == "bad_request"
    assert ask(rate_store, "connection", passer="WR22", receiver="QB22", season=2022)["error"] == "not_found"


def test_team_record(store):
    def of(team="LV", season=2024, **args):
        return values(ask(store, "team_record", team=team, season=season, **args))

    assert of() == [1, 1, 0] and of(through_week=1) == [1, 0, 0]
    assert of("Raiders", 2016) == [1, 0, 0]  # played as Oakland
    row = ask(store, "team_record", team="LV", season=2026)["rows"][0]
    assert "record 1-0-0" in tool.render_row(row) and "in progress" in tool.render_row(row)
    assert ask(store, "team_record", team="LV", season=2019)["error"] == "not_found"
    by_words = ask(store, "team_season", team="LV", season=2024, stat="wins")
    assert stats_of(by_words) == [("wins", 1), ("losses", 1), ("ties", 0)]


@pytest.mark.parametrize("words,context,wanted", [
    ("EPA per play", "The Raiders allowed 0.1 EPA per play.", "def_epa_per_play"),
    ("EPA per play", "The Raiders defense posted 0.1 EPA per play.", "def_epa_per_play"),
    ("EPA per play", "The Raiders offense posted 0.1 EPA per play.", "off_epa_per_play"),
    ("EPA per play", "The Raiders posted 0.1 EPA per play against a great defense.", "off_epa_per_play"),
    ("success rate", "Teams had a success rate against the Raiders defense.", "def_success_rate"),
    ("defensive EPA per play", "The Raiders ranked first.", "def_epa_per_play"),
    ("EPA allowed per play", "The Raiders ranked first.", "def_epa_per_play"),
    ("success rate", "The Raiders gave up a 40 percent success rate.", "def_success_rate"),
])
def test_defensive_rate_wording(store, words, context, wanted):
    row = ask(store, "team_season", context, team="LV", season=2023, stat=words)["rows"][0]
    assert row["stat"] == wanted


@pytest.mark.parametrize("words", ["target share", "share of targets", "share of the team targets",
                                   "percentage of team targets", "share of his team's targets"])
def test_target_share_phrasings(store, words):
    assert season_value(store, "Wes Recstat", words) == pytest.approx(45.0)


@pytest.mark.parametrize("words,stat", [
    ("EPA/carry", "epa_per_carry"), ("EPA per rushing attempt", "epa_per_carry"),
    ("EPA/target", "epa_per_target"), ("EPA a catch", "epa_per_reception"),
    ("EPA/dropback", "epa_per_dropback"), ("EPA per drop-back", "epa_per_dropback"),
    ("success rate on targets", "receiving_success_rate"), ("TDs", "total_tds"),
    ("touchdowns a game", "total_tds_per_game"), ("defensive touchdowns", "defensive_tds"),
])
def test_shipped_stat_phrasings(words, stat):
    assert tool.load_aliases()[0]["player"][tool._fold(words)] == stat


@pytest.mark.parametrize("player,context,wanted", [
    ("Rex Runstat", "Rex Runstat scored 1 rushing touchdown.", "rushing_tds"),
    ("Wes Recstat", "Wes Recstat caught 0 touchdown passes.", "receiving_tds"),
    ("Ned Newstat", "Ned Newstat had 2 touchdown passes.", "passing_tds"),
    ("Rex Runstat", "Rex Runstat scored 2 touchdowns, 1 of them a rushing touchdown.", "total_tds"),
])
def test_a_qualified_claim_keeps_its_kind_of_touchdown(store, player, context, wanted):
    row = ask(store, "player_season", context, player=player, season=2023, stat="touchdowns")["rows"][0]
    assert row["stat"] == wanted


def test_intercepted_passes_follow_the_side_of_the_ball(store):
    def of(player, context, stat="passes"):
        return stats_of(ask(store, "player_season", context, player=player, season=2024, stat=stat))[0][0]

    assert of("Sam Same", "Linebacker Sam Same intercepted 0 passes.") == "def_interceptions"
    assert of("Sam Same", "Linebacker Sam Same had 0 passes intercepted.", "passes intercepted") \
        == "def_interceptions"
    assert of("Al Passer", "Al Passer had 0 passes intercepted.") == "passing_interceptions"



def test_a_count_inside_the_stat_words_is_ignored(store):
    for words in ("intercepted 2 passes", "2 interceptions"):
        rows = ask(store, "player_season", "Linebacker Sam Same intercepted 2 passes.", player="Sam Same", season=2024,
                   stat=words)
        assert stats_of(rows)[0][0] == "def_interceptions"
    assert tool._stat_phrase("rushes of 20 or more yards", "player") == "rushes of 20 or more yards"
