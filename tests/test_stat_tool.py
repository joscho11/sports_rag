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
        "lateral_receiving_yards": None, "qb_spike": 0, "qb_kneel": 0}


def _play(game, posteam, defteam, **values):
    season, week = int(game[:4]), int(game[5:7])
    return {**PLAY, "game_id": game, "season": season, "week": week, "posteam": posteam,
            "defteam": defteam, **values}


def _completion(game, off, deff, yards, yac, receiver, epa):
    return _play(game, off, deff, pass_attempt=1, complete_pass=1, passing_yards=yards, yards_after_catch=yac,
                 receiver_player_id=receiver, epa=epa, success=int(epa > 0), **{"pass": 1})


def _run(game, off, deff, yards, epa):
    return _play(game, off, deff, rush_attempt=1, rushing_yards=yards, rush=1, epa=epa, success=int(epa > 0))


def _game(game_id, week, away, home, away_score, home_score):
    return {"game_id": game_id, "season": int(game_id[:4]), "week": week, "game_type": "REG",
            "gameday": "2000-01-01", "home_team": home, "away_team": away,
            "home_score": home_score, "away_score": away_score}


def _player(pid, name, position, season, team, **stats):
    group = {"LB": "LB"}.get(position, position)
    row = {c: 0 for c in build.PLAYER_COLUMNS}
    row.update(player_id=pid, player_display_name=name, position=position, position_group=group,
               season=season, recent_team=team, receiving_yards_after_catch=0, passing_epa=None,
               rushing_epa=None, receiving_epa=None)
    row.update(stats)
    return row


def _write_raw(raw):
    (raw / "pbp").mkdir(parents=True)
    pd.DataFrame([
        _game("2016_01_SD_OAK", 1, "SD", "OAK", 14, 17),
        _game("2024_01_LAC_LV", 1, "LAC", "LV", 10, 20),
        _game("2024_02_LV_LA", 2, "LV", "LA", 24, 30),
        _game("2026_01_LA_LV", 1, "LA", "LV", 3, 7),
        _game("2026_02_LV_LA", 2, "LV", "LA", None, None),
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
        _player(None, None, None, 2024, "LV"),
        _player("0", "Zero Row", "QB", 2024, "LV"),
    ]
    pd.DataFrame(players).to_parquet(raw / "player_stats_reg.parquet")
    pd.DataFrame([{"pfr_id": "RunnRa00", "gsis_id": "rb"}]).to_parquet(raw / "players.parquet")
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
    assert of("epa per play") == pytest.approx((0.5 - 1.0 + 0.2 + 0.3) / 4)
    assert of("success rate") == pytest.approx(3 / 4)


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
    row = ask(store, "player_rank", player="Al Passer", season=2024, stat="EPA per attempt")["rows"][0]
    assert (row["value"], row["rank"], row["n_ranked"]) == (pytest.approx(0.1), 2, 2)
    row = ask(store, "player_rank", player="Al Passer", season=2024, stat="EPA per attempt",
              min_attempts=10)["rows"][0]
    assert (row["rank"], row["n_ranked"]) == (3, 3)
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
    assert values(ask(store, "leaders", season=2024, stat="EPA per attempt", n=1)) == [pytest.approx(0.2)]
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
    assert error("Al Passer", "passer rating") == "unknown_stat"
    assert error("Rae Runner", "YAC") == "unknown_stat"
    taken = ask(store, "player_season", player="Bo Thrower", season=2024, stat="sacks")
    assert values(taken) == [20] and taken["rows"][0]["stat"] == "sacks_suffered"
    assert values(ask(store, "player_season", "yards after contact", player="Rae Runner", season=2024,
                      stat="YAC")) == [300]
    assert ask(store, "team_season", team="LV", season=2024, stat="turnovers")["error"] == "unknown_stat"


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
