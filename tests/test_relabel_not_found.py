import json

import duckdb
import pytest

from scripts import relabel_not_found as rule

LINKS = {1: "p1"}


@pytest.fixture
def con():
    found = duckdb.connect()
    columns = "carries INTEGER, receptions INTEGER, targets INTEGER, yards_after_contact INTEGER"
    found.execute(f"CREATE TABLE player_season (player_id VARCHAR, player_name VARCHAR, season INTEGER, {columns})")
    found.execute("CREATE TABLE player_week (player_id VARCHAR, season INTEGER, week INTEGER, carries INTEGER, "
                  "receptions INTEGER)")
    found.execute("INSERT INTO player_season VALUES ('p1', 'Sam Stone', 2003, 40, 4, 0, NULL), "
                  "('p1', 'Sam Stone', 2015, 40, 4, 0, 300), ('p1', 'Sam Stone', 2019, 40, 4, 0, 300), "
                  "('p2', 'Al Twin', 2003, 9, 1, 0, NULL), ('p3', 'Al Twin', 2003, 9, 1, 0, NULL)")
    found.execute("INSERT INTO player_week VALUES ('p1', 2003, 8, 3, 1)")
    return found


def claim(text, pages=(1,), claim_id="c1"):
    return {"claim_id": claim_id, "text": text, "label": "not_found", "gold_evidence": [], "page_ids": list(pages),
            "label_method": "auto"}


def settle(con, text, pages=(1,)):
    return rule.settle(claim(text, pages), con, LINKS)


@pytest.mark.parametrize("value, label", [(3, "supported"), (21, "contradicted")])
def test_game_row_decides(con, value, label):
    found = settle(con, f"In Week 8 of the 2003 NFL season, Sam Stone had {value} rushing attempts.")
    assert found["label"] == label
    assert found["ref"] == {"type": "stat", "table": "player_stats_week", "player_id": "p1", "season": 2003,
                            "week": 8, "column": "carries"}


def test_missing_game_with_total_below_claim(con):
    found = settle(con, "Sam Stone caught 5 passes in Week 9 of the 2003 NFL season.")
    assert found["label"] == "contradicted"
    assert found["ref"] == {"type": "stat", "table": "player_stats_reg", "player_id": "p1", "season": 2003,
                            "column": "receptions"}


def test_missing_game_with_total_not_below_claim(con):
    assert settle(con, "Sam Stone caught 4 passes in Week 9 of the 2003 NFL season.") is None


def test_season_claim(con):
    assert settle(con, "Sam Stone had 40 rushing attempts in the 2003 NFL regular season.")["label"] == "supported"
    assert settle(con, "In the 2003 NFL regular season, Sam Stone caught 9 passes.")["label"] == "contradicted"


def test_no_season_row(con):
    assert settle(con, "In the 2007 NFL regular season, Sam Stone caught 9 passes.") is None
    assert settle(con, "In Week 2 of the 2007 NFL season, Sam Stone caught 9 passes.") is None


def test_unrecorded_seasons(con, monkeypatch):
    assert settle(con, "Sam Stone gained 500 yards after contact in the 2015 NFL regular season.") is None
    found = settle(con, "Sam Stone gained 500 yards after contact in the 2019 NFL regular season.")
    assert found["label"] == "contradicted"
    monkeypatch.setitem(rule.UNRECORDED, "receptions", (2003, 2003))
    assert settle(con, "In the 2003 NFL regular season, Sam Stone caught 9 passes.") is None


@pytest.mark.parametrize("text", [
    "In the 2003 NFL regular season, Sam Stone had 3 rushing attempts of 40 or more yards.",
    "In the 2003 NFL regular season, Sam Stone broke 27 tackles.",
    'After a game in the 2003 season, Sam Stone told reporters, "We won."',
])
def test_unparsed_claim(con, text):
    assert settle(con, text) is None


def test_name_without_a_link_must_be_unique(con):
    assert settle(con, "In the 2003 NFL regular season, Sam Stone caught 9 passes.", pages=(5,))["player_id"] == "p1"
    assert settle(con, "In the 2003 NFL regular season, Al Twin caught 9 passes.", pages=(5,)) is None


def test_only_changed_lines_are_rewritten(con):
    keep = '{"claim_id":"c0",  "text": "Sam Stone spoke.", "label": "not_found", "page_ids": [1]}'
    change = json.dumps(claim("In the 2003 NFL regular season, Sam Stone caught 9 passes."))
    new, changes = rule.relabel(f"{keep}\n{change}\n", con, LINKS)
    first, second, last = new.split("\n")
    assert (first, last, len(changes)) == (keep, "", 1)
    row = json.loads(second)
    assert list(row) == list(json.loads(change))
    assert (row["label"], row["label_method"]) == ("contradicted", "table_rule")


@pytest.mark.parametrize("name", ["test.jsonl", "TEST.JSONL", "train.jsonl"])
def test_refuses_other_files(name):
    with pytest.raises(SystemExit):
        rule.main([str(rule.DEV.with_name(name))])
