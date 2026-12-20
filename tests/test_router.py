"""Tests for the stat router and arm wiring, with hand-made claims and fakes. No model, database or corpus."""

import json
from types import SimpleNamespace

import pytest

from src import llm
from src.harness import citations, config, runner, statarm
from src.rag import pipeline
from src.stats import router
from src.stats.tool import TOOLS

CLAIM = {"claim_id": "c1", "text": "Zed Quimby had 900 receiving yards in 2023.", "gold_evidence": []}
TEXT_CLAIM = {"claim_id": "c2", "text": "Zed Quimby grew up in Ohio.", "gold_evidence": []}
CHUNKS = [{"chunk_id": f"7-0-{i}", "text": f"chunk {i} with {{braces}}"} for i in range(6)]
ARGS = {"player": "Zed Quimby", "season": 2023, "stat": "receiving yards"}
GOOD = {"stat_checkable": True, "tool": "player_season", "args": ARGS, "value": 900, "comparison": "equals"}
ROW = {"entity_id": "00-1", "season": 2023, "through_week": None, "column": "receiving_yards", "game_id": None,
       "value": 850, "as_of": "2026-12-15"}
BASE = config.load(config.ROOT / "configs" / "harness" / "hybrid_page_5b.yaml")
STAT = config.load(config.ROOT / "configs" / "harness" / "hybrid_page_stat.yaml")


def fake(*texts):
    seen = []

    def complete(prompt, provider, model=None, json_mode=False):
        assert json_mode
        seen.append(prompt)
        return {"text": texts[len(seen) - 1], "input_tokens": 10, "output_tokens": 2}

    complete.seen = seen
    return complete


class Store:
    as_of, through_week = "2026-12-15", 14

    def __init__(self, rows=(), error=None):
        self.rows, self.error = list(rows), error

    def execute(self, tool, args, context=None):
        return {"tool": tool, "args": args, "error": self.error, "rows": self.rows}


@pytest.fixture(autouse=True)
def fake_tool(monkeypatch):
    monkeypatch.setattr(statarm, "_tool", lambda: SimpleNamespace(render_row=lambda row: f"nflverse: {row['value']}"))


@pytest.mark.parametrize("text,wanted", [
    (CLAIM["text"], True), ("He was the first pick.", True), ("Nobody led the league more.", True),
    ("She caught twelve passes.", True), (TEXT_CLAIM["text"], False), ("He stopped playing football.", False)])
def test_prefilter(text, wanted):
    assert router.prefilter(text) is wanted


def test_prefiltered_claim_makes_no_call():
    complete = fake()
    found = router.route(TEXT_CLAIM["text"], "gemini", complete=complete)
    assert found["prefiltered"] and not found["stat_checkable"] and found["calls"] == 0 and not complete.seen


def test_validator_accepts_and_normalizes():
    reply = {**GOOD, "args": {**ARGS, "season": ["2022", 2023]}}
    assert router.validate(f"```json\n{json.dumps(reply)}\n```")["args"]["season"] == [2022, 2023]
    rank = {**GOOD, "tool": "player_rank", "args": {"player": "Z", "season": 2023, "stat": "sacks", "min_attempts": None}}
    assert router.validate(json.dumps(rank))["args"] == {"player": "Z", "season": 2023, "stat": "sacks"}
    no = router.validate('{"stat_checkable": false, "tool": null, "args": null}')
    assert no["tool"] is None and not no["stat_checkable"]


@pytest.mark.parametrize("reply", [
    "not json", "[]", '{"tool": "game"}', json.dumps({**GOOD, "tool": "sql"}), json.dumps({**GOOD, "tool": ["game"]}),
    json.dumps({**GOOD, "args": {"player": "Z"}}),
    json.dumps({**GOOD, "tool": "player_rank", "args": {"player": "Z", "season": 2023}}), json.dumps({**GOOD, "args": {**ARGS, "team": "x"}}),
    json.dumps({**GOOD, "args": {**ARGS, "season": "last year"}}),
    json.dumps({**GOOD, "args": {**ARGS, "season": [2020, 2021, 2022, 2023]}})])
def test_validator_rejects(reply):
    with pytest.raises(router.Invalid):
        router.validate(reply)


def test_retry_sends_the_error_in_a_new_prompt():
    complete = fake("not json", json.dumps(GOOD))
    found = router.route(CLAIM["text"], "ollama", complete=complete)
    assert found["tool"] == "player_season" and found["calls"] == 2 and found["error"] is None
    first, second = complete.seen
    assert first != second and second.startswith(first) and "not a JSON object" in second


def test_through_week_needs_partial_season_wording():
    args = {"team": "Zed City", "season": 2023, "stat": "points per game", "through_week": 4}
    reply = json.dumps({**GOOD, "tool": "team_season", "args": args})
    full = router.route("Zed City averaged 20 points per game in 2023.", "ollama", complete=fake(reply))
    part = router.route("Zed City averaged 20 points per game through Week 4 of 2023.", "ollama",
                        complete=fake(reply))
    assert "through_week" not in full["args"] and part["args"]["through_week"] == 4


def test_two_bad_replies_give_up():
    found = router.route(CLAIM["text"], "gemini", complete=fake("x", "y"))
    assert not found["stat_checkable"] and found["calls"] == 2 and found["error"] and found["tokens"] == 24


def test_rag_v2_differs_from_v1_on_line_two_only():
    one = pipeline.PROMPT.read_text(encoding="utf-8").split("\n")
    two = pipeline.STAT_PROMPT.read_text(encoding="utf-8").split("\n")
    assert len(one) == len(two) and [i for i, (a, b) in enumerate(zip(one, two)) if a != b] == [1]


def _prompts(monkeypatch, claim, store, route_reply):
    """The answer prompts sent for a claim with the stat tool off, then on."""
    sent = []

    def complete(prompt, provider, model=None, json_mode=False):
        if json_mode:
            return {"text": route_reply, "input_tokens": 1, "output_tokens": 1}
        sent.append(prompt)
        return {"text": "VERDICT: contradicted\nCITES: stat:1", "model": "m", "latency_s": 0, "input_tokens": 1,
                "output_tokens": 1, "cached": True}

    monkeypatch.setattr(llm, "complete_cached", complete)
    off = runner.answer(claim, CHUNKS, BASE)
    on = runner.answer(claim, CHUNKS, STAT, store)
    assert "stat" not in off
    return sent, on


@pytest.mark.parametrize("claim,store,reply", [
    (TEXT_CLAIM, Store([ROW]), "unused"),
    (CLAIM, Store([ROW]), '{"stat_checkable": false}'),
    (CLAIM, Store(error="ambiguous_name"), json.dumps(GOOD)),
    (CLAIM, Store(), json.dumps(GOOD)),
    (CLAIM, Store([ROW]), "bad")])
def test_claims_without_rows_build_the_same_prompt(monkeypatch, claim, store, reply):
    (off, on), found = _prompts(monkeypatch, claim, store, reply)
    assert off == on and not found["stat"]["passages"]


def test_stat_claim_gets_rag_v2_with_at_most_five_rows_first(monkeypatch):
    (off, on), found = _prompts(monkeypatch, CLAIM, Store([ROW] * 7), json.dumps(GOOD))
    assert off != on and "highest trust" in on and "[stat:5]" in on and "[stat:6]" not in on
    assert on.index("[stat:5]") < on.index("[7-0-0]") and "[7-0-4]" in on and "[7-0-5]" not in on
    assert found["cites_valid"] and found["cites_tolerant"] == ["stat:1"]


def test_stat_cites_stay_out_of_article_metrics():
    found = citations.score_claim(["7-0-0"], ["stat:1"], "contradicted", "contradicted", [], {})
    assert found["n_cites"] == 0 and found["cites_valid"] and not found["uncited_verdict"]
    summary = citations.summarize([{**found, "n_cites_strict": 0, "source_type": "stat"}])
    assert summary["cited_nothing_share"] == 0 and summary["uncited_verdicts"] == 0 and summary["n_cites"] == 0
    mixed = citations.score_claim(["7-0-0"], ["stat:9", "7-0-0"], "supported", "supported", [], {})
    assert mixed["n_cites"] == 1 and mixed["cites_valid"]


def test_stat_cites_match_gold_references():
    ref = {"type": "stat", "table": "player_stats_reg", "player_id": "00-1", "season": 2023,
           "column": "receiving_yards"}
    found = citations.score_stat([{**ROW, "season": 2022}, ROW], ["stat:1", "stat:2", "stat:3", "7-0-0"], [ref])
    assert (found["n_stat_cites"], found["n_match_stat_cites"], found["n_invalid_stat_cites"]) == (3, 1, 1)
    game = {"type": "stat", "table": "schedules", "game_id": "g1", "column": "home_score"}
    assert citations.matches_gold({"game_id": "g1", "column": "home_score"}, game)
    assert not citations.matches_gold({"game_id": "g1", "column": "away_score"}, game)
    assert not citations.matches_gold({**ROW, "season": None}, ref)


def test_log_holds_no_claim_text(tmp_path):
    echoed = {**GOOD, "args": {**ARGS, "stat": CLAIM["text"] + " and much more text"}}
    found = statarm.lookup(CLAIM, STAT, Store([{**ROW, "label": "secret label"}]), complete=fake(json.dumps(echoed)))
    path = statarm.write_log(tmp_path, "dev", "gemini", [CLAIM], [{"stat": found}])
    text = path.read_text(encoding="utf-8")
    assert path.name == "dev-gemini.jsonl" and "much more" not in text and "secret label" not in text
    assert json.loads(text)["result"]["rows"][0]["value"] == 850


def test_stat_parts_change_the_hash_only_when_on():
    assert statarm.hash_parts(BASE) == {}
    parts = statarm.hash_parts(STAT, Store([ROW]))
    assert parts["stats_as_of"] == "2026-12-15 week 14" and set(parts) == {"tool", "rag_v2", "router_prompt", "stats_as_of"}
    later = {**parts, "stats_as_of": "2026-12-22 week 15"}
    assert config.run_hash(STAT, "dev", **parts) != config.run_hash(STAT, "dev", **later)


def test_chunk_lookup_ignores_stat_ids(monkeypatch):
    from src.rag import chunk

    monkeypatch.setattr(chunk, "manifest", lambda: {"files": []})
    assert runner.chunk_lookup_for(["stat:1"]) == {}


def test_gate_skips_without_the_stat_database(monkeypatch, tmp_path):
    from src.harness import gate

    monkeypatch.setattr(statarm, "DB_PATH", tmp_path / "missing.duckdb")
    with pytest.raises(gate.GateSkipped, match="stat database"):
        gate._check_inputs(STAT)


def test_router_v2_adds_player_windows_and_leaves_v1_alone():
    v1 = (router.PROMPT.parent / "router_v1.txt").read_text(encoding="utf-8")
    v2 = (router.PROMPT.parent / "router_v2.txt").read_text(encoding="utf-8")
    assert '"weeks"' not in v1 and '"weeks": [first week, last week]' in v2
    changed = [i for i, (a, b) in enumerate(zip(v1.split("\n"), v2.split("\n"))) if a != b]
    assert len(v1.split("\n")) == len(v2.split("\n")) and changed == [1, 5, 16]


@pytest.mark.parametrize("extra,wanted", [
    ({"through_week": "8"}, {"through_week": 8}), ({"weeks": [5, "9"]}, {"weeks": [5, 9]})])
def test_validator_accepts_player_windows(extra, wanted):
    reply = {**GOOD, "args": {**ARGS, **extra}}
    assert router.validate(json.dumps(reply))["args"] == {**ARGS, **wanted}


@pytest.mark.parametrize("weeks", [[9, 5], [5], [1, 2, 3], "5-9", [0, 3], ["a", 3]])
def test_validator_rejects_bad_weeks(weeks):
    with pytest.raises(router.Invalid):
        router.validate(json.dumps({**GOOD, "args": {**ARGS, "weeks": weeks}}))


def test_weeks_are_for_player_season_only():
    reply = {**GOOD, "tool": "team_season", "args": {"team": "Zed City", "season": 2023, "stat": "ppg", "weeks": [1, 4]}}
    with pytest.raises(router.Invalid):
        router.validate(json.dumps(reply))


def test_partial_season_guard_covers_player_calls():
    reply = json.dumps({**GOOD, "args": {**ARGS, "through_week": 4, "weeks": [1, 4]}})
    full = router.route("Zed Quimby had 900 receiving yards in 2023.", "ollama", complete=fake(reply))
    assert full["args"] == ARGS
    both = router.route("Zed Quimby had 900 receiving yards through Week 4 of 2023.", "ollama",
                        complete=fake(reply, json.dumps({**GOOD, "args": {**ARGS, "weeks": [1, 4]}})))
    assert both["args"]["weeks"] == [1, 4] and both["calls"] == 2 and both["error"] is None
    ranged = router.route("Zed Quimby had 400 receiving yards in Weeks 5 through 9 of 2023.", "ollama",
                          complete=fake(json.dumps({**GOOD, "args": {**ARGS, "weeks": [5, 9]}})))
    assert ranged["args"]["weeks"] == [5, 9]


def test_script_holdout_v2_is_a_registered_split_without_its_file():
    from src.judge import statjudge
    assert config.check_split("script_holdout_v2") == "script_holdout_v2"
    assert "script_holdout_v2" in config.CLAIM_SPLITS and "script_holdout_v2" in statjudge.SETS
    assert "test" not in config.SPLITS
    assert config.run_hash(STAT, "script_holdout_v2") != config.run_hash(STAT, "script_holdout")


def test_router_v3_names_the_new_lookups():
    v3 = router.PROMPT.read_text(encoding="utf-8")
    assert router.PROMPT.name == "router_v3.txt" and STAT["router_prompt"] == "configs/prompts/router_v3.txt"
    assert statarm.router_prompt(STAT) == router.PROMPT and statarm.router_prompt(BASE) == router.PROMPT
    for name in TOOLS:
        assert f"{name}: {{" in v3


@pytest.mark.parametrize("tool_name,args", [
    ("player_game", {"player": "Zed Quimby", "season": 2023, "stat": "receiving yards", "week": 3}),
    ("player_game", {"player": "Zed Quimby", "season": 2023, "opponent": "Chargers"}),
    ("connection", {"passer": "Al Arm", "receiver": "Zed Quimby", "season": [2020, 2021, 2022, 2023]}),
    ("connection", {"passer": "Al Arm", "receiver": "Zed Quimby"}),
    ("team_record", {"team": "Raiders", "season": 2023, "through_week": 8}),
])
def test_validator_accepts_the_new_lookups(tool_name, args):
    reply = {**GOOD, "tool": tool_name, "args": args}
    assert router.validate(json.dumps(reply))["args"] == args


@pytest.mark.parametrize("tool_name,args", [
    ("player_game", {"player": "Zed Quimby", "season": 2023, "stat": "receiving yards"}),
    ("connection", {"receiver": "Zed Quimby"}),
    ("player_season", {**ARGS, "season": [2020, 2021, 2022, 2023]}),
    ("team_record", {"team": "null", "season": 2023}),
])
def test_validator_refuses_incomplete_lookups(tool_name, args):
    with pytest.raises(router.Invalid):
        router.validate(json.dumps({**GOOD, "tool": tool_name, "args": args}))


def test_blank_and_unwanted_window_args_do_not_lose_the_claim():
    junk = {**GOOD, "args": {**ARGS, "through_week": "null", "weeks": "None"}}
    assert router.route(CLAIM["text"], "ollama", complete=fake(json.dumps(junk)))["args"] == ARGS
    wrong = {**GOOD, "args": {**ARGS, "through_week": "8.5"}}
    found = router.route(CLAIM["text"], "ollama", complete=fake(json.dumps(wrong)))
    assert (found["args"], found["calls"], found["error"]) == (ARGS, 1, None)


@pytest.mark.parametrize("ref,extra,wanted", [
    ({"table": "player_stats_week", "week": 3}, {"week": 3, "opponent": "LAC", "meetings": 1}, True),
    ({"table": "player_stats_week", "week": 3}, {"week": 4}, False),
    ({"table": "player_stats_reg"}, {"week": 3}, False),
    ({"table": "player_stats_reg"}, {"opponent": "LAC", "meetings": 2}, False),
    ({"table": "player_stats_week", "opponent": "LAC"}, {"opponent": "LAC", "meetings": 2}, True),
    ({"table": "player_stats_week", "opponent": "LAC"}, {"opponent": "LAC", "week": 3, "meetings": 2}, False),
    ({"table": "connection", "passer_id": "00-9"}, {"passer_id": "00-9"}, True),
    ({"table": "connection", "passer_id": "00-9"}, {}, False),
    ({"table": "player_stats_reg"}, {"passer_id": "00-9"}, False),
    ({"table": "connection", "passer_id": "00-9", "seasons": [2022, 2023]},
     {"passer_id": "00-9", "season": None, "seasons": [2022, 2023]}, True),
])
def test_stat_cites_match_the_span_of_games(ref, extra, wanted):
    ref = {"type": "stat", "player_id": "00-1", "season": 2023, "column": "receiving_yards", **ref}
    assert citations.matches_gold({**ROW, **extra}, ref) is wanted


def test_stat_cites_match_a_team_record():
    ref = {"type": "stat", "table": "team_record", "team": "LV", "season": 2023, "column": "wins"}
    row = {**ROW, "entity_id": "LV", "column": "wins"}
    assert citations.matches_gold(row, ref)
    assert not citations.matches_gold({**row, "through_week": 8}, ref)


def lookup_reply(tool_name, **args):
    return json.dumps({**GOOD, "tool": tool_name, "args": {"player": "Zed Quimby", "season": 2023, **args}})


@pytest.mark.parametrize("claim,args", [
    ("Zed Quimby caught 3 touchdown passes in the 2023 season.", {"week": 3}),
    ("Zed Quimby had 900 receiving yards in 2023.", {}),
    ("Zed Quimby averaged 9 yards per game in 2023.", {"week": 9}),
])
def test_a_season_claim_sent_to_player_game_is_read_as_the_season(claim, args):
    reply = lookup_reply("player_game", stat="receiving yards", **args)
    found = router.route(claim, "ollama", complete=fake(reply))
    assert (found["tool"], found["args"]) == ("player_season",
                                              {"player": "Zed Quimby", "season": 2023, "stat": "receiving yards"})


@pytest.mark.parametrize("claim,args,kept", [
    ("Zed Quimby had 90 yards in Week 3 of 2023.", {"week": 3}, {"week": 3}),
    ("Zed Quimby had 90 yards in the 2023 opener.", {"week": 1}, {"week": 1}),
    ("Zed Quimby had 90 yards against the Bears.", {"week": 90, "opponent": "Bears"}, {"opponent": "Bears"}),
    ("Zed Quimby torched the Bears for 90 yards.", {"opponent": "Chicago Bears"}, {"opponent": "Chicago Bears"}),
])
def test_player_game_keeps_only_the_week_the_claim_states(claim, args, kept):
    reply = lookup_reply("player_game", stat="receiving yards", **args)
    found = router.route(claim, "gemini", complete=fake(reply))
    assert found["tool"] == "player_game"
    assert {k: v for k, v in found["args"].items() if k in ("week", "opponent")} == kept


def test_player_game_with_only_an_invented_week_is_retried():
    reply = lookup_reply("player_game", stat="receiving yards", week=90)
    found = router.route("Zed Quimby had 90 yards in a win.", "ollama", complete=fake(reply, reply))
    assert (found["stat_checkable"], found["calls"]) == (False, 2)


@pytest.mark.parametrize("claim,checkable", [
    ("The Jets went 10-6 in 2004.", True), ("The Jets won 10 games in 2004.", True),
    ("A 2004 trade sent him to the Jets.", False)])
def test_team_record_needs_a_claim_about_a_record(claim, checkable):
    reply = json.dumps({**GOOD, "tool": "team_record", "args": {"team": "Jets", "season": 2004}})
    found = router.route(claim, "ollama", complete=fake(reply))
    assert (found["stat_checkable"], found["error"]) == (checkable, None)


def test_a_playoff_game_is_not_looked_up_in_the_regular_season():
    reply = lookup_reply("player_game", stat="passing yards", opponent="Eagles")
    claim = "Zed Quimby threw for 265 yards against the Eagles in the NFC Championship."
    found = router.route(claim, "ollama", complete=fake(reply))
    assert (found["stat_checkable"], found["tool"], found["error"]) == (False, None, None)
