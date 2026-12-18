"""Tests for judging the stat tool arm, with the harness and the model replaced by fakes."""

import csv

from src import llm
from src.judge import statjudge


def _entry(claim_id, cites, verdict="supported"):
    claim = {"claim_id": claim_id, "text": f"claim {claim_id}"}
    stat = {"chunk_id": "stat:1", "text": f"row for {claim_id}", "metadata": {}}
    wiki = {"chunk_id": "1-0-0", "text": "article text", "metadata": {}}
    reply = {"predicted": verdict, "cites_tolerant": cites, "stat": {"passages": [stat]},
             "reply": "REASON: because"}
    return claim, [stat, wiki], reply


def test_each_verdict_is_judged_on_its_own_stat_row_and_uncited_ones_are_only_counted(tmp_path, monkeypatch):
    prompts = []

    def fake(prompt, provider, model=None, json_mode=False):
        prompts.append(prompt)
        return {"text": "JUDGMENT: justified\nREASON: ok", "input_tokens": 1, "output_tokens": 1, "cached": False}

    rebuilt = [_entry("a", ["stat:1"]), _entry("b", ["stat:1", "1-0-0"]), _entry("c", [], "not_found")]
    monkeypatch.setattr(statjudge, "rebuild", lambda split: rebuilt)
    monkeypatch.setattr(statjudge, "OUT", tmp_path)
    monkeypatch.setattr(llm, "complete_cached", fake)

    statjudge.run("script_holdout")

    with (tmp_path / "judge_stat_script_holdout.csv").open(encoding="utf-8", newline="") as file:
        rows = {r["claim_id"]: r["judgment"] for r in csv.DictReader(file)}
    assert rows == {"a": "justified", "b": "justified", "c": "not_judged_uncited"}
    assert all("row for c" not in p for p in prompts)
    assert any("[stat:1] row for a" in p and "row for b" not in p for p in prompts)


def test_dev_sample_is_seeded_and_needs_a_stat_row():
    rebuilt = [_entry(f"{i:03}", ["stat:1"]) for i in range(80)]
    rebuilt[0][2]["stat"]["passages"] = []
    first = statjudge.select("dev", rebuilt)
    assert len(first) == statjudge.DEV_SAMPLE
    assert first == statjudge.select("dev", rebuilt[::-1])
    assert "000" not in {claim["claim_id"] for claim, _, _ in first}
