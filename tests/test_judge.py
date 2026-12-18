"""Tests for the judge code. Hand-made data except the one set of checks on the saved calibration file."""

import random

import pytest
from sklearn.metrics import cohen_kappa_score

from src.judge import calibration, judge, stats


# --- parse_judgment ---------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("JUDGMENT: justified\nREASON: ok", "justified"),
    ("JUDGMENT: not_justified\nREASON: no", "not_justified"),
    ("judgment: Not Justified", "not_justified"),
    ("**JUDGMENT:** **not-justified**", "not_justified"),
    ("JUDGMENT: unclear", "unclear"),
    ("Judgement - justified", "justified"),
    ("JUDGMENT: justified | not_justified | unclear", None),
    ("The answer is fine.", None),
    ("", None),
    (None, None),
])
def test_parse_judgment(text, expected):
    assert judge.parse_judgment(text) == expected


def test_reason_is_capped_and_missing_reason_is_empty():
    assert len(judge.judge_reason("JUDGMENT: justified\nREASON: " + "x" * 500)) == judge.REASON_CAP
    assert judge.judge_reason("JUDGMENT: justified") == ""


def test_build_prompt_fills_every_placeholder_once(tmp_path):
    template = tmp_path / "t.txt"
    template.write_text("P:{passages}|C:{claim}|V:{verdict}|I:{cites}|R:{reason}", encoding="utf-8")
    item = {"shown_ids": ["1-0-0", "1-0-1"], "verdict": "supported", "cited_ids": ["1-0-1"]}
    lookup = {"1-0-0": {"text": "a {claim} b"}, "1-0-1": {"text": "c"}}
    out = judge.build_prompt(item, lookup, "because", template, "the claim")
    assert out == "P:[1-0-0] a {claim} b\n\n[1-0-1] c|C:the claim|V:supported|I:1-0-1|R:because"
    item["cited_ids"] = []
    assert "I:none|" in judge.build_prompt(item, lookup, "r", template, "x")


# --- stats ------------------------------------------------------------------

def test_kappa_matches_sklearn_on_random_vectors():
    rng = random.Random(3)
    for _ in range(20):
        truth = [rng.choice(stats.TRUTHS) for _ in range(60)]
        calls = [rng.choice(stats.JUDGMENTS) for _ in range(60)]
        expected = cohen_kappa_score([t == "justified" for t in truth], [c == "justified" for c in calls])
        assert stats.kappa(truth, calls) == pytest.approx(expected)


def test_two_by_two_hand_example():
    truth = ["justified"] * 4 + ["not_justified"] * 4
    calls = ["justified", "justified", "justified", "not_justified",
             "justified", "not_justified", "not_justified", "not_justified"]
    table = stats.confusion(truth, calls)
    assert table == [[3, 1, 0], [1, 3, 0]]
    found = stats.summary(truth, calls)
    assert found["kappa"] == pytest.approx(0.5)
    assert found["agreement"] == pytest.approx(0.75)
    assert found["classes"]["justified"] == {"precision": 0.75, "recall": 0.75}
    assert found["unclear_rate"] == 0


def test_confusion_shape_and_unclear_collapse():
    truth = ["justified", "not_justified", "justified"]
    calls = ["unclear", "unclear", None]
    table = stats.confusion(truth, calls)
    assert len(table) == 2 and all(len(row) == 3 for row in table)
    assert table == [[0, 0, 2], [0, 0, 1]]
    assert stats.class_scores(table)["justified"]["precision"] is None
    assert stats.kappa(truth, calls) == pytest.approx(0.0)


def test_bar_logic():
    assert stats.bar_check(0.6, 0.9)["passes"]
    assert not stats.bar_check(0.59, 0.95)["passes"]
    assert not stats.bar_check(0.8, 0.89)["passes"]
    assert not stats.bar_check(float("nan"), 1.0)["passes"]
    assert not stats.bar_check(0.9, None)["passes"]


def test_self_preference_and_holdout_lists():
    rows = [{"answer_provider": "gemini", "truth": "justified", "judgment": "justified"},
            {"answer_provider": "gemini", "truth": "not_justified", "judgment": "justified"},
            {"answer_provider": "ollama", "truth": "justified", "judgment": "not_justified"},
            {"answer_provider": "ollama", "truth": "not_justified", "judgment": "not_justified"}]
    gem, lla = stats.self_preference(rows)
    assert (gem["judge_justified_rate"], gem["code_justified_rate"], gem["gap"]) == (1.0, 0.5, 0.5)
    assert lla["gap"] == -0.5
    hold = [{"claim_id": "b", "label": "supported", "verdict": "supported", "judgment": "not_justified"},
            {"claim_id": "a", "label": "supported", "verdict": "contradicted", "judgment": "justified"},
            {"claim_id": "c", "label": "supported", "verdict": "supported", "judgment": "justified"}]
    assert [r["claim_id"] for r in stats.holdout_disagreements(hold)] == ["a", "b"]


# --- swaps ------------------------------------------------------------------

def _chunk(cid, text, page=1):
    return {"chunk_id": cid, "text": text, "metadata": {"page_id": page}, "distance": None}


def _rec(shown, cited, gold_cited):
    return {"shown_ids": shown, "cited_ids": cited, "gold_cited": gold_cited, "_gold": [(1, "GOLD")]}


PAGE = [_chunk("1-0-0", "intro"), _chunk("1-1-0", "has GOLD here"), _chunk("1-2-0", "other"), _chunk("1-3-0", "more")]


def test_swap_prefers_a_shown_replacement():
    lookup = {c["chunk_id"]: c for c in PAGE}
    rec = _rec(["1-1-0", "1-2-0"], ["1-1-0"], ["1-1-0"])
    out = calibration.make_swap(rec, lookup, lambda page: PAGE)
    assert out["cited_ids"] == ["1-2-0"] and out["shown_ids"] == ["1-1-0", "1-2-0"]
    assert out["swap_in_shown"] is True and out["gold_cited"] == []


def test_swap_substitutes_into_lowest_ranked_uncited_non_gold_slot():
    lookup = {c["chunk_id"]: c for c in PAGE} | {"9-0-0": _chunk("9-0-0", "x", 9), "9-0-1": _chunk("9-0-1", "y", 9)}
    rec = _rec(["1-1-0", "9-0-0", "9-0-1"], ["1-1-0"], ["1-1-0"])
    out = calibration.make_swap(rec, lookup, lambda page: PAGE)
    assert out["swap_in_shown"] is False
    assert out["shown_ids"][:2] == ["1-1-0", "9-0-0"] and out["shown_ids"][2] in {"1-0-0", "1-2-0", "1-3-0"}
    assert out["cited_ids"] == [out["shown_ids"][2]]
    assert "1-1-0" in out["shown_ids"] and "1-1-0" not in out["cited_ids"]


def test_swap_gives_up_without_a_replacement():
    lookup = {c["chunk_id"]: c for c in PAGE[:2]}
    rec = _rec(["1-1-0"], ["1-1-0"], ["1-1-0"])
    assert calibration.make_swap(rec, lookup, lambda page: PAGE[:2]) is None


# --- saved calibration file -------------------------------------------------

@pytest.fixture(scope="module")
def world():
    try:
        data = calibration.load_world("dev")
        records = {s: calibration.source_records(s, data) for s in calibration.SOURCES}
    except (FileNotFoundError, KeyError, SystemExit, ImportError, OSError) as error:
        pytest.skip(f"corpus or answer cache not available: {error}")
    return data, records


def test_calibration_is_deterministic_and_matches_recorded_sha(world):
    data, records = world
    first = calibration.select_calibration(records, data["lookup"], calibration.page_chunks)[0]
    second = calibration.select_calibration(records, data["lookup"], calibration.page_chunks)[0]
    assert calibration.to_bytes(first) == calibration.to_bytes(second)
    assert b"\r" not in calibration.to_bytes(first)
    if calibration.CALIBRATION.exists() and calibration.CALIBRATION_SHA.exists():
        assert calibration.to_bytes(first) == calibration.CALIBRATION.read_bytes()
        assert calibration.sha256_of_file(calibration.CALIBRATION) == calibration.CALIBRATION_SHA.read_text().strip()


def test_calibration_items_obey_their_definitions(world):
    data, _ = world
    if not calibration.CALIBRATION.exists():
        pytest.skip("calibration file not built")
    from src.rag import metrics

    gold = {c["claim_id"]: g for c, g in zip(data["claims"], data["gold"], strict=True)}
    items = calibration.read_items(calibration.CALIBRATION)
    text_keys = {"text", "reason", "claim", "passages", "reply"}
    for item in items:
        assert not text_keys & set(item)
        assert len(item["shown_ids"]) == 5
        holds = [i for i in item["cited_ids"] if i in item["shown_ids"]
                 and any(metrics.is_hit(c, gold[item["claim_id"]]) for c in [data["lookup"].get(i)] if c)]
        if item["kind"] == "positive":
            assert item["truth"] == "justified" and holds
        if item["kind"] == "swap":
            assert item["truth"] == "not_justified" and not holds
            assert item["swapped_from"] and "swap_in_shown" in item
        if item["kind"] != "positive" and item["kind"] != "swap":
            assert item["truth"] == "not_justified"


# --- v2 calibration ---------------------------------------------------------

def test_by_source_splits_agreement_by_answer_provider():
    rows = [{"answer_provider": "gemini", "truth": "justified", "judgment": "justified"},
            {"answer_provider": "gemini", "truth": "not_justified", "judgment": "not_justified"},
            {"answer_provider": "ollama", "truth": "justified", "judgment": "not_justified"},
            {"answer_provider": "ollama", "truth": "not_justified", "judgment": "not_justified"}]
    found = {r["answer_provider"]: r for r in stats.by_source(rows)}
    assert found["gemini"]["agreement"] == 1.0 and found["ollama"]["agreement"] == 0.5
    assert found["ollama"]["justified_recall"] == 0.0 and found["ollama"]["not_justified_recall"] == 1.0


def test_saved_v2_calibration_is_balanced_hash_checked_and_text_free():
    if not calibration.CALIBRATION_V2.exists():
        pytest.skip("v2 calibration file not built")
    items = calibration.read_items(calibration.CALIBRATION_V2)
    assert calibration.sha256_of_file(calibration.CALIBRATION_V2) == calibration.CALIBRATION_V2_SHA.read_text().strip()
    assert len(items) == 150 and len({i["item_id"] for i in items}) == 150
    for truth in ("justified", "not_justified"):
        by = {p: sum(i["provider"] == p and i["truth"] == truth for i in items) for p in ("gemini", "ollama")}
        assert abs(by["gemini"] - by["ollama"]) <= 2, (truth, by)
    assert {i["truth"] == "justified" for i in items if i["kind"] == "positive"} == {True}
    assert all("text" not in i for i in items)


def test_v2_selection_is_deterministic():
    pytest.importorskip("src.rag.chunk")
    if not calibration.CALIBRATION_V2.exists():
        pytest.skip("corpus not built")
    first = calibration.build_v2(write=False)
    again = calibration.build_v2(write=False)
    assert first["sha256"] == again["sha256"] == calibration.sha256_of_file(calibration.CALIBRATION_V2)
