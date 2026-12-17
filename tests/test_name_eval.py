"""Tests for the name-matcher evaluation and the not_found recheck. All names and text are made up."""

import hashlib

import pytest

from src.evals import core, recheck
from src.rag import name_eval, run

TEXT = "Zed Quimby caught 7 passes for 80 yards in 1990 and Zed Quimby retired in 1995."
PAGES = {
    5: {"page_id": 5, "title": "Zed Quimby (American football)", "article_type": "player",
        "text": 'Nickname: Zippy\nZed Quimby (born 1960) is a player. Zed Quimby caught 7 passes for 80 yards in 1990.'},
    6: {"page_id": 6, "title": "Amy Vandelay", "article_type": "player", "text": "Amy Vandelay was a player."},
}


def claim(claim_id="c1", text=TEXT, page_id=5, label="supported"):
    ref = {"type": "sentence", "page_id": page_id, "section": "lead", "sha256": "x"}
    return {"claim_id": claim_id, "text": text, "label": label, "source_type": "text", "gold_evidence": [ref],
            "page_ids": [page_id], "era": "2015+", "fame_tier": "high", "claim_season": 1990}


def many(count=8):
    out = []
    for i in range(count):
        out.append(claim(f"c{i}", TEXT if i % 2 else TEXT.replace("Zed Quimby", "Amy Vandelay"),
                         5 if i % 2 else 6))
    return out


def test_variants_are_deterministic_and_keep_gold():
    first = name_eval.variants_bytes(name_eval.make_variants(many(), PAGES, n=4))
    second = name_eval.variants_bytes(name_eval.make_variants(many(), PAGES, n=4))
    assert first == second and hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    rows = name_eval.make_variants(many(), PAGES, n=4)
    assert len(rows) == 12 and {r["variant_type"] for r in rows} == set(name_eval.VARIANT_TYPES)
    sources = {c["claim_id"]: c for c in many()}
    for row in rows:
        source = sources[row["claim_id"]]
        assert all(row[k] == source[k] for k in name_eval.GOLD_FIELDS)
        assert row["original_text"] == source["text"] and row["text"] != source["text"]
        assert row["name_surface"] in row["text"]


def test_variant_forms():
    rows = {r["variant_type"]: r for r in name_eval.make_variants([claim()], PAGES, n=1)}
    assert rows["last_name"]["text"] == TEXT.replace("Zed Quimby", "Quimby")
    assert rows["nickname_or_initial"]["name_surface"] == "Zippy Quimby"
    other = {r["variant_type"]: r for r in name_eval.make_variants([claim("c9", TEXT.replace("Zed Quimby", "Amy Vandelay"), 6)],
                                                                   PAGES, n=1)}
    assert other["nickname_or_initial"]["name_surface"] == "A. Vandelay"


def test_misspelling_is_one_edit():
    for row in name_eval.make_variants(many(), PAGES, n=4):
        if row["variant_type"] == "misspelling":
            assert name_eval.edit_distance(row["name_surface"], core.display_name(
                PAGES[row["page_ids"][0]]["title"])) == 1


def test_claims_without_a_name_in_text_are_skipped():
    assert name_eval.make_variants([claim(text="Someone caught 7 passes in 1990.")], PAGES, n=3) == []


class FakeMatcher:
    def __init__(self, table):
        self.table = table

    def match(self, text):
        return self.table.get(text, [])

    def explain(self, text):
        return [{"rule": "full_name"}] if self.table.get(text) else []


def test_detection_counts_right_wrong_and_none():
    claims = [claim("a", "right text", 5), claim("b", "wrong text", 5), claim("c", "none text", 5),
              claim("d", "extra text", 5)]
    claims[3]["era"] = "2000-2014"
    matcher = FakeMatcher({"right text": [5], "wrong text": [6], "extra text": [5, 6, 7]})
    found = name_eval.detect(matcher, claims)
    assert [f["pages"] for f in found] == [[5], [6], [], [5, 6, 7]] and found[0]["rules"] == ["full_name"]
    rows = name_eval.score_claims(found, claims)
    lines = {(g, v): rest for g, v, *rest in name_eval.aggregate(rows)}
    # n, detected, rate, gold known, detected with gold, match, match rate, wrong, wrong rate, extra, extra per
    assert lines["overall", "all"] == [4, 3, 0.75, 4, 3, 2, 0.6667, 1, 0.3333, 3, 1.0]
    assert lines["era_group", "older"][:2] == [1, 1] and lines["era_group", "2015+"][:2] == [3, 2]


def test_gold_falls_back_to_name_gold_for_script_claims():
    script = {**claim("s", "script text"), "gold_evidence": []}
    rows = name_eval.score_claims(name_eval.detect(FakeMatcher({"script text": [5]}), [script]), [script], {"s": {5}})
    assert rows[0]["gold_known"] and rows[0]["gold_match"]
    rows = name_eval.score_claims(name_eval.detect(FakeMatcher({"script text": [5]}), [script]), [script])
    assert not rows[0]["gold_known"]


class Guarded(dict):
    """A claim whose gold keys raise when touched."""

    def __getitem__(self, key):
        if key not in ("claim_id", "text"):
            raise AssertionError(f"detect read {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        raise AssertionError(f"detect read {key}")


def test_detect_reads_only_the_text():
    guarded = Guarded(claim("g", "right text"))
    assert name_eval.detect(FakeMatcher({"right text": [5]}), [guarded])[0]["pages"] == [5]
    with pytest.raises(TypeError):
        name_eval.detect(FakeMatcher({}), [{"claim_id": "x", "text": b"bytes"}])


def test_fill_table_covers_every_matcher_and_corpus():
    claims = [claim("a", "right text", 5)]
    builders = {"v1": lambda pages: FakeMatcher({}), "v2": lambda pages: FakeMatcher({"right text": [5]})}
    metrics, per_claim = name_eval.fill_table(builders, {"v1": [], "v2": []}, {"dev": claims})
    overall = {(r[0], r[1]): r[7] for r in metrics if r[3] == "overall"}
    assert overall == {("v1", "v1"): 0.0, ("v1", "v2"): 0.0, ("v2", "v1"): 1.0, ("v2", "v2"): 1.0}
    assert len(per_claim) == 4 and all(len(r) == len(name_eval.CLAIM_COLUMNS) for r in per_claim)


def test_split_choices_reject_test():
    assert "test" not in run.SPLITS
    with pytest.raises(SystemExit) as error:
        run.main(["--split", "test", "--retrieval-only"])
    assert error.value.code == 2


# --- Recheck ----------------------------------------------------------------

CLAIM_TEXT = "Zed Quimby caught 1,234 passes for 80 yards in 1990."
PAGE_TEXT = "Zed Quimby caught 1234 passes for 80 yards in 1990 for the Dallas team, a record that stood for years."


def test_number_in_sentence_flags_only_an_exact_number_sentence():
    assert recheck.number_in_sentence(CLAIM_TEXT, PAGE_TEXT)
    assert not recheck.number_in_sentence(CLAIM_TEXT, PAGE_TEXT.replace("1234", "1235"))
    assert not recheck.number_in_sentence("Zed Quimby was a good player in the league.", PAGE_TEXT)
    assert not recheck.number_in_sentence(CLAIM_TEXT, "Zed Quimby played 1234 80 1990 games somewhere else, long ago.")


def test_stat_match_ignores_the_season_and_needs_every_number():
    assert recheck.stat_match([7.0, 1990.0], 1990, [{7.0, 80.0}])
    assert not recheck.stat_match([7.0, 99.0, 1990.0], 1990, [{7.0, 80.0}])
    assert not recheck.stat_match([1990.0], 1990, [{1990.0}])


def test_recheck_run_flags_planted_sentence_only(tmp_path):
    pages = [{"page_id": 5, "title": "Zed Quimby", "text": PAGE_TEXT},
             {"page_id": 6, "title": "Amy Vandelay", "text": "Amy Vandelay was a player who never scored."}]

    class Matcher:
        def match(self, text):
            return [5] if "Quimby" in text else [6] if "Vandelay" in text else []

    planted = {"claim_id": "p", "text": CLAIM_TEXT, "label": "not_found", "claim_season": 1990}
    clean = {"claim_id": "q", "text": "Amy Vandelay caught 55 passes in 1990.", "label": "not_found",
             "claim_season": 1990}
    other_label = {**planted, "claim_id": "r", "label": "supported"}
    test_bytes = "\n".join(__import__("json").dumps(c) for c in (planted, clean, other_label)).encode()

    class Stats:
        def get(self, player_id, season):
            return []

    original = recheck.read_claims
    recheck.read_claims = lambda split, tb=None: original(split, tb) if split == "test" else []
    try:
        counts = recheck.run(Matcher(), pages, {5}, Stats(), {}, test_bytes, out=tmp_path / "out.csv")
    finally:
        recheck.read_claims = original
    assert counts == {("test", "number_in_sentence"): 1}
    (row,) = core.read_csv(tmp_path / "out.csv")
    assert (row["split"], row["claim_id"], row["rule"], row["page_id"], row["page_in_v1"]) == (
        "test", "p", "number_in_sentence", "5", "true")
    assert "Dallas" not in (tmp_path / "out.csv").read_text(encoding="utf-8")


def test_recheck_ignores_the_season_and_the_pages_own_name():
    sentence = "His 2,298 scrimmage yards in a single season marked the most in team history and was the 12th most all time."
    claim_text = "Zed Quimby had 2,298 scrimmage yards in the 2025 season, the 12th-most in NFL history."
    assert not recheck.number_in_sentence(claim_text, sentence)
    assert recheck.number_in_sentence(claim_text, sentence, season=2025, title="Zed Quimby")
    assert not recheck.number_in_sentence(claim_text.replace("2,298", "2,299"), sentence, 2025, "Zed Quimby")


def test_current_variants_are_last_name_only_for_2015_players_and_deterministic():
    pages = {5: {**PAGES[5], "era": "2015+"}, 6: {**PAGES[6], "era": "1980-1999"}}
    claims = [claim(f"c{i}", TEXT, 5) for i in range(6)] + [claim("old", TEXT.replace("Zed Quimby", "Amy Vandelay"), 6)]
    first = name_eval.make_current_variants(claims, pages, seed=1, n=4)
    assert first == name_eval.make_current_variants(claims, pages, seed=1, n=4)
    assert len(first) == 4 and {v["variant_type"] for v in first} == {"last_name"}
    assert all("Quimby" in v["text"] and "Zed" not in v["text"] and v["claim_id"] != "old" for v in first)
