"""Checks on the claim set, and unit tests for the parser, the metrics and the text helpers."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from src.evals import core, run, text

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "03_evals.ipynb"
NOTEBOOKS = [NOTEBOOK, ROOT / "notebooks" / "04_baseline_rag.ipynb"]  # both print article text in one tagged cell


@pytest.fixture(scope="module")
def claims():
    """{split: claims} for the split files that exist."""
    found = {split: core.read_jsonl(core.EVALS / f"{split}.jsonl") for split in core.SPLITS}
    if not any(found.values()):
        pytest.skip("claim set not built")
    return found


def test_no_page_is_in_two_splits():
    path = core.EVALS / "page_splits.csv"
    if not path.exists():
        pytest.skip("splits not made")
    rows = core.read_csv(path)
    splits = {int(r["page_id"]): r["split"] for r in rows}
    assert len(splits) == len(rows)
    for split in core.SPLITS:
        used = {i for claim in core.read_jsonl(core.EVALS / f"{split}.jsonl") for i in claim["page_ids"]}
        assert not [i for i in used if splits[i] != split], split


def test_test_split_matches_d14():
    decisions = (ROOT / "DECISIONS.md").read_text(encoding="utf-8")
    entry = re.search(r"^- D14\b.*?(?=^- D\d|\Z)", decisions, re.M | re.S)
    if not entry:
        pytest.skip("D14 not written yet")
    frozen = re.findall(r"\b[0-9a-f]{64}\b", entry[0])[-1:]
    assert frozen, "D14 has no sha256"
    assert hashlib.sha256((core.EVALS / "test.jsonl").read_bytes()).hexdigest() == frozen[0]


def test_every_claim_has_every_field(claims):
    for split, rows in claims.items():
        for claim in rows:
            assert tuple(claim) == core.FIELDS, claim.get("claim_id")
            assert claim["split"] == split and claim["sport"] == "nfl" and claim["text"]
            assert claim["label"] in (*core.LABELS, "needs_joseph")
            assert claim["label"] != "needs_joseph" or split != "test"
    ids = [claim["claim_id"] for rows in claims.values() for claim in rows]
    assert len(ids) == len(set(ids))


def test_no_claim_copies_its_gold_sentence(claims):
    sidecar = {r["sha256"]: r["text"] for r in core.read_jsonl(core.PRIVATE / "evidence_text.jsonl")}
    if not sidecar:
        pytest.skip("no sentence sidecar")
    copied = [claim["claim_id"] for rows in claims.values() for claim in rows for ref in claim["gold_evidence"]
              if ref["type"] == "sentence" and core.shares_run(claim["text"], sidecar[ref["sha256"]])]
    assert not copied


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_private_notebook_cells_are_empty(notebook):
    if not notebook.exists():
        pytest.skip("notebook missing")
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    private = [c for c in cells if "private-output" in c["metadata"].get("tags", [])]
    assert private, "no cell is tagged private-output"
    assert not [c.get("id") for c in private if c.get("outputs")]


# --- Unit tests (made-up text only) -----------------------------------------

@pytest.mark.parametrize("reply, label", [
    ("VERDICT: supported\nREASON: yes", "supported"),
    ("**Verdict:** Contradicted\nREASON: no", "contradicted"),
    ("Sure.\nVERDICT: not found", "not_found"),
    ("VERDICT: maybe", None),
    ("I think it is supported.", None),
])
def test_parse_verdict(reply, label):
    assert run.parse_verdict(reply) == label


def test_score_uses_labels_present_in_gold():
    gold = ["supported", "supported", "contradicted", "contradicted"]
    predicted = ["supported", "not_found", "contradicted", "supported"]
    accuracy, macro = run.score(gold, predicted)
    assert accuracy == 0.5
    assert macro == pytest.approx((0.5 + 2 / 3) / 2)  # not_found is not in gold, so it adds no class
    assert run.score(["not_found"], ["unreadable"]) == (0.0, 0.0)


def test_split_sentences_keeps_initials_and_abbreviations():
    line = 'J. D. Doe joined the St. Paul club in the U.S. in 1950. He wore No. 7 vs. Smalltown. "Fine." Then he left.'
    assert core.split_sentences(line) == [
        "J. D. Doe joined the St. Paul club in the U.S. in 1950.",
        "He wore No. 7 vs. Smalltown.", '"Fine."', "Then he left."]


def test_sections_and_prose():
    page = "Born: May 1, 1900, U.S.\nHe was born in a small town long ago.\n== Career ==\n=== 1920 ===\n- one."
    assert [section for section, _ in core.sections(page)] == ["lead", "lead", "Career > 1920"]
    assert [core.is_prose(line) for _, line in core.sections(page)] == [False, True, False]


def test_career_lines_keep_years_with_the_team():
    page = "Career history\nWashington Redskins / Football Team (2019–2020)\n== Career =="
    assert core.career_lines(page)[1] == "Washington Redskins (2019–2020)"


def test_only_nfl_career_text_is_used():
    data = core.Data()
    assert text.nfl_scope(data, "Professional career", "He kicked three field goals for the Chicago Bears.")
    assert not text.nfl_scope(data, "lead", "He scored 20 goals in soccer before joining the NFL.")
    assert not text.nfl_scope(data, "College career", "He was drafted in the NFL draft.")
    assert not text.nfl_scope(data, "Biography", "He played in the College All-Stars game against the Chicago Bears.")
    assert not text.nfl_scope(data, "lead", "He was inducted into a local Sports Hall of Fame.")


def test_team_names_follow_the_season():
    if not (core.ROOT / "data" / "raw" / "wikipedia" / "pages").exists():
        pytest.skip("needs the gitignored Wikipedia pages, absent in a clean clone")
    data = core.Data()
    assert text.season_names(data, "Drafted by the Washington Commanders.", 2013) == "Drafted by the Washington Redskins."
    assert text.season_names(data, "He joined the Titans.", 2013) == "He joined the Titans."
    assert text.season_names(data, "Signed by the Los Angeles Chargers.", 2012) == "Signed by the San Diego Chargers."


def test_values_and_copy_checks():
    assert core.has_value("he had 1,500 yards in 1950.", "1,500")
    assert not core.has_value("he had 1,500 yards.", "500")
    assert core.shares_run("a b c d e f g h", "x a b c d e f g h")
    assert not core.shares_run("a b c d e f g x", "a b c d e f g h")


def test_number_swaps_keep_the_form():
    assert all(new.endswith("-time") for new, _ in text.number_swaps("three-time", "number"))
    assert all(new.startswith("May 11, ") for new, _ in text.number_swaps("May 11, 2012", "year"))
    assert all(new.endswith(" round") and new != "third round" for new, _ in text.number_swaps("third round", "round"))
    assert not text.number_swaps("Pro Bowl", "number")


def test_numbers_in_fills_ranges():
    assert {2004, 2005, 2006, 1986, 3} <= text.numbers_in(["3× selection (2004–2006)", "1,986 and 1986–90"])


# --- Stage 3 close-out (D12) --------------------------------------------------

def test_script_claims_only_in_holdout(claims):
    holdout = core.read_jsonl(core.EVALS / "script_holdout.jsonl")
    if not holdout:
        pytest.skip("holdout not written")
    for split in ("train", "dev"):
        assert not [c["claim_id"] for c in claims[split] if c["source_type"] == "script"], split
    # test v2 (D14) has no script claims either
    assert not [c["claim_id"] for c in claims["test"] if c["source_type"] == "script"]
    assert sum(c["label_method"] == "claude_proposed" for c in holdout) == 40


def test_recalls_per_label():
    gold = ["supported", "supported", "contradicted", "not_found"]
    predicted = ["supported", "not_found", "supported", "not_found"]
    assert run.recalls(gold, predicted) == {"supported": 0.5, "contradicted": 0.0, "not_found": 1.0}
    assert run.recalls(["supported"], ["supported"])["not_found"] == ""


def test_precision_per_label():
    gold = ["supported", "supported", "contradicted", "not_found"]
    predicted = ["supported", "not_found", "supported", "not_found"]
    assert run.precisions(gold, predicted) == {"supported": 0.5, "contradicted": "", "not_found": 0.5}


def test_metric_rows_precision_columns():
    rows = [{"gold": g, "predicted": p, "source_type": "text", "claim_season": 2000, "fame_tier": "high",
             "era": "2000-2014", "mutation_type": "none"}
            for g, p in [("supported", "not_found"), ("not_found", "not_found"), ("contradicted", "contradicted")]]
    table = {(line[1], line[2]): dict(zip(run.METRIC_COLUMNS, line)) for line in run.metric_rows("m", rows)}
    assert all(len(line) == len(run.METRIC_COLUMNS) for line in run.metric_rows("m", rows))
    assert table["overall", "all"]["precision_not_found"] == 0.5
    assert table["overall", "all"]["precision_supported"] == ""
    assert table["label", "not_found"]["precision_not_found"] == 0.5  # over every row, not the label's own
    assert table["label", "not_found"]["precision_contradicted"] == ""
    scores = run.leaderboard_scores(run.metric_rows("m", rows)[0])
    assert (scores["precision_contradicted"], scores["recall_supported"], scores["accuracy"]) == (1.0, 0.0, 0.6667)


def test_pre_1999_claims_are_not_all_not_found(claims):
    for split in ("train", "dev"):
        old = [c for c in claims[split] if c["source_type"] in ("stat", "not_found") and (c["claim_season"] or 9999) < 1999]
        labels = {c["label"] for c in old}
        assert labels == set(core.LABELS), (split, labels)


def test_joseph_label_method_only_for_his_real_labels():
    real = {r["claim_id"] for r in core.read_csv(core.EVALS / "joseph_labels_only.csv")}
    stray = [c["claim_id"] for split in ("train", "dev", "script_holdout")
             for c in core.read_jsonl(core.EVALS / f"{split}.jsonl")
             if c["label_method"] == "joseph" and c["claim_id"] not in real]
    assert not stray, stray


def test_joseph_label_method_only_for_his_real_labels():
    real = {r["claim_id"] for r in core.read_csv(core.EVALS / "joseph_labels_only.csv")}
    stray = [c["claim_id"] for split in ("train", "dev", "script_holdout")
             for c in core.read_jsonl(core.EVALS / f"{split}.jsonl")
             if c["label_method"] == "joseph" and c["claim_id"] not in real]
    assert not stray, stray
