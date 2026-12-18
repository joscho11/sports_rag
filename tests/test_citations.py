"""Hand-made cases for the citation metrics. Text is invented; nothing reads real data."""

from src.harness import citations

GOLD = [(7, "Zed caught 7 passes.")]


def chunk(cid, text, page_id=7):
    return {"chunk_id": cid, "text": text, "metadata": {"page_id": page_id}}


LOOKUP = {
    "7-0-0": chunk("7-0-0", "Zed > lead: Zed caught 7 passes."),
    "7-1-0": chunk("7-1-0", "Zed > career: He retired."),
    "8-0-0": chunk("8-0-0", "Other > lead: Zed caught 7 passes.", page_id=8),
    "9-0-0": chunk("9-0-0", "Nine > lead: Nothing."),
    "9-0-1": chunk("9-0-1", "Nine > lead: More."),
}
SHOWN = ["7-1-0", "7-0-0", "8-0-0", "9-0-0", "9-0-1"]


def record(cited, verdict, label, gold=GOLD, source="text", strict=None):
    found = citations.score_claim(SHOWN, cited, verdict, label, gold, LOOKUP)
    return {**found, "source_type": source, "n_cites_strict": len(cited) if strict is None else strict}


def test_parse_comma_and_none():
    assert citations.parse_cites_tolerant("VERDICT: supported\nCITES: 7-0-0, 7-1-0") == ["7-0-0", "7-1-0"]
    assert citations.parse_cites_tolerant("VERDICT: not_found\nCITES: none") == []
    assert citations.parse_cites_tolerant("no cites line") == []


def test_parse_llama_brackets_and_duplicates():
    reply = "VERDICT: supported\nCITES: [7-0-0] [7-1-0] [7-0-0]"
    assert citations.parse_cites_tolerant(reply) == ["7-0-0", "7-1-0"]
    assert citations.parse_cites_tolerant("CITES: 7-0-0 and 7-1-0") == ["7-0-0", "7-1-0"]


def test_strict_parser_misses_bracket_style():
    from src.rag import pipeline

    found = pipeline.parse_cites("CITES: [7-0-0] [7-1-0]")
    assert len(found) == 1 and found != ["7-0-0", "7-1-0"]


def test_invalid_cite_is_a_miss_and_breaks_claim_validity():
    found = citations.score_claim(SHOWN, ["7-0-0", "99-0-0"], "supported", "supported", GOLD, LOOKUP)
    assert not found["cites_valid"] and found["n_valid_cites"] == 1 and found["n_hit_cites"] == 1
    out = citations.summarize([{**found, "source_type": "text", "n_cites_strict": 1}])
    assert out["validity_claim"] == 0.0 and out["validity_cite"] == 0.5 and out["precision"] == 0.5


def test_precision_is_micro_over_cites_of_eligible_claims():
    rows = [record(["7-0-0", "7-1-0"], "supported", "supported"),  # 1 hit of 2
            record(["7-0-0"], "supported", "supported"),  # 1 of 1
            record(["9-0-0"], "supported", "supported", gold=[])]  # not eligible, ignored
    out = citations.summarize(rows)
    assert out["precision"] == round(2 / 3, 4) and out["n_cites_eligible"] == 3 and out["n_eligible"] == 2


def test_same_text_on_wrong_page_is_not_a_hit():
    assert record(["8-0-0"], "supported", "supported")["n_hit_cites"] == 0


def test_recall_only_counts_claims_whose_gold_was_shown():
    shown_gold = record(["7-0-0"], "supported", "supported")
    missed = record(["7-1-0"], "supported", "supported")
    gold_elsewhere = citations.score_claim(["9-0-0"], ["9-0-0"], "supported", "supported", GOLD, LOOKUP)
    assert not gold_elsewhere["gold_shown"]
    out = citations.summarize([shown_gold, missed, {**gold_elsewhere, "source_type": "text", "n_cites_strict": 1}])
    assert out["n_gold_shown"] == 2 and out["recall"] == 0.5


def test_wrong_verdict_right_chunk():
    row = record(["7-0-0"], "contradicted", "supported")
    assert row["cites_gold"] and not row["correct"]
    out = citations.summarize([row, record(["7-0-0"], "supported", "supported")])
    assert out["right_for_right_reason"] == 0.5 and out["accuracy_eligible"] == 0.5


def test_right_verdict_wrong_chunk_is_not_right_for_right_reason():
    out = citations.summarize([record(["9-0-0"], "supported", "supported")])
    assert out["accuracy_eligible"] == 1.0 and out["right_for_right_reason"] == 0.0


def test_uncited_verdicts_counts_only_supported_and_contradicted():
    rows = [record([], "supported", "supported"), record([], "contradicted", "supported"),
            record([], "not_found", "not_found", gold=[], source="not_found")]
    out = citations.summarize(rows)
    assert out["uncited_verdicts"] == 2 and out["uncited_verdict_share"] == round(2 / 3, 4)
    assert out["validity_claim"] == 1.0 and out["validity_claim_citing"] is None


def test_not_found_with_no_cites_has_no_gold_metrics():
    out = citations.summarize([record([], "not_found", "not_found", gold=[], source="not_found")])
    assert out["precision"] is None and out["recall"] is None and out["right_for_right_reason"] is None
    assert out["accuracy_all"] == 1.0 and out["uncited_verdicts"] == 0


def test_groups_split_by_source_type():
    rows = [record(["7-0-0"], "supported", "supported"), record([], "not_found", "not_found", gold=[], source="not_found")]
    groups = citations.summarize_groups(rows)
    assert set(groups) == {"overall", "source_type:text", "source_type:not_found"}
    assert groups["overall"]["n_claims"] == 2 and groups["source_type:text"]["n_claims"] == 1


def test_strict_and_tolerant_counts_are_both_reported():
    out = citations.summarize([record(["7-0-0", "7-1-0"], "supported", "supported", strict=1)])
    assert out["n_cites"] == 2 and out["n_cites_strict"] == 1


# --- Rule v2 numbers --------------------------------------------------------

def facts_for_zed(text="Zed caught 7 passes in 1990."):
    from src.harness import evidence

    claim = {"text": text, "label": "supported", "mutation_type": "none", "gold_evidence": [{"type": "sentence"}]}
    return evidence.build_facts(claim, GOLD, {7: "Zed Quarry"})


def test_v2_counts_a_chunk_that_states_the_fact_in_other_words(monkeypatch):
    from src.harness import evidence

    monkeypatch.setattr(evidence, "page_chunks", lambda page_id: [])
    lookup = {**LOOKUP, "7-2-0": {"chunk_id": "7-2-0", "text": "Zed Quarry > stats: 1990 | LAR | 7 | 90",
                                   "metadata": {"page_id": 7, "chunk_id": "7-2-0", "prefix_len": 20}}}
    shown = [*SHOWN, "7-2-0"]
    found = citations.score_claim(shown, ["7-2-0"], "supported", "supported", GOLD, lookup, facts_for_zed())
    assert found["n_hit_cites"] == 0 and not found["cites_gold"]
    assert found["n_support_cites"] == 1 and found["cites_support"] and found["support_shown"]
    out = citations.summarize([{**found, "source_type": "text", "n_cites_strict": 1}])
    assert out["precision"] == 0.0 and out["precision_v2"] == 1.0
    assert out["right_for_right_reason"] == 0.0 and out["right_for_right_reason_v2"] == 1.0
    assert out["recall_v2"] == 1.0


def test_v2_fields_are_absent_without_facts_and_v2_never_below_v1(monkeypatch):
    from src.harness import evidence

    monkeypatch.setattr(evidence, "page_chunks", lambda page_id: [])
    found = record(["7-0-0", "9-0-0"], "supported", "supported")
    assert "n_support_cites" not in found and "precision_v2" not in citations.summarize([found])
    with_facts = citations.score_claim(SHOWN, ["7-0-0", "9-0-0"], "supported", "supported", GOLD, LOOKUP, facts_for_zed())
    assert with_facts["n_support_cites"] >= with_facts["n_hit_cites"] == 1
