"""Hand-made cases for evidence rule v2. Names and text are invented; nothing reads the corpus."""

from src.harness import evidence

TITLES = {7: "Zed Quarry", 8: "Other Page"}


def make_chunk(body, page_id=7, section=0, window=0, prefix="Zed Quarry > lead: "):
    return {"chunk_id": f"{page_id}-{section}-{window}", "text": prefix + body,
            "metadata": {"page_id": page_id, "chunk_id": f"{page_id}-{section}-{window}", "prefix_len": len(prefix)}}


def facts_for(text, label, gold_text, mutation="none", ref="sentence", page_id=7):
    claim = {"text": text, "label": label, "mutation_type": mutation, "gold_evidence": [{"type": ref}]}
    return evidence.build_facts(claim, [(page_id, gold_text)], TITLES)


def ok(chunk, facts, prev=None, nxt=None):
    return evidence.supports(chunk, facts, prev, nxt)[0]


# --- numbers ---------------------------------------------------------------

def test_numbers_digits_words_commas_ordinals():
    assert evidence.numbers("He ran for 1,097 yards") == {"1097"}
    assert evidence.numbers("a four-year letterman") == {"4"}
    assert evidence.numbers("10th round, 260th overall pick") == {"10", "260"}
    assert evidence.numbers("the tenth round") == {"10"}
    assert evidence.numbers("13.8 yards, 1975-1978") == {"13.8", "1975", "1978"}
    assert evidence.numbers("the first one") == set()


def test_surname_skips_suffix_and_non_people():
    assert evidence.surname_of("Jim Roe Jr.") == "Roe"
    assert evidence.surname_of("Gerald Jackson (American football)") == "Jackson"
    assert evidence.surname_of("1960 Philadelphia Eagles season") is None


# --- gold and fact support -------------------------------------------------

def test_gold_text_counts():
    f = facts_for("Zed caught 7 passes in 1990.", "supported", "Zed caught 7 passes in 1990.")
    assert evidence.supports(make_chunk("Zed caught 7 passes in 1990."), f) == (True, "gold")


def test_stat_row_with_year_and_value():
    f = facts_for("Zed caught 63 passes for 869 yards in 2003.", "supported", "Overall, Zed caught 63 passes.")
    row = make_chunk("Year | Team | Rec | Yds\n2002 | OAK | 92 | 1,211\n2003 | OAK | 63 | 869 | 13.8")
    assert ok(row, f)


def test_stat_row_of_the_wrong_season_fails():
    f = facts_for("Zed caught 63 passes in 2003.", "supported", "Overall, Zed caught 63 passes.")
    row = make_chunk("Year | Team | Rec\n2002 | OAK | 63\n2003 | OAK | 41")
    assert not ok(row, f)


def test_word_number_four_matches_digit_and_prose():
    f = facts_for("Four times between 1973 and 1976, Zed made the Pro Bowl.", "supported",
                  "Zed was a Pro Bowl selection four times (1973-1976).")
    assert ok(make_chunk("Awards: 4× Pro Bowl (1973-1976)"), f)
    assert not ok(make_chunk("Awards: 2× Pro Bowl (1975-1976)"), f)


def test_draft_round_and_pick_in_infobox():
    f = facts_for("In the tenth round of the 1979 NFL draft Zed went 260th.", "supported",
                  "Zed was picked in the tenth round, with the 260th overall, of the 1979 NFL draft.")
    assert ok(make_chunk("NFL draft: 1979: 10th round, 260th overall pick\nCareer history"), f)
    assert not ok(make_chunk("NFL draft: 1980: 3rd round, 61st overall pick"), f)


def test_prose_sentences_next_to_each_other_count_together():
    f = facts_for("Zed kicked a 63-yard goal in 1967 that stood 43 years.", "contradicted",
                  "In 1970, Zed made a 63-yard field goal that stood for 43 years.", mutation="year")
    chunk = make_chunk("Zed kicked a 63-yard goal on November 8, 1970. Fans cheered. The mark held for 43 years.")
    assert ok(chunk, f)


def test_contradicted_infobox_year_one_off_counts_but_mutated_year_does_not():
    f = facts_for("Zed was invited to the 2009 Pro Bowl.", "contradicted", "He was invited to the 2011 Pro Bowl.",
                  mutation="year")
    assert ok(make_chunk("Awards and highlights\nSecond-team All-Pro (2010) Pro Bowl (2010)"), f)
    assert not ok(make_chunk("Awards and highlights\nPro Bowl (2009)"), f)
    assert not ok(make_chunk("Awards and highlights\nPro Bowl (2005)"), f)


def test_contradicted_number_needs_a_gold_number_next_to_unmutated_one():
    f = facts_for("Over 14 years Zed had 95 sacks.", "contradicted", "During those 14 years Zed had 111 sacks.",
                  mutation="number")
    assert ok(make_chunk("Zed played 14 years and recorded 111 sacks."), f)
    assert not ok(make_chunk("Zed played 14 years and was a captain."), f)


def test_contradicted_stat_row_needs_two_row_values():
    f = facts_for("Zed caught 8 touchdown passes in 1996.", "contradicted", "1996 | SF | 16 | 10 | 35 | 520 | 14.9 | 46 | 4",
                  mutation="year", ref="page_row")
    assert ok(make_chunk("He finished the 1996 season with 35 receptions for 520 yards and four touchdowns."), f)
    assert not ok(make_chunk("He played 16 games in 1996."), f)


def test_team_mutation_needs_the_true_team_with_the_surname():
    f = facts_for("Zed Quarry was picked by the Chicago Bears in the 1960 expansion draft.", "contradicted",
                  "In 1960, Quarry was selected by the Dallas Cowboys in the expansion draft.", mutation="team")
    other_page = make_chunk("In 1960 the club held an expansion draft. It lost Zed Quarry to Dallas.",
                            page_id=8, prefix="1960 Eagles season > Off season: ")
    assert ok(other_page, f)
    assert not ok(make_chunk("In 1960 the club held an expansion draft. It lost Zed Quarry to Chicago."), f)
    assert not ok(make_chunk("In 1960 the club lost a lineman to Dallas.", page_id=8,
                             prefix="1960 Eagles season > Off season: "), f)


def test_year_only_claim_needs_the_proper_noun_anchors():
    f = facts_for("The Pro Football Hall of Fame inducted Zed Quarry in 2001.", "supported",
                  "In 2001, Quarry was enshrined in the Pro Football Hall of Fame.")
    assert ok(make_chunk("He was inducted to the Pro Football Hall of Fame in 2001."), f)
    assert not ok(make_chunk("He retired in 2001 and joined a bank."), f)


def test_other_page_without_the_surname_never_counts():
    f = facts_for("Zed caught 7 passes in 1990.", "supported", "Zed caught 7 passes in 1990 for 3 scores.")
    assert not ok(make_chunk("1990 | LAR | 7 | 90", page_id=8, prefix="Other Page > stats: "), f)
    assert ok(make_chunk("Zed Quarry had 7 catches in 1990.", page_id=8, prefix="Other Page > stats: "), f)


def test_gold_sentence_across_chunk_edge():
    gold = "Zed made the Pro Bowl in 1976 and later retired to coach."
    f = facts_for("Zed made the Pro Bowl in 1976.", "supported", gold)
    first = make_chunk("He played well. Zed made the Pro Bowl in 1976 and later retired to", window=0)
    second = make_chunk("in 1976 and later retired to coach. He died in 2001.", window=1)
    assert evidence.supports(first, f, None, second)[0]
    # the second chunk holds the year but not the anchors, so only the edge rule can count it
    assert evidence.supports(second, f, first, None) == (True, "boundary")
    assert not evidence.supports(second, f, None, None)[0]


def test_neighbors_stay_inside_the_section():
    chunks = [make_chunk("a", section=0, window=0), make_chunk("b", section=0, window=1),
              make_chunk("c", section=1, window=0)]
    lookup = lambda page: chunks
    assert evidence.neighbors(chunks[1], lookup) == (chunks[0], None)
    assert evidence.neighbors(chunks[2], lookup) == (None, None)
