"""Tests for the v2 name matcher and its use in hybrid_page. Made-up pages."""

import pytest

from src.rag import hybrid, names
from tests.test_rag_retrieval import DOCS, FakeDense, toy_index


def player(page_id, title, position, infobox, body="", group=None, fame=None):
    lines = [f"Position: {position}", "Career history", infobox, body or f"{title} is an American football player."]
    return {"page_id": page_id, "title": title, "article_type": "player", "position": group or position,
            "fame_tier": fame, "text": "\n".join(lines)}


PAGES = [
    player(1, "Marvin Harrison", "Wide receiver", "Indianapolis Colts (1996-2008)", group="WR"),
    player(2, "Marvin Harrison Jr.", "Wide receiver", "Arizona Cardinals (2024-2026) Houston Texans (2026-present)",
           'Marvin Harrison Jr. (born 2002), nicknamed "Maserati Marv", is an American football player.', "WR"),
    player(3, "Josh Allen (quarterback)", "Quarterback", "Buffalo Bills (2018-present)", group="QB"),
    player(4, "Josh Allen (linebacker)", "Linebacker", "Jacksonville Jaguars (2019-present)", group="LB"),
    player(5, "J. P. Losman", "Quarterback", "Buffalo Bills (2004-2009)", group="QB"),
    player(6, "Derrick Henry", "Running back", "Tennessee Titans (2016-2023) Baltimore Ravens (2024-present)",
           'Derrick Henry, nicknamed "King Henry", is an American football running back.', "RB"),
    player(7, "Dave Henry", "Running back", "Dallas Cowboys (1985-1989)", group="RB"),
    player(8, "Pat Smith", "Quarterback", "Dallas Cowboys (1990-1995)", group="QB"),
    player(9, "Lee Smith", "Linebacker", "Chicago Bears (1990-1995)", group="LB"),
    player(10, "Ray Smith", "Quarterback", "Chicago Bears (1999-2003)", group="QB"),
    player(11, "Bob Hayes", "Wide receiver", "Dallas Cowboys (1965-1974)",
           'Bob Hayes, nicknamed "Bullet Bob", is an American football wide receiver.', "WR"),
    player(12, "Larry Csonka", "Running back", "Miami Dolphins (1968-1974)",
           'Larry Csonka, nicknamed "Zonk", is an American football running back.', "RB"),
    player(13, "Christopher Westerhouse", "Tight end", "Seattle Seahawks (2010-2015)", group="TE"),
    player(14, "Christopher Westerholm", "Tight end", "Seattle Seahawks (2011-2016)", group="TE"),
    player(16, "Ed Miller", "Quarterback", "Miami Dolphins (1990-1995)", group="QB"),
    player(17, "Cy Miller", "Quarterback", "Seattle Seahawks (1990-1995)", group="QB"),
    player(15, "Bernard Quimbleton", "Kicker", "Miami Dolphins (2001-2003)", group="ST"),
    {"page_id": 20, "title": "2007 Dallas Cowboys season", "article_type": "team_season", "text": "x"},
    {"page_id": 21, "title": "2007 NFL season", "article_type": "season", "text": "x"},
    {"page_id": 22, "title": "Dallas Cowboys", "article_type": "franchise", "text": "x"},
]
ACTIVE = {2, 3, 6}
V1_IDS = {1, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22}


@pytest.fixture(scope="module")
def matcher():
    return names.NameMatcher(PAGES, active_ids=ACTIVE, v1_ids=V1_IDS)


def rules(matcher, text):
    return {e["page_id"]: e["rule"] for e in matcher.explain(text)}


def test_alias_types():
    by_title = {p["title"]: names.alias_table(p) for p in PAGES}
    assert by_title["Marvin Harrison Jr."] == {("marvin", "harrison", "jr"): "full_title",
                                              ("marvin", "harrison"): "suffix_variant"}
    assert by_title["Josh Allen (quarterback)"][("josh", "allen")] == "no_disambiguator"
    assert by_title["Josh Allen (quarterback)"][("josh", "allen", "quarterback")] == "full_title"
    assert by_title["J. P. Losman"] == {("j", "p", "losman"): "full_title", ("jp", "losman"): "initials"}
    assert by_title["2007 Dallas Cowboys season"][("2007", "dallas", "cowboys")] == "season_alias"
    assert ("2007", "nfl") not in by_title["2007 NFL season"]


def test_nickname_extraction_and_aliases(matcher):
    assert names.nicknames(PAGES[1]["text"]) == ["Maserati Marv"]
    assert names.nicknames("Nickname: \"Footsie\"\nX is a player.") == ["Footsie"]
    assert names.nicknames(PAGES[5]["text"]) == ["King Henry"]
    assert rules(matcher, "Bullet Bob caught it") == {11: "nickname"}
    assert rules(matcher, "Bullet Bob Hayes caught it") == {11: "nickname"}
    assert rules(matcher, "Zonk ran it") == {12: "nickname"}
    assert matcher.match("zonk ran it") == []  # a single-word nickname needs a capital letter
    assert rules(matcher, "Maserati Marv Harrison caught it") == {2: "nickname"}


def test_single_word_nickname_is_dropped_when_it_is_a_last_name_or_ordinary_word():
    pages = [player(1, "Sam Rocket", "Kicker", "Miami Dolphins (2001-2003)",
                    'Sam Rocket, nicknamed "Thunder", is an American football kicker.', "ST"),
             player(2, "Tom Thunder", "Kicker", "Miami Dolphins (2001-2003)", group="ST"),
             player(3, "Al Jones", "Kicker", "Miami Dolphins (2001-2003)",
                    'Al Jones, nicknamed "King", is an American football kicker.', "ST")]
    built = names.NameMatcher(pages)
    assert built.nick1 == {}


def test_suffix_variants_keep_the_father_apart(matcher):
    assert matcher.match("Marvin Harrison Jr. caught it") == [2]
    assert rules(matcher, "Marvin Harrison caught it") == {1: "full_title"}  # same name, same fame: the v1 page wins
    assert matcher.match("Marvin Harrison caught it in 2025") == [2]  # the season fits only the son


def test_initials_and_ambiguous_full_name_keeps_both(matcher):
    assert matcher.match("J.P. Losman threw") == matcher.match("J. P. Losman threw") == [5]
    assert rules(matcher, "J.P. Losman threw") == {5: "initials"}
    assert matcher.match("Josh Allen threw") == [3]
    assert matcher.match("Josh Allen (quarterback) threw") == [3]


def test_season_alias_never_matches_the_league(matcher):
    assert rules(matcher, "The 2007 Dallas Cowboys won.") == {20: "season_alias"}
    assert matcher.match("In 2007 NFL play") == []
    assert rules(matcher, "The Dallas Cowboys won") == {22: "full_title"}


def test_the_player_returns_nothing(matcher):
    assert matcher.match("The player ran for 100 yards.") == []
    assert matcher.explain("He was the best.") == []


def test_unique_active_last_name_matches(matcher):
    assert rules(matcher, "Henry ran for 100 yards") == {6: "last_name_unique_active"}
    assert matcher.match("henry ran for 100 yards") == []  # lowercase is not a name


def test_active_last_name_is_vetoed_by_a_contradicting_season_or_team(matcher):
    assert matcher.match("Henry ran for 100 yards in 2024") == [6]
    assert matcher.match("Henry ran for 100 yards in 1987") == [7]  # veto, then narrowed to the 1980s player
    assert matcher.match("Henry ran for 100 yards for the Dallas Cowboys") == [7, 22]
    assert matcher.match("Henry ran for 100 yards for the Chicago Bears") == []


def test_ambiguous_last_name_without_a_cue_matches_nothing(matcher):
    assert matcher.match("Smith threw for 300 yards") == []
    assert matcher.match("Allen threw for 300 yards") == [3]  # two Allens, but only one is active


def test_narrowing_by_team_position_and_season(matcher):
    assert rules(matcher, "Smith of the Dallas Cowboys threw")[8] == "last_name_narrowed:team"
    assert rules(matcher, "Linebacker Smith had 4 sacks") == {9: "last_name_narrowed:pos"}
    assert rules(matcher, "Smith threw 20 touchdowns in 2001") == {10: "last_name_narrowed:season"}
    assert rules(matcher, "QB Smith played for the Chicago Bears in 2001")[10] == "last_name_narrowed:team+pos+season"
    assert 9 not in matcher.match("Smith played for the Chicago Bears")  # two Bears players survive the team cue
    assert matcher.match("Smith played in 1992") == []  # three of them overlap the season or none do


def test_city_alone_is_a_cue_only_when_unambiguous(matcher):
    assert matcher.match("Miller of Miami threw") == [16]
    assert matcher.match("Miller of Seattle threw") == [17]
    assert matcher.match("Miller of Dallas threw") == []  # Cowboys and Texans both name Dallas


def test_fuzzy_accepts_a_typo_of_a_long_name(matcher):
    assert rules(matcher, "Bernard Quimbelton kicked a field goal") == {15: "fuzzy:94"}
    assert matcher.match("bernard quimbelton kicked") == []  # first word must be capitalized


def test_fuzzy_rejects_a_thin_margin_and_a_different_first_letter(matcher):
    assert matcher.match("Christopher Westerhome caught it") == []  # two pages within 6 points of each other
    assert matcher.match("Xernard Quimbleton kicked") == []
    assert matcher.match("Bernie Quimbleton kicked") == []  # below the score threshold


def test_fuzzy_needs_the_minimum_length():
    pages = [player(1, "Al Bo", "Kicker", "Miami Dolphins (2001-2003)", group="ST")]
    assert names.NameMatcher(pages).match("Al Bp kicked") == []


def test_consumed_words_are_not_matched_again(matcher):
    assert matcher.match("Marvin Harrison Jr. and Harrison") == [2]
    assert [e["page_id"] for e in matcher.explain("Derrick Henry ran. Henry won.")] == [6, 6]


def test_explain_reports_rule_alias_and_span(matcher):
    text = "Then Derrick Henry ran"
    (entry,) = matcher.explain(text)
    assert entry["page_id"] == 6 and entry["rule"] == "full_title" and entry["alias"] == "derrick henry"
    assert text[slice(*entry["span"])] == "Derrick Henry"


def test_profiles_parse_teams_years_and_position():
    profiles = names.build_profiles(PAGES)
    assert profiles[6]["teams"]["Tennessee Titans"] == set(range(2016, 2024))
    assert profiles[6]["years"] == set(range(2016, 2027))
    assert profiles[6]["pos"] == "RB" and profiles[6]["last"] == "henry"
    assert profiles[2]["last"] == "harrison"
    assert 20 not in profiles


def test_missing_profile_data_is_not_a_veto():
    pages = [player(1, "Ann Unknown", "Kicker", "No team listed", group="ST")]
    built = names.NameMatcher(pages, active_ids={1})
    assert built.match("Unknown kicked in 1999 for the Dallas Cowboys") == [1]


class GoldGuardedClaim(dict):
    """A claim object whose gold fields blow up when touched."""

    def __getitem__(self, key):
        raise AssertionError(f"read {key}")

    get = keys = items = values = __iter__ = __contains__ = __getitem__


@pytest.mark.parametrize("arm", hybrid.ARMS)
def test_claim_objects_are_rejected_before_any_field_is_read(arm, matcher):
    claim = GoldGuardedClaim(text="Derrick Henry", gold_evidence=[1], page_ids=[6])
    retriever = hybrid.Retriever(FakeDense(), toy_index(), matcher)
    with pytest.raises(TypeError):
        retriever.run(arm, [claim])
    with pytest.raises(TypeError):
        matcher.match(claim)
    with pytest.raises(TypeError):
        matcher.explain(claim)


def test_hybrid_page_records_match_rules_for_the_names_matcher_only():
    pages = [{"page_id": 1, "title": "Sam Example", "article_type": "player", "position": "RB",
              "text": "Position: Running back"}]
    new = hybrid.Retriever(FakeDense(), toy_index(), names.NameMatcher(pages)).hybrid_page("Sam Example ran")
    assert new["matched_page_ids"] == [1] and new["match_rules"] == {"1": "full_title"}
    v1 = hybrid.Retriever(FakeDense(), toy_index(), hybrid.TitleMatcher(pages)).hybrid_page("Sam Example ran")
    assert "match_rules" not in v1 and v1["matched_page_ids"] == [1]
    assert sorted(new["ranked"]) == sorted(DOCS)


def test_arm_config_records_the_matcher_version():
    assert hybrid.arm_config("hybrid_page")["matcher_version"] == names.MATCHER_VERSION == "3"
    assert hybrid.arm_config("hybrid_page", matcher="v1")["matcher_version"] == hybrid.MATCHER_VERSION == "1"
    assert hybrid.arm_config("hybrid_rerank")["base"]["matcher_version"] == "3"
    assert hybrid.arm_config("hybrid_rerank", matcher="v1")["base"]["matcher_version"] == "1"
    assert hybrid.runs.config_hash(**hybrid.arm_config("hybrid_page")) != hybrid.runs.config_hash(
        **hybrid.arm_config("hybrid_page", matcher="v1"))
    assert "matcher_version" not in hybrid.arm_config("hybrid")


def test_active_page_ids_reads_resolved_rows_for_loaded_pages(tmp_path):
    path = tmp_path / "resolution.csv"
    path.write_text("gsis_id,name,position,team,status,page_id,rule_or_reason\n"
                    "a,A,QB,X,resolved,1,r\nb,B,QB,X,resolved_v1,2,r\nc,C,QB,X,unresolved,,none\n"
                    "d,D,QB,X,resolved,99,r\ne,E,QB,X,ambiguous,3,r\n", encoding="utf-8")
    pages = [{"page_id": i} for i in (1, 2, 3)]
    assert hybrid.active_page_ids(pages, path) == {1, 2}
    assert hybrid.active_page_ids(pages, tmp_path / "missing.csv") == set()


def test_v1_title_matcher_is_unchanged():
    titles = ["John Smith (American football)", "John Smith Jr.", "J. P. Losman", "Robert R. Thomas",
              "2007 Dallas Cowboys season", "2007 NFL season", "Dallas Cowboys", "All-Pro", "José Cortez"]
    old = hybrid.TitleMatcher([{"page_id": i, "title": t} for i, t in enumerate(titles)])
    assert old.match("John Smith's catch") == [0, 1]
    assert old.match("The 2007 Dallas Cowboys won.") == [4]
    assert old.match("In 2007 NFL play he was All-Pro") == []
    assert old.match("Smith scored") == []
    assert hybrid.MATCHER_VERSION == "1"


def test_quoted_given_name_is_not_a_standalone_nickname_and_initials_skip_fuzzy():
    pages = [{"page_id": 1, "title": "Randy Walker (punter)", "article_type": "player", "era": "1980-1999",
              "position": "ST", "text": 'Position: Punter\nRandall "Randy" Walker is a punter.'},
             {"page_id": 2, "title": "Tra Thomas", "article_type": "player", "era": "2000-2014",
              "position": "OL", "text": "Position: Offensive tackle\nTra Thomas is a tackle."}]
    matcher = names.NameMatcher(pages)
    assert matcher.match("Randy Rasmusse caught a pass") == []
    assert matcher.match("T. Thomas blocked well") == []


def test_homonyms_resolve_by_context_then_fame_then_v1_then_none():
    pages = [player(1, "Sam Lee (wide receiver)", "Wide receiver", "Dallas Cowboys (2010-2015)", group="WR", fame="low"),
             player(2, "Sam Lee (linebacker)", "Linebacker", "Chicago Bears (2012-2016)", group="LB", fame="high"),
             player(3, "Tim Poe (a)", "Kicker", "Miami Dolphins (2001-2003)", group="ST", fame="mid"),
             player(4, "Tim Poe (b)", "Kicker", "Miami Dolphins (2001-2003)", group="ST", fame="mid")]
    built = names.NameMatcher(pages, v1_ids={1})
    assert built.match("Sam Lee caught it") == [2]  # fame
    assert built.match("Wide receiver Sam Lee caught it") == [1]  # position beats fame
    assert built.match("Sam Lee played for the Dallas Cowboys") == [1]  # team beats fame
    assert built.match("Sam Lee played in 2010") == [1] and built.match("Sam Lee played in 2016") == [2]
    assert built.match("Tim Poe kicked") == []  # a true tie
    assert names.NameMatcher(pages, v1_ids={3}).match("Tim Poe kicked") == [3]  # the v1 page breaks it


def test_fuzzy_treats_same_name_pages_as_one_group_for_the_margin():
    pages = [player(1, "Justin Jefferson", "Wide receiver", "Minnesota Vikings (2020-present)", group="WR", fame="high"),
             player(2, "Justin Jefferson", "Linebacker", "Seattle Seahawks (2024-present)", group="LB", fame="low"),
             player(3, "Justin Jenkins", "Kicker", "Miami Dolphins (2001-2003)", group="ST")]
    built = names.NameMatcher(pages)
    assert rules(built, "Justin Jeffersen caught 9 passes") == {1: "fuzzy:93"}
    assert built.match("Linebacker Justin Jeffersen had 4 sacks") == [2]


def test_last_name_stoplist_blocks_common_words():
    pages = [player(1, "John Hall", "Wide receiver", "Dallas Cowboys (2020-present)", group="WR"),
             player(2, "Eli Rice", "Wide receiver", "Dallas Cowboys (2020-present)", group="WR")]
    built = names.NameMatcher(pages, active_ids={1, 2})
    assert built.match("He reached the Pro Football Hall of Fame in 2020") == []
    assert built.match("Rice caught it in 2021") == []
    assert built.match("John Hall caught it") == [1]  # a first name makes it a name
    assert names.NameMatcher([player(3, "Al Cruz", "Kicker", "Miami Dolphins (2020-present)", group="ST")],
                             active_ids={3}).match("Cruz kicked it") == [3]


def test_team_only_detection_is_not_boosted_and_a_player_is():
    pages = [{"page_id": 1, "title": "Sam Example", "article_type": "player", "position": "RB",
              "text": "Position: Running back"},
             {"page_id": 2, "title": "Dallas Cowboys", "article_type": "franchise", "text": "x"}]
    retriever = hybrid.Retriever(FakeDense(), toy_index(), names.NameMatcher(pages))
    plain = retriever.hybrid("The Dallas Cowboys won")
    team = retriever.hybrid_page("The Dallas Cowboys won")
    assert team["matched_page_ids"] == [2] and team["boosted_page_ids"] == []
    assert team["ranked"] == plain["ranked"]
    both = retriever.hybrid_page("Sam Example ran for the Dallas Cowboys")
    assert both["matched_page_ids"] == [1, 2] and both["boosted_page_ids"] == [1]
