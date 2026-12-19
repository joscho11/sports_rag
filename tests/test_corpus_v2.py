"""No network. The Wikipedia client is a fake and every page is made up."""

import json

import pytest

from src.corpus import manifest, wikipedia, wikipedia_v2

PLAYER_HTML = """<div class="mw-parser-output"><table class="infobox">
<tr><th colspan="2">Pat Example</th></tr><tr><th>Position:</th><td>Wide receiver</td></tr>
<tr><td colspan="2">Chicago Bears (2024-present)</td></tr></table><p>Pat Example plays football.</p></div>"""
CFL_HTML = "<div><table class='infobox'><tr><th>Name</th><td>x</td></tr></table><p>A baker.</p></div>"
FOOTBALL = ["American football wide receivers", "Chicago Bears players", "2001 births"]


class FakeClient:
    """pages: title -> (page_id, categories, disambiguation). html: page_id -> html."""

    def __init__(self, pages, html=None, views=None, search=None):
        self.pages, self.html, self.view_map, self.search_map = pages, html or {}, views or {}, search or {}
        self.parsed, self.queried = [], []

    def query_all(self, **params):
        if "list" in params:
            yield {"search": [{"title": t} for t in self.search_map.get(params["srsearch"], [])]}
            return
        found = []
        for title in params["titles"].split("|"):
            self.queried.append(title)
            if title in self.pages:
                page_id, cats, disambig = self.pages[title]
                found.append({"pageid": page_id, "title": title, "pageprops": {"disambiguation": ""} if disambig else {},
                              "categories": [{"title": f"Category:{c}"} for c in cats]})
            else:
                found.append({"title": title, "missing": True})
        yield {"pages": found}

    def parse(self, title):
        self.parsed.append(title)
        if title not in self.pages:
            return None
        page_id = self.pages[title][0]
        return {"page_id": page_id, "title": title, "revision_id": page_id * 10, "html": self.html[page_id],
                "pulled_at": "2026-12-16T00:00:00+00:00", "categories": []}

    def pageviews(self, title, start, end):
        return self.view_map.get(title)


def player(**extra):
    return {"key": "00-1", "name": "Pat Example", "position": "WR", "team": "CHI", "birth_year": 2001,
            "years": {2025}, **extra}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_CONTACT", "unit-test-contact")
    v1 = tmp_path / "v1"
    (v1 / "pages").mkdir(parents=True)
    records = {1: ("high", 1000), 2: ("mid", 100), 3: ("low", 10), 4: ("high", 5000)}
    for page_id, (tier, views) in records.items():
        (v1 / "pages" / f"{page_id}.json").write_text(json.dumps(
            {"article_type": "player", "fame_tier": tier, "pageviews_12m": views, "text": f"v1 {page_id}"}))
    (v1 / "complete.json").write_text(json.dumps({"page_ids": [1, 2, 3, 4]}))
    return tmp_path, v1


def build(env, client):
    tmp, v1 = env
    config, config_v2 = wikipedia.load_config(), wikipedia_v2.load_config_v2()
    config_v2["context_pages"], config_v2["team_season_years"] = [], []
    return wikipedia_v2.BuildV2(config, config_v2, tmp / "v2", v1, client)


def test_accepts_right_page_and_rejects_wrong_candidates(env):
    pages = {"Pat Example": (50, FOOTBALL[:2] + ["1990 births"], False),
             "Pat Example (American football)": (51, FOOTBALL, False),
             "Pat Example (wide receiver)": (52, FOOTBALL, True)}
    client = FakeClient(pages, {51: PLAYER_HTML, 52: PLAYER_HTML}, {"Pat Example (American football)": 2000})
    rows = build(env, client).run([player()])
    assert rows[0]["status"] == "resolved" and rows[0]["page_id"] == 51
    assert rows[0]["rule_or_reason"] == "american_football"
    assert client.parsed == ["Pat Example (American football)"]


def test_unresolved_reasons(env):
    client = FakeClient({"Pat Example": (50, FOOTBALL[:2] + ["1990 births"], False)}, {50: PLAYER_HTML})
    assert build(env, client).run([player()])[0]["rule_or_reason"] == "birth_year_mismatch"
    client = FakeClient({"Pat Example": (50, FOOTBALL, True)})
    assert build(env, client).run([player()])[0]["rule_or_reason"] == "disambiguation"
    client = FakeClient({"Pat Example": (50, ["2001 births", "Bakers"], False)})
    assert build(env, client).run([player()])[0]["rule_or_reason"] == "no_football_category"
    client = FakeClient({"Pat Example": (50, FOOTBALL, False)}, {50: CFL_HTML})
    assert build(env, client).run([player()])[0]["rule_or_reason"] == "infobox_not_nfl"
    assert build(env, FakeClient({})).run([player()])[0]["rule_or_reason"] == "no_candidate_page"


def test_search_fallback_finds_page(env):
    client = FakeClient({"Pat Example Sr.": (60, FOOTBALL, False)}, {60: PLAYER_HTML},
                        search={"Pat Example American football": ["Pat Example Sr."]})
    row = build(env, client).run([player()])[0]
    assert (row["status"], row["rule_or_reason"], row["page_id"]) == ("resolved", "search", 60)


def test_birth_year_unknown_skips_birth_check(env):
    client = FakeClient({"Pat Example": (50, FOOTBALL[:2], False)}, {50: PLAYER_HTML})
    assert build(env, client).run([player(birth_year=None)])[0]["status"] == "resolved"


def test_v1_page_is_never_fetched_or_written(env):
    client = FakeClient({"Pat Example": (3, FOOTBALL, False)}, {3: PLAYER_HTML})
    run = build(env, client)
    rows = run.run([player()])
    assert rows[0]["status"] == "resolved_v1" and client.parsed == []
    assert not (run.corpus.pages_dir / "3.json").exists() and 3 not in run.new_ids
    with pytest.raises(AssertionError):
        run.save_player(player(), {"page_id": 3, "title": "x", "html": PLAYER_HTML})


def test_fame_tier_cut_points_and_boundaries(env):
    tmp, v1 = env
    assert wikipedia_v2.fame_cut_points(v1, {1, 2, 3, 4}) == (1000, 100)
    cuts = (1000, 100)
    assert [wikipedia_v2.fame_tier(v, cuts) for v in (1000, 999, 100, 99, 0, None)] == [
        "high", "mid", "mid", "low", "low", "low"]
    pages = {"Pat Example": (50, FOOTBALL, False)}
    for views, tier in ((1500, "high"), (150, "mid"), (None, "low")):
        client = FakeClient(pages, {50: PLAYER_HTML}, {"Pat Example": views})
        run = build((tmp / str(views), v1), client)
        run.run([player()])
        record = json.loads((run.corpus.pages_dir / "50.json").read_text(encoding="utf-8"))
        assert record["fame_tier"] == tier and record["pageviews_12m"] == views
        assert record["era"] == "2015+" and record["position"] == "WR" and record["source_tier"] == 3
        assert record["article_type"] == "player" and record["is_star"] is False


def test_context_pages_added_missing_and_v1_duplicate(env):
    pages = {"2026 NFL season": (70, [], False), "2025 NFL season": (3, [], False)}
    client = FakeClient(pages, {70: "<p>season text</p>", 3: "<p>v1</p>"})
    run = build(env, client)
    run.config_v2["context_pages"] = [{"title": t, "type": "season", "year": 2026}
                                      for t in ("2026 NFL season", "2025 NFL season", "2026 NFL free agency")]
    run.run([])
    assert run.context_log == {"2026 NFL season": "added", "2025 NFL season": "already_in_v1",
                               "2026 NFL free agency": "missing_page"}
    assert run.new_ids == {70}


def test_marker_written_and_resume_skips(env, monkeypatch):
    tmp, v1 = env
    pages = {"Pat Example": (50, FOOTBALL, False)}
    client = FakeClient(pages, {50: PLAYER_HTML}, {"Pat Example": 1500})
    args = ["--data-dir", str(tmp / "v2"), "--v1-dir", str(v1)]
    monkeypatch.setattr(wikipedia_v2, "ROOT", tmp)
    real = wikipedia_v2.load_config_v2()
    monkeypatch.setattr(wikipedia_v2, "load_config_v2",
                        lambda: {**real, "context_pages": [], "team_season_years": []})
    counts = wikipedia_v2.main(args, client=client, names=[player()])
    marker = json.loads((tmp / "v2" / "complete_v2.json").read_text(encoding="utf-8"))
    assert marker["page_ids"] == [50] and marker["fame_cut_points"] == {"high_cut": 1000, "mid_cut": 100}
    assert marker["failures"] == [] and {"as_of", "started_at", "finished_at", "counts"} <= marker.keys()
    assert counts["status"] == {"resolved": 1}
    again = FakeClient(pages, {50: PLAYER_HTML})
    assert wikipedia_v2.main(args, client=again, names=[player()]) is None and again.queried == []
    csv_text = (tmp / "data" / "corpus_v2_resolution.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0] == "gsis_id,name,position,team,status,page_id,rule_or_reason"
    assert "Pat Example" in csv_text and "<p>" not in csv_text


def test_existing_new_page_file_is_not_refetched(env):
    pages = {"Pat Example": (50, FOOTBALL, False)}
    first = build(env, FakeClient(pages, {50: PLAYER_HTML}, {"Pat Example": 1500}))
    first.run([player()])
    path = first.corpus.pages_dir / "50.json"
    before = path.read_bytes()
    second = build(env, FakeClient(pages, {50: PLAYER_HTML}, {"Pat Example": 3}))
    second.run([player()])
    assert path.read_bytes() == before and second.new_ids == {50}


def test_merge_names_dedupes_and_joins_ids():
    roster = [{"season": 2025, "week": 1, "gsis_id": "00-1", "pfr_id": "ExamPa00", "full_name": "Pat Example",
               "position": "WR", "team": "CHI", "birth_date": "2001-05-01"},
              {"season": 2026, "week": 1, "gsis_id": "00-1", "pfr_id": "ExamPa00", "full_name": "Pat Example",
               "position": "WR", "team": "DEN", "birth_date": "2001-05-01"},
              {"season": 2026, "week": 1, "gsis_id": None, "pfr_id": "NoGsPl00", "full_name": "No Gsis",
               "position": "TE", "team": "NYJ", "birth_date": None}]
    picks = [{"season": 2024, "gsis_id": None, "pfr_player_id": "ExamPa00", "pfr_player_name": "Pat Example",
              "position": "WR", "team": "CHI"},
             {"season": 2025, "gsis_id": None, "pfr_player_id": "Draft01", "pfr_player_name": "Dee Draft",
              "position": "QB", "team": "LV"}]
    got = {p["key"]: p for p in wikipedia_v2.merge_names(roster, picks)}
    assert sorted(got) == ["00-1", "pfr:Draft01", "pfr:NoGsPl00"]
    assert got["00-1"]["team"] == "DEN" and got["00-1"]["birth_year"] == 2001 and got["00-1"]["years"] == {2024, 2025, 2026}


def make_wiki_dir(tmp_path, v1_texts, v2_texts):
    wiki = tmp_path / "wiki"
    (wiki / "pages").mkdir(parents=True)
    for page_id, text in {**v1_texts, **v2_texts}.items():
        (wiki / "pages" / f"{page_id}.json").write_text(json.dumps({
            "text": text, "title": f"T{page_id}", "extractor_version": "1", "sport": "nfl", "source": "wikipedia",
            "source_tier": 3, "revision_id": 1, "words": 1, "pulled_at": "x", "article_type": "player",
            "era": "2015+", "position": "WR", "is_star": False, "fame_tier": "low"}))
    (wiki / "complete.json").write_text(json.dumps({"page_ids": sorted(v1_texts), "shortfalls": {}}))
    if v2_texts:
        (wiki / "complete_v2.json").write_text(json.dumps({"page_ids": sorted(v2_texts), "as_of": "2026-12-16"}))
    return wiki


def test_manifest_unions_v2_ids(tmp_path):
    wiki = make_wiki_dir(tmp_path, {5: "alpha", 6: "beta"}, {7: "gamma"})
    entries, titles, dropped, *_ = manifest.wiki_entries(wiki)
    assert sorted(titles) == [5, 6, 7] and dropped == [] and len(entries) == 3


def test_manifest_refuses_to_drop_a_v1_page(tmp_path):
    wiki = make_wiki_dir(tmp_path, {9: "same text"}, {7: "same text"})
    with pytest.raises(SystemExit, match="9"):
        manifest.wiki_entries(wiki)
    wiki = make_wiki_dir(tmp_path / "ok", {5: "same text"}, {7: "same text"})
    assert manifest.wiki_entries(wiki)[2] == [7]


def test_birth_year_off_by_one_is_accepted_and_tagged(env):
    client = FakeClient({"Pat Example": (50, FOOTBALL[:2] + ["2000 births"], False)}, {50: PLAYER_HTML})
    row = build(env, client).run([player()])[0]
    assert row["status"] == "resolved" and "birth_year_off_by_one" in row["rule_or_reason"]


def test_name_compatible_rejects_a_search_hit_for_another_person():
    from src.corpus.wikipedia_v2 import name_compatible
    assert name_compatible("Scott Miller", "Scotty Miller")
    assert name_compatible("Gerad Lichtenhan", "Gerad Christian-Lichtenhan")
    assert not name_compatible("John Williams", "Caleb Williams")
    assert not name_compatible("Cam Robertson", "Chase Hendricks")


def test_add_top_viewed_adds_new_page_skips_v1_and_logs_rejects(env):
    pages = {"Pat Example": (50, FOOTBALL, False), "Old Star": (3, FOOTBALL, False),
             "Some Band": (80, ["Bakers"], False)}
    client = FakeClient(pages, {50: PLAYER_HTML, 3: PLAYER_HTML}, {"Pat Example": 1500})
    run = build(env, client)
    run.cuts = wikipedia_v2.fame_cut_points(run.v1_dir, run.v1_ids)
    log = run.add_top_viewed(["Pat Example", "Old Star", "Some Band", "No Page"])
    assert log == {"Pat Example": "added", "Old Star": "already_in_v1", "Some Band": "no_football_category",
                   "No Page": "no_candidate_page"}
    assert run.new_ids == {50}
    record = json.loads((run.corpus.pages_dir / "50.json").read_text(encoding="utf-8"))
    assert record["fame_tier"] == "high" and record["is_star"] is False


def test_top_viewed_titles_follow_the_configured_count(tmp_path):
    (tmp_path / "top.csv").write_text("rank,title,page_id,views,months_in_top1000\n1,A,1,9,3\n2,B,2,8,3\n3,C,3,7,2\n")
    config = {"must_include_top_viewed": 2, "top_viewed": {"file": "top.csv"}}
    assert wikipedia_v2.top_viewed_titles(config, tmp_path) == ["A", "B"]


def test_top_viewed_player_test_and_month_range():
    from src.corpus import top_viewed

    resolver = wikipedia_v2.Resolver(None, {}, {"New England Patriots players"}, set())
    page = {"disambiguation": False, "categories": {"American football quarterbacks", "1977 births",
                                                   "New England Patriots players"}}
    assert top_viewed.is_nfl_player(page, resolver)
    assert not top_viewed.is_nfl_player({**page, "categories": {"American football quarterbacks"}}, resolver)
    college = {"American football quarterbacks", "1977 births", "Indiana Hoosiers football players"}
    assert not top_viewed.is_nfl_player({**page, "categories": college}, resolver)
    assert not top_viewed.is_nfl_player({**page, "disambiguation": True}, resolver)
    assert top_viewed.month_range("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
