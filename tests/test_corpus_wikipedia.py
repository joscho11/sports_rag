"""No network. All HTML here is made up."""

import pytest

from src.corpus import wikipedia

HTML = """
<div class="mw-parser-output">
<table class="infobox"><tr><th colspan="2">Pat Example</th></tr>
<tr><th>Position:</th><td>Linebacker</td></tr>
<tr><td colspan="2">Chicago Bears (1975–1977)</td></tr></table>
<p>Intro <a href="/wiki/Thing">text</a>.<sup class="reference">[1]</sup></p>
<div class="mw-heading mw-heading2"><h2>Career</h2></div>
<table class="wikitable"><tr><th>Year</th><th>Team</th><th>Games</th></tr>
<tr><td rowspan="2">1975</td><td>Alpha</td><td>3</td></tr>
<tr><td colspan="2">Beta</td></tr></table>
<h3>Highlights</h3><ul><li>First<ul><li>Nested</li></ul></li></ul>
<div class="mw-heading mw-heading2"><h2>References</h2></div>
<p>Dropped paragraph</p><h3>Dropped subsection</h3><p>Also dropped</p>
<h2>Legacy</h2><p>Kept again</p>
<div class="navbox">Navbox junk</div><span style="display:none">sortjunk</span>
</div>
"""


class FakeResponse:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self.data, self.headers = status, data or {}, headers or {}

    def json(self):
        return self.data


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), 0

    def get(self, url, **kwargs):
        self.calls += 1
        return self.responses.pop(0)


def make_client(tmp_path, monkeypatch, session, sleeps=None):
    monkeypatch.setenv("WIKI_CONTACT", "unit-test-contact")
    record = sleeps.append if sleeps is not None else (lambda seconds: None)
    return wikipedia.Client(tmp_path, session=session, sleep=record)


def test_extractor_keeps_structure_and_drops_references():
    info, text = wikipedia.extract(HTML)
    lines = text.split("\n")
    assert "Position: Linebacker" in info
    assert "Intro text." in lines
    assert "== Career ==" in lines and "=== Highlights ===" in lines
    assert "Year | Team | Games" in lines
    assert "1975 | Alpha | 3" in lines
    assert "1975 | Beta | Beta" in lines
    assert "- First" in lines and "- Nested" in lines
    assert "Kept again" in lines
    for gone in ("[1]", "References", "Dropped", "Also dropped", "Navbox", "sortjunk"):
        assert gone not in text
    assert wikipedia.career_years(info, {"Chicago Bears"}, 2026) == {1975, 1976, 1977}


def test_harvest_reads_roster_groups_and_draft_positions():
    html = """
    <table class="toccolours"><tr><td>
    <b>Quarterbacks</b><ul><li><a href="/wiki/Al_One">Al One</a></li></ul>
    <b>Running backs</b><ul><li><a href="/wiki/Bo_Two">Bo Two</a></li></ul>
    <b>Linebackers</b><ul><li><a href="/wiki/Cy_Three">Cy Three</a></li></ul>
    </td></tr></table>
    <h2>Draft</h2>
    <table class="wikitable"><tr><th>Player</th><th>Position</th></tr>
    <tr><td><a href="/wiki/Di_Four">Di Four</a></td><td>WR</td></tr></table>
    <h2>Schedule</h2><p><a href="/wiki/Some_Stadium">Stadium</a></p>
    """
    assert wikipedia.harvest(html) == {"Al One": "QB", "Bo Two": "RB", "Cy Three": "LB", "Di Four": "WR"}


def test_missing_contact_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_CONTACT", "  ")  # set, so .env does not replace it
    with pytest.raises(RuntimeError, match="WIKI_CONTACT"):
        wikipedia.Client(tmp_path)


def test_cache_hit_makes_no_request(tmp_path, monkeypatch):
    session = FakeSession(FakeResponse(data={"ok": 1}))
    client = make_client(tmp_path, monkeypatch, session)
    first = client.get("https://example.test/api", {"a": 1})
    assert client.get("https://example.test/api", {"a": 1}) == first
    assert session.calls == 1
    stored = b"".join(p.read_bytes() for p in (tmp_path / "cache").iterdir())
    assert b"unit-test-contact" not in wikipedia.gzip.decompress(stored)


def test_retry_honors_retry_after(tmp_path, monkeypatch):
    session = FakeSession(
        FakeResponse(429, headers={"Retry-After": "7"}),
        FakeResponse(data={"error": {"code": "maxlag"}}, headers={"Retry-After": "9"}),
        FakeResponse(data={"ok": 1}),
    )
    sleeps = []
    client = make_client(tmp_path, monkeypatch, session, sleeps)
    assert client.get("https://example.test/api")["data"] == {"ok": 1}
    assert 7 in sleeps and 9 in sleeps and session.calls == 3


def test_missing_page_is_cached_and_failure_is_not(tmp_path, monkeypatch):
    session = FakeSession(FakeResponse(404), *[FakeResponse(503)] * wikipedia.ATTEMPTS)
    client = make_client(tmp_path, monkeypatch, session)
    assert client.get("https://example.test/gone")["status"] == 404
    assert client.get("https://example.test/gone")["status"] == 404
    with pytest.raises(RuntimeError, match="Gave up"):
        client.get("https://example.test/down")
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_sampling_is_deterministic_and_honorees_stay_stars():
    eras = ["old", "new"]
    candidates = {
        f"P{i:03d}": {"era": eras[i % 2], "pos": ("QB", "LB", "DB")[i % 3],
                      "honoree": i < 40, "hof": i < 6}
        for i in range(200)
    }

    def run(order):
        picked = []

        def load(title, is_star, has_room):
            era = candidates[title]["era"]
            if title.endswith("7") or not has_room(era):  # some pages fail the player check
                return None
            picked.append((title, is_star))
            return era

        shuffled = {t: candidates[t] for t in order}
        counts, short = wikipedia.select_players(shuffled, load, eras, 20, 10, seed=1)
        return picked, counts, short

    picked, counts, short = run(sorted(candidates))
    assert run(sorted(candidates, reverse=True))[0] == picked
    assert counts == {"old": 20, "new": 20} and not short["players_by_era"]
    assert sum(is_star for _, is_star in picked) == 10
    assert all(candidates[t]["honoree"] == is_star for t, is_star in picked)
    assert {f"P{i:03d}" for i in range(6)} <= {t for t, _ in picked}
