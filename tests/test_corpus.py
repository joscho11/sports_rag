"""Checks on the frozen corpus and on what is allowed into git."""

import json
import re
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from dotenv import dotenv_values

from src.corpus.manifest import corpus_version, excluded_page_ids, sha256_file

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.json"
NOTEBOOK = ROOT / "notebooks" / "02_corpus.ipynb"
# These list ids and titles by design, so the article text check leaves them out.
TITLE_FILES = {"data/manifest.json", "data/near_duplicate_titles.csv"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@pytest.fixture(scope="module")
def manifest():
    if not MANIFEST.exists() or not (ROOT / "data" / "raw").exists():
        pytest.skip("no manifest or raw data")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pages(manifest):
    return {f["id"]: json.loads((ROOT / f["path"]).read_text(encoding="utf-8"))
            for f in manifest["files"] if f["id"].startswith("wikipedia:")}


@pytest.fixture(scope="module")
def shareable():
    """{relative path: contents} of every file git tracks or could add."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    return {name: (ROOT / name).read_bytes().decode("utf-8", errors="ignore")
            for name in out.split("\0") if name and (ROOT / name).is_file()}


def test_files_match_manifest(manifest):
    bad = [f["id"] for f in manifest["files"]
           if not (ROOT / f["path"]).is_file() or sha256_file(ROOT / f["path"]) != f["sha256"]]
    assert not bad


def test_every_canonical_page_is_listed(manifest):
    marker = ROOT / "data" / "raw" / "wikipedia" / "complete.json"
    if not marker.exists():
        pytest.skip("pull not complete")
    listed = {f["id"] for f in manifest["files"]}
    listed |= {f"wikipedia:{i}" for i in [*manifest["dropped_duplicates"], *excluded_page_ids()]}
    wanted = json.loads(marker.read_text(encoding="utf-8"))["page_ids"]
    assert not [i for i in wanted if f"wikipedia:{i}" not in listed]


def test_excluded_pages_are_not_listed(manifest):
    listed = {f["id"] for f in manifest["files"]}
    assert not [i for i in excluded_page_ids() if f"wikipedia:{i}" in listed]


def test_corpus_version_recomputes(manifest):
    assert corpus_version(manifest["files"], manifest["extractor_version"]) == manifest["corpus_version"]


def test_sport_and_source_tier_everywhere(manifest, pages):
    for item in [*manifest["files"], *pages.values()]:
        assert item.get("sport") and item.get("source_tier") is not None, item.get("id") or item["page_id"]
    for entry in manifest["files"]:
        if entry["id"].startswith("nflverse:"):
            names = pq.read_schema(ROOT / entry["path"]).names
            assert {"sport", "source_tier"} <= set(names), entry["id"]


def test_every_wiki_record_has_revision_id(pages):
    assert not [i for i, page in pages.items() if not page.get("revision_id")]


def test_no_raw_data_in_git(shareable):
    assert not [name for name in shareable if name.startswith("data/raw/")]


def _slice_of(text):
    """About 70 characters from a long line, with nothing a JSON file would escape."""
    for line in text.split("\n"):
        for part in re.split(r'["\\]', line):
            if len(part) >= 90:
                return part[10:80]
    return None


def test_no_article_text_in_git(pages, shareable):
    blob = "\n".join(text for name, text in shareable.items() if name not in TITLE_FILES)
    leaked = [i for i, page in pages.items()
              if (piece := _slice_of(page["text"])) and piece in blob]
    assert not leaked


def test_no_email_address_in_git(shareable):
    found = [name for name, text in shareable.items() if EMAIL.search(text)]
    assert not found, "email address found (value not shown)"


def _files_with_contact(files):
    """Kept apart so that a failing test can only ever show file names."""
    contact = (dotenv_values(ROOT / ".env").get("WIKI_CONTACT") or "").strip().lower()
    return [name for name, text in files.items() if contact and contact in text.lower()]


def test_no_contact_value_in_git(shareable):
    found = _files_with_contact(shareable)
    assert not found, "WIKI_CONTACT value found (value not shown)"


def test_private_notebook_cells_are_empty():
    if not NOTEBOOK.exists():
        pytest.skip("notebook missing")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    private = [c for c in cells if "private-output" in c["metadata"].get("tags", [])]
    assert private, "no cell is tagged private-output"
    assert not [c.get("id") for c in private if c.get("outputs")]
