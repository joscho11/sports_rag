"""Cut Wikipedia pages into overlapping chunks that can be embedded and traced back to a sentence.

A page is split by heading into sections. A window of WINDOW_WORDS words slides over each section and
moves forward by WINDOW_WORDS - OVERLAP_WORDS words, so neighbouring chunks share OVERLAP_WORDS words.
Every chunk's text starts with "<title> > <section>: " so the embedding knows where the words came from.
The body (the words after that prefix) is an exact slice of the page, so a gold sentence from the claim
set can be found in it with a plain substring check.

Chunk ids are "<page_id>-<section number>-<window number>", and the order is always page, section, window.
"""

import json
import os
import re
from bisect import bisect_left
from itertools import groupby

from src import runs
from src.evals import core

ROOT = core.ROOT
WINDOW_WORDS = 200  # words in a full chunk
OVERLAP_WORDS = 40  # words that two neighbouring chunks share
CHUNKER_VERSION = "1"  # bump when the chunking rules change, so old embeddings are not reused
PREFIX_FORMAT = "<title> > <section>: "
WORD = re.compile(r"\S+")


def chunk_cfg():
    """Every setting that changes what the chunks look like."""
    return {"window": WINDOW_WORDS, "overlap": OVERLAP_WORDS, "prefix_format": PREFIX_FORMAT,
            "chunker_version": CHUNKER_VERSION, "splitter_version": core.SPLITTER_VERSION}


def chunk_cfg_hash():
    """A 12-character fingerprint of chunk_cfg(). It names the cache folders, so a new setting means a fresh cache."""
    return runs.config_hash(**chunk_cfg())


# --- Loading the corpus -----------------------------------------------------

CORPUS_FILES = {"": "manifest.json", "v2": "manifest.json", "v1": "manifest_v1.json"}


def manifest():
    """The manifest of the corpus named by env SPORTS_RAG_CORPUS: unset or "v2" is the live one, "v1" the first."""
    name = os.environ.get("SPORTS_RAG_CORPUS", "")
    if name not in CORPUS_FILES:
        raise ValueError(f"SPORTS_RAG_CORPUS={name!r}, expected 'v1' or 'v2'")
    return json.loads((ROOT / "data" / CORPUS_FILES[name]).read_text(encoding="utf-8"))


def corpus_version():
    """The fingerprint of the exact set of pages the manifest describes."""
    return manifest()["corpus_version"]


def load_pages():
    """Every Wikipedia page record listed in the manifest, sorted by page_id."""
    files = [f for f in manifest()["files"] if f["id"].startswith("wikipedia:")]
    pages = [json.loads((ROOT / f["path"]).read_text(encoding="utf-8")) for f in files]
    return sorted(pages, key=lambda page: page["page_id"])


# --- Chunking ---------------------------------------------------------------

def section_bodies(text):
    """[(heading path, body)]: lines under one heading path are joined with newlines into one body.

    A heading path that comes back later on the page starts a new section.
    """
    return [(path, "\n".join(line for _, line in group))
            for path, group in groupby(core.sections(text), key=lambda item: item[0])]


def sentence_spans(body):
    """[(start, end)] character offsets of every sentence in the running-text lines of body."""
    spans, line_start = [], 0
    for line in body.split("\n"):
        if core.is_prose(line):
            cursor = line_start
            for sentence in core.split_sentences(line):
                start = body.find(sentence, cursor)
                if start >= 0:
                    cursor = start + len(sentence)
                    spans.append((start, cursor))
        line_start += len(line) + 1
    return spans


def windows(n_words):
    """[(first word, last word + 1)] for each window over a section of n_words words.

    Windows start every WINDOW_WORDS - OVERLAP_WORDS words and stop at the first one that reaches the end.
    """
    stride = WINDOW_WORDS - OVERLAP_WORDS
    assert stride > 0, "OVERLAP_WORDS must be smaller than WINDOW_WORDS"
    out, first = [], 0
    while True:
        end = min(first + WINDOW_WORDS, n_words)
        out.append((first, end))
        if end == n_words:
            return out
        first += stride


def chunk_page(page):
    """The chunks of one page, each {"text": prefix + body, "body": body, "metadata": {...}}.

    sentence_offsets in the metadata is a JSON list of [start, end] positions inside the body, one for
    every sentence that lies completely inside the chunk, so body[start:end] is that sentence.
    """
    chunks = []
    for section_idx, (section, body) in enumerate(section_bodies(page["text"])):
        words = [match.span() for match in WORD.finditer(body)]
        if not words:
            continue
        sentences = sentence_spans(body)
        starts = [start for start, _ in sentences]
        prefix = f"{page['title']} > {section}: "
        for window_idx, (first, end) in enumerate(windows(len(words))):
            lo, hi = words[first][0], words[end - 1][1]
            inside = []
            for i in range(bisect_left(starts, lo), len(sentences)):
                start, stop = sentences[i]
                if start >= hi:
                    break
                if stop <= hi:
                    inside.append([start - lo, stop - lo])
            chunk_body = body[lo:hi]
            chunks.append({"text": prefix + chunk_body, "body": chunk_body, "metadata": {
                "chunk_id": f"{page['page_id']}-{section_idx}-{window_idx}",
                "page_id": int(page["page_id"]), "title": page["title"], "section": section,
                "source_tier": int(page["source_tier"]), "fame_tier": page.get("fame_tier") or "na",
                "era": page.get("era") or "na", "revision_id": int(page["revision_id"]),
                "n_words": end - first, "prefix_len": len(prefix),
                "sentence_offsets": json.dumps(inside)}})
    return chunks


def iter_chunks(pages):
    """Chunk every page, one page at a time, in page_id order."""
    for page in sorted(pages, key=lambda p: p["page_id"]):
        yield from chunk_page(page)


def chunk_lookup(pages):
    """{chunk_id: {"chunk_id", "text", "metadata", "distance"}} for every chunk, shaped like store.get_chunks.

    The body is dropped and only the text kept, so 200k chunks stay near the size of the texts alone.
    """
    return {c["metadata"]["chunk_id"]: {"chunk_id": c["metadata"]["chunk_id"], "text": c["text"],
                                        "metadata": c["metadata"], "distance": None}
            for c in iter_chunks(pages)}


def chunk_count(pages=None):
    """How many chunks the corpus has. For the whole corpus the count is remembered per corpus version."""
    if pages is not None:
        return sum(1 for _ in iter_chunks(pages))
    path = ROOT / "cache" / "chunk_count" / f"{chunk_cfg_hash()}__{corpus_version()[:12]}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["n_chunks"]
    count = chunk_count(load_pages())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"n_chunks": count}), encoding="utf-8")
    return count
