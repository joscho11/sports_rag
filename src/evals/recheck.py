"""Read-only recheck of every not_found claim against the v2 corpus and the nflverse tables.

    python -m src.evals.recheck [--v1-manifest data/manifest_v1.json]

A not_found label means no source states the fact. A bigger corpus may now state it, so for each such claim
the pages the claim names (found by the v2 name matcher) are searched for the exact fact. Hits are written
to data/evals/not_found_recheck_v2.csv as ids and numbers only, for a person to review. No label is changed
here. test.jsonl is only read, once, as bytes.

Rules:
  number_in_sentence  a sentence of a named page holds every number of the claim except its season and at
                      least 60 percent of its content words other than the page's own name words
  stat_match          every claim number except the season is a value in one nflverse row of a named
                      player, for the claim's season
  string_match        the whole claim text appears word for word in a named page
"""

import argparse
import hashlib
import json
import re
from collections import Counter

from src.evals import core
from src.evals.core import EVALS, ROOT

OUT = EVALS / "not_found_recheck_v2.csv"
COLUMNS = ["split", "claim_id", "rule", "page_id", "page_in_v1", "numbers"]
SPLITS = ("train", "dev", "script_holdout", "test")
NFLVERSE = ROOT / "data" / "raw" / "nflverse"
STAT_TABLES = ("player_stats_reg", "player_stats_post")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
WORD = re.compile(r"[a-z]{3,}")
STOP = frozenset("the and was were for with that this from has had have his her their its are not but who "
                 "all any been into than then them they out one two per".split())
WORD_SHARE = 0.6
NOT_STATS = {"season", "week"}


def numbers_in(text):
    """Every number in text as a float, with thousands commas removed."""
    found = []
    for raw in NUMBER.findall(text):
        cleaned = raw.rstrip(",").replace(",", "")
        if cleaned:
            found.append(float(cleaned))
    return found


def content_words(text):
    return {w for w in WORD.findall(text.lower()) if w not in STOP}


def _normal(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def sentences(page_text):
    for line in page_text.split("\n"):
        if core.is_prose(line):
            yield from core.split_sentences(line)


def number_in_sentence(claim_text, page_text, season=None, title=""):
    """True if some sentence of the page has the claim's numbers and enough of its content words.

    The season is left out because page sentences often say "his rookie year" or give only a month and day. The page's
    own name words are left out because the page is already scoped to the player, and a sentence says "he" or "his".
    """
    wanted = set(numbers_in(claim_text)) - ({float(season)} if season else set())
    words = content_words(claim_text) - content_words(title)
    if not wanted or not words:
        return False
    for sentence in sentences(page_text):
        if wanted <= set(numbers_in(sentence)) and len(words & content_words(sentence)) >= WORD_SHARE * len(words):
            return True
    return False


def string_match(claim_text, page_text):
    claim = _normal(claim_text)
    return len(claim.split()) >= 5 and f" {claim} " in f" {_normal(page_text)} "


def stat_match(claim_numbers, claim_season, player_rows):
    """True if each claim number other than the season equals a stat value in one of the player's rows."""
    wanted = {n for n in claim_numbers if n != claim_season}
    if not wanted or not player_rows:
        return False
    return any(wanted <= row for row in player_rows)


class StatLookup:
    """{(player_id, season): [set of the row's nonzero numeric values]} from the nflverse season tables."""

    def __init__(self, directory=NFLVERSE):
        import pandas as pd

        self.rows = {}
        for table in STAT_TABLES:
            path = directory / f"{table}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path)
            columns = [c for c in frame.select_dtypes("number").columns if c not in NOT_STATS]
            for key, group in frame.groupby(["player_id", "season"]):
                for values in group[columns].to_numpy(dtype=float):
                    self.rows.setdefault((key[0], int(key[1])), []).append(
                        {float(v) for v in values if v == v and v != 0})

    def get(self, player_id, season):
        return self.rows.get((player_id, season), [])


def read_claims(split, test_bytes=None):
    """not_found claims of a split. test.jsonl is read as bytes from test_bytes, never written."""
    if split == "test":
        text = test_bytes.decode("utf-8")
        claims = [json.loads(line) for line in text.splitlines() if line]
    else:
        claims = core.read_jsonl(EVALS / f"{split}.jsonl")
    return [c for c in claims if c["label"] == "not_found"]


def recheck_claim(claim, matcher, pages, v1_ids, stats, player_of):
    """Rows (rule, page_id, page_in_v1, numbers) for one claim."""
    numbers = ";".join(f"{n:g}" for n in numbers_in(claim["text"]))
    found = []
    text = claim["text"]
    for page_id in matcher.match(text):
        page = pages.get(int(page_id))
        if page is None:
            continue
        flags = {"number_in_sentence": number_in_sentence(text, page["text"], claim["claim_season"], page["title"]),
                 "string_match": string_match(text, page["text"]),
                 "stat_match": stat_match(numbers_in(text), claim["claim_season"],
                                          stats.get(player_of.get(int(page_id)), claim["claim_season"]))
                 if int(page_id) in player_of else False}
        found += [(rule, int(page_id), "" if v1_ids is None else int(page_id) in v1_ids, numbers) for rule, hit in flags.items() if hit]
    return found


def run(matcher, pages, v1_ids, stats, player_of, test_bytes, out=OUT):
    """Write the recheck CSV and return the (split, rule) counts."""
    rows, counts = [], Counter()
    by_id = {int(p["page_id"]): p for p in pages}
    for split in SPLITS:
        for claim in read_claims(split, test_bytes):
            for rule, page_id, in_v1, numbers in recheck_claim(claim, matcher, by_id, v1_ids, stats, player_of):
                rows.append([split, claim["claim_id"], rule, page_id, "" if in_v1 == "" else str(in_v1).lower(), numbers])
                counts[split, rule] += 1
    core.write_csv(out, COLUMNS, rows)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recheck not_found claims against the v2 corpus.")
    parser.add_argument("--v1-manifest", type=lambda p: ROOT / p,
                        help="manifest of the first corpus, to mark which pages it already had")
    args = parser.parse_args(argv)
    from src.rag import chunk, hybrid

    test_path = EVALS / "test.jsonl"
    test_bytes = test_path.read_bytes()
    digest = hashlib.sha256(test_bytes).hexdigest()
    pages = chunk.load_pages()
    if args.v1_manifest:
        v1_ids = {int(f["id"].split(":")[-1]) for f in json.loads(args.v1_manifest.read_text(encoding="utf-8"))["files"]
                  if f["id"].startswith("wikipedia:")}
    else:
        v1_ids = None
    player_of = {int(r["page_id"]): r["player_id"] for r in core.read_csv(EVALS / "nflverse_links.csv")}
    counts = run(hybrid.build_matcher("names", pages), pages, v1_ids, StatLookup(), player_of, test_bytes)
    assert hashlib.sha256(test_path.read_bytes()).hexdigest() == digest, "test.jsonl changed"
    for (split, rule), n in sorted(counts.items()):
        print(f"{split:15} {rule:20} {n}")
    print(f"wrote {OUT}")
    if not args.v1_manifest:
        print("no --v1-manifest given: page_in_v1 is blank on every row")


if __name__ == "__main__":
    main()
