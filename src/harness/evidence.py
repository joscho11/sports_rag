"""Evidence rule v2: does a chunk state the fact a claim is about, even when it does not hold the gold sentence?

Rule v1 (metrics.is_hit) asks for the gold text verbatim. That undercounts: an infobox, a stat row or a
second sentence can state the same fact in other words. Rule v2 keeps v1 and adds a code-only test of the
claim's key facts. It is still a proxy for "this chunk backs the verdict", defined from the claim and the gold
text alone, never from a model's output.

A chunk supports the claim's fact when it is from a gold page (or names the subject's surname) and either:
  1. it contains the gold text (v1), or
  2. the gold sentence runs over the chunk edge and the part inside this chunk holds the key numbers
     (the neighbouring chunks share 40 words, so the rest sits in the next chunk), or
  3. one unit of the chunk (a table row, an infobox line or a sentence) holds the key facts:
     - every non-year number of the claim, written as digits or words ("four", "10th", "1,097"); for a
       contradicted claim one unmutated number is enough, because the verdict hangs on the mutated slot,
     - every year of the claim, in the unit, or for a prose unit anywhere in the chunk or its heading,
     - for a contradicted claim, the true value instead of the mutated one: a gold-only number (a gold-only
       year may be off by one, since an infobox lists the season while prose gives the event year), two numbers of
       the gold stat row, or a gold-only capitalised name for a team mutation,
     - when the claim has no non-year number, every proper-noun anchor shared by claim and gold (Pro Bowl,
       Hall of Fame), so a bare year cannot match by chance.

Numbers are compared as values: commas drop out, "four" is 4, "10th" is 10. "one" and "first" are not
numbers here because they are too common to carry a fact.
"""

import json
import re
from functools import cache
from dataclasses import dataclass, field

from src.evals import core
from src.rag import metrics

RULE_VERSION = "v2"
WORD_NUMBERS = {w: i for i, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split(), start=2)}
WORD_NUMBERS |= {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
ORDINAL_WORDS = {w: i for i, w in enumerate(
    "second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), start=2)}
NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")
WORD = re.compile(r"[A-Za-z]+")
CAPITALISED = re.compile(r"\b[A-Z][a-z]+\b")
YEAR_RANGE = (1900, 2035)
GENERIC_CAPS = {"NFL", "AFL", "The", "In", "During", "A", "An", "On", "At", "For", "Throughout", "After", "Before",
                "Over", "When", "As", "He", "His", "Overall", "January", "February", "March", "April", "May",
                "June", "July", "August", "September", "October", "November", "December", "Week", "Super"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
PROSE_WINDOW = 3  # a fact often spans neighbouring sentences ("... a 63-yard kick. ... the record stood 43 years")
MIN_ROW_NUMBERS = 2  # a true stat row value is vouched for by at least this many of its row's numbers


def numbers(text):
    """Set of numeric values in text as strings: digits, comma-grouped digits, decimals, number words, ordinals."""
    found = set()
    for match in NUMBER.finditer(text):
        whole = match[1].replace(",", "")
        if len(whole) > 1 and whole.startswith("0"):
            continue
        found.add(whole + (match[2] or ""))
    for word in WORD.findall(text.lower()):
        value = WORD_NUMBERS.get(word) or ORDINAL_WORDS.get(word)
        if value:
            found.add(str(value))
    return found


def is_year(number):
    return number.isdigit() and YEAR_RANGE[0] <= int(number) <= YEAR_RANGE[1]


def caps(text):
    return {w for w in CAPITALISED.findall(text) if w not in GENERIC_CAPS}


def surname_of(title):
    """The last name of a player page title, or None for a page that is not a person (a season page, say)."""
    name = re.sub(r"\s*\(.*?\)\s*", " ", title).strip()
    parts = [p for p in name.replace(",", " ").split() if p.lower().strip(".") not in SUFFIXES]
    if not parts or any(ch.isdigit() for ch in name) or "season" in name.lower():
        return None
    return parts[-1]


@dataclass
class Facts:
    """What a chunk must show for the claim's fact, derived from the claim text, label and gold only."""

    gold: list
    surnames: list
    years: set = field(default_factory=set)
    plain: set = field(default_factory=set)
    plain_need: int = 0
    counter_years: set = field(default_factory=set)
    counter_plain: set = field(default_factory=set)
    counter_need: int = 0
    counter_caps: set = field(default_factory=set)
    anchors: set = field(default_factory=set)
    mutated_years: set = field(default_factory=set)
    row_gold: bool = False


@cache
def _page_paths():
    from src.rag import chunk

    return {int(f["id"].split(":")[1]): chunk.ROOT / f["path"] for f in chunk.manifest()["files"]
            if f["id"].startswith("wikipedia:")}


@cache
def page_title(page_id):
    """The article title of a corpus page, read from its saved record."""
    return json.loads(_page_paths()[int(page_id)].read_text(encoding="utf-8"))["title"]


def build_facts(claim, gold, titles=None):
    """Facts for one claim. gold is [(page_id, text)], titles {page_id: page title}."""
    text, label = claim["text"], claim["label"]
    titles = titles or {page_id: page_title(page_id) for page_id, _ in gold}
    gold_text = " ".join(t for _, t in gold)
    surnames = [s for s in (surname_of(titles.get(page_id, "")) for page_id, _ in gold) if s]
    claim_nums, gold_nums = numbers(text), numbers(gold_text)
    row_gold = any(ref["type"] == "page_row" for ref in claim["gold_evidence"])
    facts = Facts(gold=gold, surnames=surnames, row_gold=row_gold)
    mutation = claim.get("mutation_type", "none") if label == "contradicted" else "none"
    claim_years = {n for n in claim_nums if is_year(n)}
    claim_plain = claim_nums - claim_years
    gold_years = {n for n in gold_nums if is_year(n)}
    gold_plain = gold_nums - gold_years
    if label != "contradicted":
        facts.years, facts.plain = claim_years, claim_plain
    elif mutation == "year" and not row_gold:
        facts.mutated_years = claim_years - gold_years
        facts.years = claim_years & gold_years
        facts.plain = claim_plain
        facts.counter_years = gold_years - claim_years
        facts.counter_need = len(facts.mutated_years)
    elif row_gold:
        # the claimed season's row is the true statement; its stat values are the counterpart
        facts.years = claim_years & gold_years or claim_years
        facts.plain = claim_plain & gold_plain
        facts.counter_plain = gold_plain - claim_plain
        facts.counter_need = min(MIN_ROW_NUMBERS, len(facts.counter_plain))
    else:
        facts.years = claim_years
        facts.plain = claim_plain & gold_plain
        facts.counter_plain = gold_plain - claim_plain
        facts.counter_need = 1 if claim_plain - gold_plain else 0
        if mutation == "team" or not (claim_plain - gold_plain):
            facts.counter_caps = caps(gold_text) - caps(text)
    facts.plain_need = len(facts.plain) if label != "contradicted" else min(len(facts.plain), 1)
    if not facts.plain and not facts.counter_plain:
        title_words = {w for page_id, _ in gold for w in WORD.findall(titles.get(page_id, ""))}
        facts.anchors = (caps(text) & caps(gold_text)) - title_words
    return facts


def _units(chunk):
    """[(unit text, is_row)] for a chunk: each table row, each infobox or list line, each run of up to 3 sentences."""
    prefix_len = chunk["metadata"].get("prefix_len") or 0
    body = chunk["text"][prefix_len:]
    out = []
    for line in body.split("\n"):
        if " | " in line:
            out.append((line, True))
        elif core.is_prose(line):
            sentences = core.split_sentences(line)
            out += [(" ".join(sentences[i:i + PROSE_WINDOW]), False) for i in range(len(sentences))]
        elif line.strip():
            out.append((line, False))
    return out, chunk["text"][:prefix_len]


def _year_ok(year, nums, is_row, chunk_nums):
    return year in nums or (not is_row and year in chunk_nums)


def _counter_ok(facts, nums, unit):
    hits = sum(c in nums for c in facts.counter_plain)
    near = any(abs(int(y) - int(c)) <= 1 and y not in facts.mutated_years
               for c in facts.counter_years for y in nums if is_year(y))
    caps_hit = bool(facts.counter_caps & caps(unit)) if facts.counter_caps else True
    if facts.counter_years and not near:
        return False
    if facts.counter_plain and hits < facts.counter_need:
        return False
    return caps_hit


def _unit_holds(facts, unit, is_row, chunk_nums):
    nums = numbers(unit)
    if not all(_year_ok(y, nums, is_row, chunk_nums) for y in facts.years):
        return False
    if len(facts.plain & nums) < facts.plain_need:
        return False
    if not _counter_ok(facts, nums, unit):
        return False
    if facts.anchors and not facts.anchors <= caps(unit) | set(WORD.findall(unit)):
        return False
    decided = facts.years or facts.plain or facts.counter_years or facts.counter_plain or facts.counter_caps
    return bool(decided or facts.anchors)


def _holds_in_chunk(facts, chunk, same_page):
    units, header = _units(chunk)
    chunk_nums = numbers(chunk["text"])
    for unit, is_row in units:
        if not same_page and not any(s in unit for s in facts.surnames):
            continue
        if _unit_holds(facts, unit, is_row, chunk_nums):
            return True
    return False


def _merge(left, right, floor=20):
    """left followed by right where right starts with the end of left (the chunk overlap)."""
    for k in range(min(len(left), len(right)), floor - 1, -1):
        if left.endswith(right[:k]):
            return left + right[k:]
    return left + " " + right


def _body(chunk):
    return chunk["text"][chunk["metadata"].get("prefix_len") or 0:]


def _boundary_holds(facts, chunk, prev, nxt):
    """True when a gold sentence runs over this chunk's edge and the part inside holds the key numbers."""
    body = _body(chunk)
    merged = _merge(_body(prev), body) if prev is not None else body
    start = len(merged) - len(body)
    if nxt is not None:
        merged = _merge(merged, _body(nxt))
    for page_id, gold_text in facts.gold:
        if page_id != chunk["metadata"]["page_id"] or gold_text in body:
            continue
        at = merged.find(gold_text)
        lo, hi = max(at, start), min(at + len(gold_text), start + len(body))
        if at < 0 or hi <= lo:
            continue
        in_gold = (facts.years | facts.plain) & numbers(gold_text)
        if in_gold and in_gold <= numbers(merged[lo:hi]) and (facts.years | facts.plain) <= numbers(chunk["text"]):
            return True
    return False


def supports(chunk, facts, prev=None, nxt=None):
    """(True, why) when the chunk states the claim's fact under rule v2, else (False, "").

    prev and nxt are the neighbouring chunks of the same section, for the edge case. why is "gold",
    "boundary" or "facts".
    """
    page_id = chunk["metadata"]["page_id"]
    if metrics.is_hit(chunk, facts.gold):
        return True, "gold"
    same_page = page_id in {p for p, _ in facts.gold}
    if same_page and _boundary_holds(facts, chunk, prev, nxt):
        return True, "boundary"
    if _holds_in_chunk(facts, chunk, same_page):
        return True, "facts"
    return False, ""


def neighbors(chunk, page_chunks):
    """(previous, next) chunk of the same section, from page_chunks(page_id), or None at a section edge."""
    page_id, section, _ = chunk["chunk_id"].split("-")
    ordered = page_chunks(page_id)
    ids = [c["chunk_id"] for c in ordered]
    if chunk["chunk_id"] not in ids:
        return None, None
    i = ids.index(chunk["chunk_id"])
    same = lambda j: 0 <= j < len(ordered) and ids[j].split("-")[1] == section
    return (ordered[i - 1] if same(i - 1) else None, ordered[i + 1] if same(i + 1) else None)


@cache
def page_chunks(page_id):
    """The chunks of one page in corpus order, shaped like the lookup (chunk_id, text, metadata)."""
    from src.rag import chunk

    page = json.loads(_page_paths()[int(page_id)].read_text(encoding="utf-8"))
    return [{"chunk_id": p["metadata"]["chunk_id"], "text": p["text"], "metadata": p["metadata"], "distance": None}
            for p in chunk.chunk_page(page)]


def supporting_ids(facts, chunk_ids, lookup):
    """The ids among chunk_ids (all present in lookup) that state the claim's fact under rule v2."""
    out = []
    for cid in chunk_ids:
        prev, nxt = neighbors(lookup[cid], page_chunks)
        if supports(lookup[cid], facts, prev, nxt)[0]:
            out.append(cid)
    return out
