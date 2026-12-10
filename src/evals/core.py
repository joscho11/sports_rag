"""Shared pieces of the claim set: loading, player links, page splits, sentences and claim records.

Anything tracked by git holds ids and references only. Article text goes to data/raw/evals/.
"""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

import pandas as pd

from src.corpus.manifest import normalize_title
from src.corpus.wikipedia import career_years, load_config, pos_group

ROOT = Path(__file__).resolve().parents[2]
EVALS = ROOT / "data" / "evals"  # ids, claims, labels: tracked by git
PRIVATE = ROOT / "data" / "raw" / "evals"  # anything with article text: never tracked
SEED = 20261209
SPLITS = {"train": 0.6, "dev": 0.2, "test": 0.2}
SEASONS = (1999, 2025)  # nflverse seasons used for claims
SPLITTER_VERSION = "1"
LABELS = ("supported", "contradicted", "not_found")
FIELDS = ("claim_id", "sport", "text", "label", "source_type", "mutation_type", "gold_evidence",
          "page_ids", "fame_tier", "era", "claim_season", "split", "label_method")
# nflverse team codes, in the order of the franchises in configs/corpus.yaml
TEAM_CODES = ("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LV LAC LA MIA MIN NE NO "
              "NYG NYJ PHI PIT SF SEA TB TEN WAS").split()
FAMILY = {"RB": "skill", "WR": "skill", "TE": "skill", "DL": "front", "LB": "front"}

HEADING = re.compile(r"^(={2,6}) (.+?) \1$")
SENTENCE_END = re.compile(r"""[.!?]["”')\]]*\s+(?=["“(]?[A-Z0-9])""")
ENDS_LIKE_PROSE = re.compile(r"""[.!?]["”')\]]*$""")
INFOBOX_LABEL = re.compile(r"^[A-Z][A-Za-z'’./()+ -]{0,35}:\s")
ABBREVIATIONS = {"jr", "sr", "st", "mr", "mrs", "ms", "dr", "no", "vs", "mt", "ft", "lt", "col", "gen",
                 "sgt", "capt", "rev", "gov", "sen", "prof", "inc", "co", "corp", "jan", "feb", "aug",
                 "sept", "sep", "oct", "nov", "dec", "approx", "etc", "e.g", "i.e", "u.s", "a.m", "p.m"}


# --- Small helpers ----------------------------------------------------------

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, header, rows, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def display_name(title):
    """A page title without its "(American football)" style note."""
    return re.sub(r"\s*\([^)]*\)", "", title).strip()


def last_name(title):
    words = [w for w in display_name(title).split() if normalize_title(w)]  # drops Jr., III
    return words[-1] if words else title


def has_value(text, value):
    """True if value stands on its own in text (so "5" is not found inside "1,500")."""
    return bool(re.search(rf"(?<![\w.,]){re.escape(value)}(?!\w|[.,]\d)", text, re.I))


def shares_run(first, second, length=8):
    """True if the two texts have `length` words in a row in common."""
    def runs(text):
        words = re.findall(r"\w+", text.lower())
        return {tuple(words[i:i + length]) for i in range(len(words) - length + 1)}
    return bool(runs(first) & runs(second))


def interleave(cells):
    """Take one item from each cell in turn until all are used."""
    queues = [list(cells[key]) for key in sorted(cells)]
    longest = max(map(len, queues), default=0)
    return [queue[i] for i in range(longest) for queue in queues if i < len(queue)]


def spread(cells, count, take, pattern=("supported",)):
    """Draw up to count claims, going round the cells so they fill as evenly as candidates allow.

    take(candidate, wanted) returns a claim or None. Each cell walks through pattern on its own,
    so no cell ends up with only one kind of claim. A cell that keeps failing at one kind moves on
    to the next, so a kind it cannot supply does not use up all its candidates.
    """
    turn = {key: i for i, key in enumerate(sorted(cells))}
    queues = {key: list(reversed(cells[key])) for key in cells}
    out = []
    while queues and len(out) < count:
        for key in sorted(queues):
            misses = 0
            while queues[key] and len(out) < count:
                item = take(queues[key].pop(), pattern[turn[key] % len(pattern)])
                if item:
                    out.append(item)
                    turn[key] += 1
                    break
                misses += 1
                if misses % 40 == 0:
                    turn[key] += 1
            if not queues[key]:
                del queues[key]
    return out


# --- Page text --------------------------------------------------------------

def sections(text):
    """Yield (heading path, line) for every line that is not a heading."""
    stack = []
    for line in text.split("\n"):
        match = HEADING.match(line)
        if match:
            level = len(match[1])
            stack = [(depth, title) for depth, title in stack if depth < level] + [(level, match[2])]
        elif line:
            yield " > ".join(title for _, title in stack) or "lead", line


def split_sentences(paragraph):
    """Cut at . ! ? followed by a capital, but not after initials or common abbreviations."""
    out, start = [], 0
    for match in SENTENCE_END.finditer(paragraph):
        if paragraph[match.start()] == ".":
            word = re.search(r"[\w.]*$", paragraph[:match.start()])[0]
            if (len(word) == 1 and word.isupper()) or word.lower() in ABBREVIATIONS:
                continue
        out.append(paragraph[start:match.end()].strip())
        start = match.end()
    return [s for s in [*out, paragraph[start:].strip()] if s]


def is_prose(line):
    """Running text only: no table rows, list items, infobox lines or "see also" notes."""
    return bool(ENDS_LIKE_PROSE.search(line) and " | " not in line and not line.startswith(("- ", "* "))
                and not INFOBOX_LABEL.match(line) and not re.match(r"For [^.]*, see ", line)
                and len(line.split()) >= 6)


def career_lines(text):
    """The infobox's career history (checked to give the same years as parsing the HTML)."""
    lines = text.split("\n")
    head = next((i for i, line in enumerate(lines) if line.startswith("== ")), len(lines))
    start = next((i for i, line in enumerate(lines[:head]) if line == "Career history"), 0)
    # "Washington Redskins / Football Team (2019–2020)": drop the nickname so the years stay with a team.
    return [re.sub(r"\s*/\s*(?:Football Team|Commanders|Titans|Jets)\b", "", line) for line in lines[start:head]]


# --- Everything the builders read -------------------------------------------

class Data:
    """Pages, tables, links and splits, loaded once and only when asked for."""

    def __init__(self):
        self.config = load_config()
        self.evidence = {}  # sentence sha256 -> sidecar row, filled as claims are made
        self.notes = {}  # claim_id -> extra detail for the pilot file
        self.calls = 0  # model calls asked for, cached or not
        self.text_log = []  # (wanted label, rejection reason or None) per text candidate
        franchises = self.config["franchises"]
        self.team_names = {name for f in franchises for name in f["names"]}
        self.code_names = {code: set(f["names"]) for code, f in zip(TEAM_CODES, franchises)}

    @cached_property
    def pages(self):
        manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
        records = (json.loads((ROOT / f["path"]).read_text(encoding="utf-8"))
                   for f in manifest["files"] if f["id"].startswith("wikipedia:"))
        return {record["page_id"]: record for record in records}

    @cached_property
    def titles(self):
        return {display_name(p["title"]): i for i, p in self.pages.items() if p["article_type"] != "player"}

    @cached_property
    def names(self):
        """{normalized player name: [page ids]}"""
        names = {}
        for page_id, page in self.pages.items():
            if page["article_type"] == "player":
                names.setdefault(normalize_title(page["title"]), []).append(page_id)
        return names

    def table(self, name):
        frame = pd.read_parquet(ROOT / "data" / "raw" / "nflverse" / f"{name}.parquet")
        return frame[frame["season"].between(*SEASONS)]

    @cached_property
    def stats(self):
        """Regular-season totals, one row per player and season."""
        return self.table("player_stats_reg")

    @cached_property
    def links(self):
        """{page_id: nflverse player_id}"""
        return {int(r["page_id"]): r["player_id"] for r in read_csv(EVALS / "nflverse_links.csv")}

    @cached_property
    def splits(self):
        return {int(r["page_id"]): r["split"] for r in read_csv(EVALS / "page_splits.csv")}

    @cached_property
    def colliding(self):
        """Pages whose name also belongs to another page or another nflverse player."""
        ids = {int(r["page_id"]) for r in read_csv(ROOT / "data" / "near_duplicate_titles.csv")}
        shared = self.stats.drop_duplicates(["player_id", "player_display_name"])
        counts = Counter(normalize_title(n) for n in shared["player_display_name"].dropna())
        return ids | {i for name, pages in self.names.items() if counts[name] > 1 for i in pages}

    @cached_property
    def reference_pages(self):
        """List and league-season pages."""
        return [i for i, p in self.pages.items() if p["article_type"] in ("list", "season")]

    def players(self, split):
        """Player pages of one split whose names are unambiguous."""
        return [i for i in sorted(self.pages) if self.splits[i] == split
                and self.pages[i]["article_type"] == "player" and i not in self.colliding]

    def cell(self, page_id):
        page = self.pages[page_id]
        return page["fame_tier"] or "na", page["era"] or "na"

    @cached_property
    def schedules(self):
        return self.table("schedules")

    def era_of(self, year):
        if year is None:
            return None
        return next(era for era, last in self.config["eras"].items() if year <= last)

    def lines(self, page_id):
        return list(sections(self.pages[page_id]["text"]))

    def sentences(self, page_id):
        """[(heading path, sentence)] from the running text."""
        return [(section, sentence) for section, line in self.lines(page_id) if is_prose(line)
                for sentence in split_sentences(line)]

    def team_years(self, page_id):
        """{season: [team names]} from the infobox, without offseason or practice-squad stints (")*")."""
        lines = [re.sub(r"\([^()]*\)\*", "", line) for line in career_lines(self.pages[page_id]["text"])]
        block, found = "\n".join(lines), {}
        for name in sorted(self.team_names):
            if name in block:
                for year in career_years(lines, [name], self.config["season_end"]):
                    found.setdefault(year, []).append(name)
        return found

    def named_players(self, text):
        """Page ids of every corpus player whose full name appears in text."""
        words = normalize_title(re.sub(r"['’]s\b|[()]", " ", text)).split()
        return {page_id for size in (2, 3, 4) for i in range(len(words) - size + 1)
                for page_id in self.names.get(" ".join(words[i:i + size]), [])}

    def sentence_ref(self, page_id, section, sentence):
        digest = sha(sentence)
        self.evidence[digest] = {"sha256": digest, "page_id": page_id, "section": section, "text": sentence}
        return {"type": "sentence", "page_id": page_id, "section": section, "sha256": digest,
                "splitter": SPLITTER_VERSION}

    def claim(self, text, label, source_type, split, mutation="none", gold=(), page_ids=(), season=None,
              method="auto"):
        """One claim record. The first page id is the subject."""
        subject = self.pages[page_ids[0]] if page_ids else {}
        fame = subject.get("fame_tier") if subject.get("article_type") == "player" else None
        values = ("c" + sha(f"{source_type}|{text}")[:12], "nfl", text, label, source_type, mutation,
                  list(gold), list(page_ids), fame or "na", subject.get("era") or self.era_of(season) or "na",
                  season, split, method)
        return dict(zip(FIELDS, values))


# --- Links and splits -------------------------------------------------------

def family(position):
    group = pos_group("S" if position == "SAF" else str(position or ""))
    return None if group == "other" else FAMILY.get(group, group)


def link(data):
    """Match nflverse players to player pages, strictly one to one. Writes ids only."""
    stats = pd.concat([data.stats, data.table("player_stats_post")])
    pairs = set()
    for player_id, rows in stats.groupby("player_id"):
        seasons = set(rows["season"])
        position = family(rows["position"].mode().get(0))
        for name in {normalize_title(n) for n in rows["player_display_name"].dropna()}:
            for page_id in data.names.get(name, []):
                page = data.pages[page_id]
                years = career_years(career_lines(page["text"]), data.team_names, data.config["season_end"])
                if position and seasons <= years and position == family(page["position"]):
                    pairs.add((player_id, page_id))
    players, pages = Counter(p for p, _ in pairs), Counter(i for _, i in pairs)
    links = sorted((p, i) for p, i in pairs if players[p] == 1 and pages[i] == 1)
    write_csv(EVALS / "nflverse_links.csv", ["player_id", "page_id"], links)
    print(f"{len(links)} links ({len(pairs) - len(links)} matching pairs dropped as not one-to-one)")
    check_links(data, links)


def check_links(data, links, sample=30):
    """Teams were not used to link, so team agreement by season is an independent check."""
    rows = data.stats.set_index("player_id")
    agreement = {}
    for player_id, page_id in links:
        if player_id not in rows.index:  # postseason rows only
            continue
        mine, listed = rows.loc[[player_id]], data.team_years(page_id)
        hits = [bool(data.code_names.get(team, set()) & set(listed.get(season, [])))
                for season, team in zip(mine["season"], mine["recent_team"])]
        agreement[player_id, page_id] = (sum(hits), len(hits))
    matched, total = map(sum, zip(*agreement.values()))
    zero = [key for key, (hit, _) in agreement.items() if not hit]
    print(f"team agrees in {matched} of {total} player-seasons; links with no agreeing season: {len(zero)}")
    for player_id, page_id in zero:
        print("  no team agreement:", player_id, page_id)
    print(f"spot-check of {sample}:")
    for player_id, page_id in random.Random(SEED).sample(sorted(agreement), min(sample, len(agreement))):
        mine, page = rows.loc[[player_id]], data.pages[page_id]
        hit, seen = agreement[player_id, page_id]
        print(f"  {mine['player_display_name'].iloc[-1]} | {page['title']} | {mine['position'].iloc[-1]}/"
              f"{page['position']} | {mine['season'].min()}-{mine['season'].max()} "
              f"{' '.join(sorted(set(mine['recent_team'])))} | team {hit}/{seen}")


def make_splits(data):
    """Give every page to train, dev or test (60/20/20), evenly within type x fame x era."""
    strata = {}
    for page_id, page in sorted(data.pages.items()):
        key = (page["article_type"], page["fame_tier"] or "na", page["era"] or "na")
        strata.setdefault(key, []).append(page_id)
    rng, rows, cycle = random.Random(SEED), [], ("train", "dev", "train", "test", "train")
    for key in sorted(strata):
        rng.shuffle(strata[key])
        for page_id in strata[key]:  # the cycle carries over between strata, so totals stay exact
            rows.append((page_id, cycle[len(rows) % len(cycle)]))
    write_csv(EVALS / "page_splits.csv", ["page_id", "split"], sorted(rows))
    print("pages per split:", dict(Counter(split for _, split in rows)))
    by_type = Counter((data.pages[i]["article_type"], split) for i, split in rows)
    for kind in sorted({k for k, _ in by_type}):
        print(f"  {kind}: " + ", ".join(f"{split} {by_type[kind, split]}" for split in SPLITS))
