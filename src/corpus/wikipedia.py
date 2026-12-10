"""Build a frozen NFL Wikipedia corpus: one JSON record per page.

    python -m src.corpus.wikipedia [--smoke] [--data-dir PATH] [--force]

Needs WIKI_CONTACT in .env (it goes in the User-Agent and nowhere else). Every response is
cached on disk, so an interrupted run resumes and a repeat run gives the same corpus.
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote

import requests
import yaml
from bs4 import BeautifulSoup, NavigableString
from bs4.element import PreformattedString
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "corpus.yaml"
API_URL = "https://en.wikipedia.org/w/api.php"
VIEWS_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user"
EXTRACTOR_VERSION = "1"
ATTEMPTS = 6
TIMEOUT_S = 60
MAX_FAILURES_IN_A_ROW = 20
MISSING_CODES = {"missingtitle", "invalidtitle", "nosuchpageid", "pagecannotexist"}
DROP_SECTIONS = {"references", "external links", "notes", "footnotes", "further reading",
                 "bibliography", "sources", "citations"}
JUNK = ("style, script, noscript, link, meta, sup.reference, .mw-editsection, .navbox, .navbox-styles, "
        ".reflist, .references, .mw-references-wrap, .sortkey, .toc, #toc, .ambox, "
        '[style*="display:none"], [style*="display: none"]')
INLINE = {"a", "abbr", "b", "bdi", "big", "cite", "code", "em", "font", "i", "mark", "q", "s", "small",
          "span", "strong", "sub", "sup", "time", "u"}
HEADINGS = ("h2", "h3", "h4", "h5", "h6")

ABBREVIATIONS = {"QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "TB": "RB", "WR": "WR", "TE": "TE",
                 "T": "OL", "G": "OL", "C": "OL", "OT": "OL", "OG": "OL", "OL": "OL",
                 "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "ILB": "LB", "OLB": "LB",
                 "MLB": "LB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
                 "K": "ST", "PK": "ST", "P": "ST", "LS": "ST", "KR": "ST"}
POSITION_PATTERNS = [
    ("QB", r"quarterback"),
    ("RB", r"running ?back|halfback|fullback|tailback"),
    ("WR", r"wide receiver"),
    ("TE", r"tight end"),
    ("OL", r"offensive (line|guard|tackle)|american football cent(er|re)s|^(center|guard)\b"),
    ("DL", r"defensive (line|end|tackle)|nose tackle"),
    ("LB", r"linebacker"),
    ("DB", r"defensive back|cornerback|safety|safeties"),
    ("ST", r"place-?kicker|punter|long snapper|special teams|^kicker"),
]


def pos_group(text):
    """Map a position name, abbreviation or category to one of the ten groups."""
    text = text.strip()
    token = re.split(r"[\s/,]", text)[0].upper()
    if token in ABBREVIATIONS:
        return ABBREVIATIONS[token]
    for group, pattern in POSITION_PATTERNS:
        if re.search(pattern, text, re.I):
            return group
    return "other"


def load_config(path=CONFIG_PATH):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


class Client:
    """Rate-limited, retrying, disk-cached GET."""

    def __init__(self, data_dir, min_interval=0.5, session=None, sleep=time.sleep):
        load_dotenv(ROOT / ".env")
        contact = (os.getenv("WIKI_CONTACT") or "").strip()
        if not contact:
            raise RuntimeError("WIKI_CONTACT is missing. Add it to the .env file.")
        self.session = session or requests.Session()
        self.headers = {"User-Agent": f"sports_rag/0.1 ({contact})"}
        self.cache_dir = Path(data_dir) / "cache"
        self.min_interval = max(0.5, min_interval)
        self.sleep = sleep
        self.last_start = float("-inf")

    def get(self, url, params=None):
        """Return {"status", "data", "pulled_at"}. Only successes and "missing" are cached."""
        params = params or {}
        key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json.gz"
        if path.exists():
            try:
                cached = json.loads(gzip.decompress(path.read_bytes()))
                if {"status", "data", "pulled_at"} <= cached.keys():
                    return cached
            except Exception:  # corrupt file: fetch it again
                pass
        result = self._fetch(url, params)
        write_atomic(path, gzip.compress(json.dumps(result).encode("utf-8")))
        return result

    def _fetch(self, url, params):
        problem = ""
        for attempt in range(ATTEMPTS):
            wait = self.last_start + self.min_interval - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            self.last_start = time.monotonic()
            retry_after = None
            try:
                response = self.session.get(url, params=params, headers=self.headers, timeout=TIMEOUT_S)
                status = response.status_code
                retry_after = response.headers.get("Retry-After")
                if status == 429 or status >= 500:
                    problem = f"HTTP {status}"
                elif status not in (200, 404):
                    raise RuntimeError(f"HTTP {status} from {url}")
                else:
                    data = response.json() if status == 200 else None
                    code = (data or {}).get("error", {}).get("code", "")
                    if code in ("maxlag", "ratelimited", "readonly") or code.startswith("internal_api_error"):
                        problem = code
                    elif code and code not in MISSING_CODES:
                        raise RuntimeError(f"API error {code!r}")
                    else:
                        pulled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        return {"status": status, "data": data, "pulled_at": pulled_at}
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError, ValueError) as error:
                problem = type(error).__name__
            if attempt < ATTEMPTS - 1:
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = 2 ** attempt
                self.sleep(delay)
        raise RuntimeError(f"Gave up after {ATTEMPTS} attempts ({problem}): {url}")

    def api(self, **params):
        return self.get(API_URL, {**params, "format": "json", "formatversion": 2, "maxlag": 5})

    def parse(self, title):
        """Rendered page, or None if it does not exist."""
        result = self.api(action="parse", page=title, prop="text|revid|categories",
                          redirects=1, disableeditsection=1)
        data = result["data"]
        if not data or "parse" not in data:
            return None
        page = data["parse"]
        return {"page_id": page["pageid"], "title": page["title"], "revision_id": page["revid"],
                "html": page["text"], "pulled_at": result["pulled_at"],
                "categories": [c["category"].replace("_", " ") for c in page.get("categories", [])]}

    def query_all(self, **params):
        """Yield every response of a continued action=query."""
        extra = {}
        while True:
            data = self.api(action="query", **params, **extra)["data"]
            if "query" in data:
                yield data["query"]
            if "continue" not in data:
                return
            extra = data["continue"]

    def pageviews(self, title, start, end):
        article = quote(title.replace(" ", "_"), safe="")
        result = self.get(f"{VIEWS_URL}/{article}/monthly/{start}/{end}")
        if result["status"] == 404:
            return None
        return sum(item["views"] for item in result["data"].get("items", []))


# --- HTML reading -----------------------------------------------------------

def clean_text(node):
    return " ".join(node.get_text().split()) if hasattr(node, "get_text") else " ".join(str(node).split())


def link_title(anchor):
    """Article title behind a /wiki/ link, or None for files, categories, red links."""
    href = anchor.get("href", "")
    if not href.startswith("/wiki/"):
        return None
    title = unquote(href[6:].split("#")[0]).replace("_", " ")
    if not title or re.match(r"(File|Category|Template|Wikipedia|Help|Portal|Special|Talk):", title):
        return None
    return title


def own_rows(table):
    return [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]


def grid(table):
    """Rows of cell tags with rowspan and colspan expanded."""
    def span(cell, name):
        match = re.match(r"\d+", str(cell.get(name, "1")))
        return min(max(int(match.group()), 1), 500) if match else 1

    rows, pending = [], {}  # pending: column -> (rows left, cell)
    for tr in own_rows(table):
        row, cells = [], list(tr.find_all(["th", "td"], recursive=False))
        while cells or any(column >= len(row) for column in pending):
            column = len(row)
            if column in pending:
                left, cell = pending.pop(column)
                row.append(cell)
                if left > 1:
                    pending[column] = (left - 1, cell)
            elif cells:
                cell = cells.pop(0)
                for _ in range(span(cell, "colspan")):
                    if span(cell, "rowspan") > 1:
                        pending[len(row)] = (span(cell, "rowspan") - 1, cell)
                    row.append(cell)
            else:
                row.append(None)
        rows.append(row)
    return rows


def infobox_lines(table):
    lines = []
    for tr in table.find_all("tr"):
        if tr.find("table"):  # its nested rows are visited on their own
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        texts = [clean_text(c) for c in cells]
        if len(cells) == 2 and cells[0].name == "th" and all(texts):
            lines.append(f"{texts[0].rstrip(':')}: {texts[1]}")
        elif any(texts):
            lines.append(" | ".join(t for t in texts if t))
    return lines


def walk(node, out, state):
    """Append the plain-text lines of node to out. state["skip"] is the dropped heading level."""
    buffer = []

    def emit(line):
        if line and not state["skip"]:
            out.append(line)

    def flush():
        emit(" ".join("".join(buffer).split()))
        buffer.clear()

    for child in node.children:
        if isinstance(child, NavigableString):
            if not isinstance(child, PreformattedString):  # comments and the like
                buffer.append(str(child))
            continue
        if child.name in INLINE and not child.find(["table", "ul", "ol", "div", "p"]):
            buffer.append(child.get_text())
            continue
        flush()
        if child.name in HEADINGS:
            level, title = int(child.name[1]), clean_text(child)
            if state["skip"] and level <= state["skip"]:
                state["skip"] = 0
            if not state["skip"] and title.lower() in DROP_SECTIONS:
                state["skip"] = level
            marks = "=" * level
            emit(f"{marks} {title} {marks}")
        elif child.name == "table":
            layout = child.find("table") or (
                "wikitable" not in child.get("class", []) and child.find(["ul", "ol"]))
            if layout:  # roster templates and the like: read cell by cell
                for tr in own_rows(child):
                    for cell in tr.find_all(["th", "td"], recursive=False):
                        walk(cell, out, state)
            else:
                if child.caption:
                    emit(clean_text(child.caption))
                for row in grid(child):
                    texts = [clean_text(c) if c is not None else "" for c in row]
                    if any(texts):
                        emit(" | ".join(texts))
        elif child.name in ("ul", "ol"):
            for item in child.find_all("li", recursive=False):
                nested = [n.extract() for n in item.find_all(["ul", "ol"])
                          if n.find_parent(["ul", "ol"]) is child]
                text = clean_text(item)
                emit(f"- {text}" if text else "")
                for sub in nested:
                    wrapper = BeautifulSoup("<div></div>", "html.parser").div
                    wrapper.append(sub)
                    walk(wrapper, out, state)
        else:
            walk(child, out, state)
    flush()


def extract(html):
    """Return (infobox lines, full plain text) for one rendered page."""
    soup = BeautifulSoup(html, "html.parser")
    for junk in soup.select(JUNK):
        junk.extract()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["li", "p", "div"]):
        block.append("\n")
    box = soup.select_one("table.infobox")
    info = []
    if box:
        info = infobox_lines(box)
        box.extract()
    body = []
    walk(soup, body, {"skip": 0})
    return info, "\n".join(info + body)


def harvest(html):
    """Person-link candidates on a team-season page: {title: position hint or None}."""
    soup = BeautifulSoup(html, "html.parser")
    for junk in soup.select(".navbox, .reflist, .references, sup.reference"):
        junk.extract()
    found, done = {}, set()
    sections = {"h2": "", "h3": ""}

    def add(anchor, hint):
        title = link_title(anchor)
        if title and not re.search(r"\b(season|University|College|Conference)\b|^List of| football$", title):
            found[title] = found.get(title) or (None if hint == "other" else hint)
        done.add(id(anchor))

    for node in soup.find_all(["h2", "h3", "table", "a"]):
        if node.name in sections:
            sections[node.name] = clean_text(node)
            if node.name == "h2":
                sections["h3"] = ""
            continue
        if id(node) in done:
            continue
        relevant = re.search(r"roster|personnel|draft|player", " ".join(sections.values()), re.I)
        if node.name == "a":
            if relevant:
                add(node, None)
            continue
        labels = node.find_all(["b", "th", "dt"])
        groups = {pos_group(clean_text(b)) for b in labels
                  if re.search(r"backs|backers|receivers|linemen|ends|special teams", clean_text(b), re.I)}
        if not relevant and len(groups) < 3:
            continue
        rows = grid(node)
        column = header = None
        for index, row in enumerate(rows):
            names = [clean_text(c).lower().rstrip(".") if c is not None else "" for c in row]
            column = next((i for i, n in enumerate(names) if n in ("pos", "position")), None)
            if column is not None:
                header = index
                break
        if column is not None:
            for row in rows[header + 1:]:
                hint = pos_group(clean_text(row[column])) if column < len(row) and row[column] else None
                for cell in row:
                    for anchor in cell.find_all("a") if cell is not None else []:
                        add(anchor, hint)
        else:
            hint = None
            for item in node.find_all(["b", "th", "dt", "a"]):
                if item.name == "a":
                    add(item, hint)
                else:
                    group = pos_group(clean_text(item))
                    hint = group if group != "other" else None
        done.update(id(n) for n in node.find_all(["table", "a"]))
    return found


def table_links(html):
    """Every article linked from a table (honor pages)."""
    soup = BeautifulSoup(html, "html.parser")
    for junk in soup.select(".navbox, .reflist, .references, sup.reference"):
        junk.extract()
    titles = {link_title(a) for table in soup.find_all("table") for a in table.find_all("a")}
    return titles - {None}


def career_years(info, names, last_season):
    """NFL playing seasons listed in the infobox as "Team (1975-1987)"."""
    years = set()
    for line in info:
        if re.match(r"(As (a |an )?)?(head )?(coach|executive|administrator)|coaching|operations|front office", line, re.I):
            break
        teams = "|".join(map(re.escape, sorted(names)))
        for part in re.findall(rf"(?:{teams})[*†]?\s*\(([^)]*)\)", line):
            for start, end in re.findall(r"\b((?:19|20)\d\d)(?:\s*[–-]\s*((?:19|20)\d\d|present|\d\d))?", part):
                first = int(start)
                if not end:
                    last = first
                elif end == "present":
                    last = last_season
                elif len(end) == 2:
                    last = first // 100 * 100 + int(end)
                else:
                    last = int(end)
                years.update(range(first, last + 1))
    return years


# --- Sampling ---------------------------------------------------------------

def make_cells(titles, key, rng):
    """Group titles by key and shuffle each group, in a fixed order."""
    cells = {}
    for title in sorted(titles):
        cells.setdefault(key(title), []).append(title)
    for name in sorted(cells):
        rng.shuffle(cells[name])
    return cells


def draw(cells, take, done):
    """Round-robin over cells; a rejected title is replaced from the same cell."""
    emptied = []
    while cells and not done():
        for name in sorted(cells):
            if done():
                break
            queue = cells[name]
            while queue and not take(queue.pop()):
                pass
            if not queue:
                del cells[name]
                emptied.append(name)
    return emptied


def select_players(candidates, load, eras, per_era, star_cap, seed):
    """Pick players. candidates: {title: {"era", "pos", "honoree", "hof"}}.

    load(title, is_star, has_room) keeps the page and returns its real era, or None to reject.
    Returns (players per era, shortfalls).
    """
    rng = random.Random(seed)
    counts = {era: 0 for era in eras}
    stars = [0]

    def has_room(era):
        return era in counts and counts[era] < per_era

    def taker(is_star):
        def take(title):
            hint = candidates[title]["era"]
            if hint is not None and not has_room(hint):
                return False
            era = load(title, is_star, has_room)
            if era is None:
                return False
            counts[era] += 1
            stars[0] += is_star
            return True
        return take

    def cell_of(title):
        return str(candidates[title]["era"]), candidates[title]["pos"]

    def stars_full():
        return stars[0] >= star_cap

    honorees = [t for t, c in candidates.items() if c["honoree"]]
    hof = [t for t in honorees if candidates[t]["hof"]]
    draw(make_cells(hof, lambda t: "hof", rng), taker(True), stars_full)
    others = [t for t in honorees if not candidates[t]["hof"]]
    draw(make_cells(others, cell_of, rng), taker(True), stars_full)

    exhausted = []
    for era in eras:
        pool = [t for t, c in candidates.items() if not c["honoree"] and c["era"] == era]
        emptied = draw(make_cells(pool, lambda t: candidates[t]["pos"], rng), taker(False),
                       lambda: counts[era] >= per_era)
        exhausted += [f"{era}/{pos}" for pos in emptied]
    short = {era: per_era - n for era, n in counts.items() if n < per_era}
    return counts, {"players_by_era": short, "exhausted_cells": exhausted}


# --- Pipeline ---------------------------------------------------------------

class Corpus:
    def __init__(self, config, data_dir, smoke):
        self.config, self.smoke = config, smoke
        self.data_dir = Path(data_dir)
        self.pages_dir = self.data_dir / "pages"
        self.client = Client(self.data_dir, config["min_interval_s"])
        self.eras = list(config["eras"])
        franchises = config["franchises"]
        self.names = {n for f in franchises for n in f["names"]}
        ambiguous = set(config["ambiguous_names"])
        self.categories = {f"{n} players" for n in self.names - ambiguous}
        self.categories |= {c for f in franchises for c in f.get("categories", [])}
        self.records = {}  # page_id -> article_type, for this run
        self.failures = self.in_a_row = self.done = 0

    def safely(self, label, function, *args):
        """Run one fetch; a failure is counted, not fatal (unless nothing works)."""
        try:
            result = function(*args)
        except Exception as error:
            self.failures += 1
            self.in_a_row += 1
            print(f"FAILED {label}: {type(error).__name__}: {error}", flush=True)
            if self.in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise RuntimeError(f"{self.in_a_row} failures in a row, stopping.") from error
            return None
        self.in_a_row = 0
        return result

    def era_of(self, year):
        if year is None:
            return None
        return next(era for era, last in self.config["eras"].items() if year <= last)

    def save(self, page, meta, extracted=None):
        """Write one record. Text is not rebuilt if this extractor version already wrote it."""
        path = self.pages_dir / f"{page['page_id']}.json"
        old = None
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                if old["extractor_version"] != EXTRACTOR_VERSION or old["revision_id"] != page["revision_id"]:
                    old = None
            except (ValueError, KeyError):
                old = None
        if old:
            record = {**old, **meta}
        else:
            text = (extracted or extract(page["html"]))[1]
            record = {
                "page_id": page["page_id"], "title": page["title"], "revision_id": page["revision_id"],
                "url": "https://en.wikipedia.org/wiki/" + quote(page["title"].replace(" ", "_")),
                "pulled_at": page["pulled_at"], "sport": "nfl", "source": "wikipedia", "source_tier": 3,
                "article_type": None, "era": None, "position": None, "is_star": None,
                "pageviews_12m": None, "fame_tier": None, "words": len(text.split()), "text": text,
                "extractor_version": EXTRACTOR_VERSION, **meta,
            }
        if record != old:
            write_atomic(path, json.dumps(record, ensure_ascii=False).encode("utf-8"))
        self.records[page["page_id"]] = meta["article_type"]
        self.done += 1
        if self.done % 100 == 0:
            print(f"{self.done} pages processed", flush=True)

    def page(self, title, article_type, year=None):
        """Fetch and save one non-player page. Returns the parsed page or None."""
        def work():
            page = self.client.parse(title)
            if page and page["page_id"] not in self.records:
                if len(self.records) < self.config["caps"]["total"]:
                    self.save(page, {"article_type": article_type, "era": self.era_of(year)})
            return page
        return self.safely(title, work)

    def seed_pages(self):
        """Fetch all non-player pages. Returns (honorees, roster candidates)."""
        config, smoke = self.config, self.config["smoke"]
        first, last = config["season_start"], config["season_end"]
        franchises = config["franchises"]
        seasons = range(first, last + 1)
        all_pro = seasons
        pro_bowl = [(f"{y} Pro Bowl", y) for y in range(1939, last + 2)]
        pro_bowl += [(f"{y} Pro Bowl Games", y) for y in range(2023, last + 2)]
        records = config["record_pages"]
        if self.smoke:
            seasons, all_pro, pro_bowl = smoke["seasons"], [smoke["all_pro_year"]], []
            franchises = [f for f in franchises if f["page"] == smoke["franchise"]]
            records = records[:1]

        for year in seasons:
            self.page(f"{year} NFL season", "season", year)
        for title in records:
            self.page(title, "list")

        honorees = {}  # link title -> {"years", "hof"}
        honor_pages = [] if self.smoke else [(config["hof_page"], None, None)]
        honor_pages += [(f"{y} All-Pro Team", y, y) for y in all_pro]
        honor_pages += [(title, y - 1, y - 1) for title, y in pro_bowl]
        for title, page_year, season in honor_pages:
            page = self.page(title, "list", page_year)
            for name in table_links(page["html"]) if page else []:
                info = honorees.setdefault(name, {"years": set(), "hof": False})
                info["years"] |= {season} if season else set()
                info["hof"] |= title == config["hof_page"]

        team_seasons = {}  # title -> year
        for franchise in franchises:
            self.page(franchise["page"], "franchise")
            page = self.page(f"List of {franchise['page']} seasons", "list")
            if not page:
                continue
            soup = BeautifulSoup(page["html"], "html.parser")
            for anchor in soup.find_all("a"):
                title = link_title(anchor) or ""
                match = re.match(r"(\d{4}) (.+?)(?: \([^)]*\))? season$", title)
                if match and match[2] in franchise["names"] and first <= int(match[1]) <= last:
                    team_seasons[title] = int(match[1])
        if self.smoke:
            wanted = smoke["team_season_years"]
            team_seasons = {t: y for t, y in team_seasons.items() if y in wanted}
        print(f"{len(team_seasons)} team-season pages listed", flush=True)

        candidates = {}  # link title -> {"years", "pos"}
        for title, year in sorted(team_seasons.items()):
            page = self.page(title, "team_season", year)
            for name, hint in harvest(page["html"]).items() if page else []:
                info = candidates.setdefault(name, {"years": set(), "pos": None})
                info["years"].add(year)
                info["pos"] = info["pos"] or hint
        return honorees, candidates

    def screen(self, titles):
        """Resolve redirects and categories. Returns ({asked: canonical}, {canonical: categories})."""
        titles = sorted(t for t in titles if "|" not in t)
        aliases, categories = {}, {}
        for start in range(0, len(titles), 50):
            batch = titles[start:start + 50]

            def work():
                moved, found = {}, {}
                for query in self.client.query_all(titles="|".join(batch), prop="categories",
                                                   redirects=1, cllimit="max", clshow="!hidden"):
                    for step in query.get("normalized", []) + query.get("redirects", []):
                        moved[step["from"]] = step["to"]
                    for page in query.get("pages", []):
                        names = found.setdefault(page["title"], set())
                        names.update(c["title"].split(":", 1)[1] for c in page.get("categories", []))
                return moved, found

            moved, found = self.safely(f"pre-screen batch at {start}", work) or ({}, {})
            for title in batch:
                target = title
                for _ in range(3):
                    target = moved.get(target, target)
                if target in found:
                    aliases[title] = target
                    categories[target] = found[target]
            if start and start % 5000 == 0:
                print(f"screened {start} of {len(titles)} names", flush=True)
        return aliases, categories

    def category_members(self):
        """Members of every historical "<team> players" category."""
        names = sorted(self.categories)
        limit = "max"
        if self.smoke:
            names = [f"{self.config['smoke']['franchise']} players"]
            limit = self.config["smoke"]["category_members"]
        members = set()
        for name in names:
            def work():
                found = set()
                for query in self.client.query_all(list="categorymembers", cmtitle=f"Category:{name}",
                                                   cmnamespace=0, cmlimit=limit):
                    found.update(m["title"] for m in query.get("categorymembers", []))
                    if self.smoke:
                        break
                return found
            members |= self.safely(name, work) or set()
        return members

    def build_candidates(self, honorees, roster, per_era):
        """Screened players with merged aliases: {title: era, pos, years, honoree, hof}."""
        players = {}

        def add(titles):
            aliases, categories = self.screen(titles)
            for asked, title in aliases.items():
                cats = categories[title]
                if not cats & self.categories:
                    continue
                player = players.setdefault(title, {"years": set(), "pos": "other", "birth": None,
                                                    "honoree": False, "hof": False, "hint": None})
                seen, honor = roster.get(asked), honorees.get(asked)
                if seen:
                    player["years"] |= seen["years"]
                    player["hint"] = player["hint"] or seen["pos"]
                if honor:
                    player["years"] |= honor["years"]
                    player["honoree"], player["hof"] = True, player["hof"] or honor["hof"]
                groups = {pos_group(c) for c in cats if "football" in c.lower()}
                order = [group for group, _ in POSITION_PATTERNS if group in groups]
                player["pos"] = order[0] if order else player["hint"] or "other"
                births = [int(c[:4]) for c in cats if re.fullmatch(r"\d{4} births", c)]
                player["birth"] = births[0] if births else player["birth"]

        def era_hint(player):
            if player["years"]:
                return self.era_of(statistics.median_low(player["years"]))
            return self.era_of(player["birth"] + 26) if player["birth"] else None

        add(set(honorees) | set(roster))
        oldest = self.eras[0]
        if sum(era_hint(p) == oldest for p in players.values()) < 2 * per_era:
            print("adding team categories to fill the oldest era", flush=True)
            add(self.category_members() - set(honorees) - set(roster))
        for player in players.values():
            player["era"] = era_hint(player)
        return players

    def load_player(self, players, loaded, title, is_star, has_room):
        """Fetch one selected player. Returns the real era, or None if the page is not usable."""
        def work():
            page = self.client.parse(title)
            if not page or page["page_id"] in self.records or not set(page["categories"]) & self.categories:
                return None
            info, text = extract(page["html"])
            candidate = players[title]
            years = career_years(info, self.names, self.config["season_end"]) or candidate["years"]
            if years:
                year = statistics.median_low(years)
            else:
                year = candidate["birth"] + 26 if candidate["birth"] else None
            era = self.era_of(year)
            if not has_room(era):
                return None
            listed = next((line.split(":", 1)[1] for line in info if line.startswith("Position")), "")
            position = pos_group(listed)
            if position == "other":
                position = candidate["pos"]
            self.save(page, {"article_type": "player", "era": era, "position": position,
                             "is_star": is_star}, (info, text))
            loaded[page["page_id"]] = page["title"]
            return era
        return self.safely(title, work)

    def add_pageviews(self, loaded):
        window = self.config["pageviews"]
        views = {}
        for number, (page_id, title) in enumerate(sorted(loaded.items()), 1):
            views[page_id] = self.safely(f"pageviews {title}", self.client.pageviews,
                                         title, window["start"], window["end"])
            if number % 100 == 0:
                print(f"pageviews {number} of {len(loaded)}", flush=True)
        ranked = sorted((p for p in views if views[p] is not None), key=lambda p: (-views[p], p))
        tiers = {p: ("high", "mid", "low")[i * 3 // len(ranked)] for i, p in enumerate(ranked)}
        tiers.update(self.config.get("fame_tier_overrides", {}))  # after ranking: nobody else moves
        for page_id in loaded:
            path = self.pages_dir / f"{page_id}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            update = {"pageviews_12m": views[page_id], "fame_tier": tiers.get(page_id)}
            if any(record[k] != v for k, v in update.items()):
                write_atomic(path, json.dumps({**record, **update}, ensure_ascii=False).encode("utf-8"))

    def run(self):
        caps = self.config["caps"]
        per_era, star_cap = caps["per_era"], caps["stars"]
        if self.smoke:
            per_era, star_cap = self.config["smoke"]["per_era"], self.config["smoke"]["stars"]
        honorees, roster = self.seed_pages()
        budget = min(caps["players"], caps["total"] - len(self.records))
        per_era = min(per_era, budget // len(self.eras))
        players = self.build_candidates(honorees, roster, per_era)
        print(f"{len(players)} screened players, {sum(p['honoree'] for p in players.values())} honorees",
              flush=True)

        loaded = {}
        counts, shortfalls = select_players(
            players, lambda *args: self.load_player(players, loaded, *args),
            self.eras, per_era, star_cap, self.config["seed"])
        self.add_pageviews(loaded)

        types = {}
        for article_type in self.records.values():
            types[article_type] = types.get(article_type, 0) + 1
        return {"pages": len(self.records), "by_type": types, "players_by_era": counts,
                "failures": self.failures}, shortfalls


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the NFL Wikipedia corpus.")
    parser.add_argument("--smoke", action="store_true", help="about 40 pages")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "wikipedia")
    parser.add_argument("--force", action="store_true", help="run even if complete.json exists")
    args = parser.parse_args(argv)

    config = load_config()
    config_hash = hashlib.sha1(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
    marker = args.data_dir / "complete.json"
    if marker.exists() and not args.force:
        old = json.loads(marker.read_text(encoding="utf-8"))
        same = (old["config_hash"], old["extractor_version"]) == (config_hash, EXTRACTOR_VERSION)
        note = "" if same else " (built with a different config or extractor)"
        print(f"Corpus already complete{note}. Use --force to run again.", flush=True)
        return

    corpus = Corpus(config, args.data_dir, args.smoke)
    counts, shortfalls = corpus.run()
    print("counts:", json.dumps(counts), flush=True)
    print("shortfalls:", json.dumps(shortfalls), flush=True)
    if corpus.failures:
        print("Some requests failed. Run again to retry them; complete.json was not written.", flush=True)
    elif not args.smoke:
        done = {"config_hash": config_hash, "extractor_version": EXTRACTOR_VERSION, "counts": counts,
                "shortfalls": shortfalls, "page_ids": sorted(corpus.records)}
        write_atomic(marker, json.dumps(done).encode("utf-8"))


if __name__ == "__main__":
    main()
