"""Add current-NFL Wikipedia pages to the frozen v1 corpus.

    python -m src.corpus.wikipedia_v2 [--smoke N] [--data-dir PATH] [--v1-dir PATH] [--force]

v1 pages are never refetched or rewritten. Every response is disk-cached by the Client, and
complete_v2.json marks a finished run (its page_ids are the new pages only).
"""

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.corpus import wikipedia
from src.corpus.wikipedia import ROOT, Corpus, career_years, extract, pos_group, write_atomic

CONFIG_V2_PATH = ROOT / "configs" / "corpus_v2.yaml"
CSV_COLUMNS = ["gsis_id", "name", "position", "team", "status", "page_id", "rule_or_reason"]
FOOTBALL_CATEGORY = re.compile(r"^American football |^National Football League|^NFL ")
SUFFIX = re.compile(r"[\s,]+(Jr|Sr|II|III|IV|V)\.?$")
# Later stages of the pipeline explain a failure better than earlier ones.
REASON_ORDER = ["no_candidate_page", "disambiguation", "no_football_category", "name_mismatch",
                "birth_year_mismatch", "infobox_not_nfl", "fetch_failed"]


def _name_words(text):
    """Lowercase letters-only words of a name, without a parenthetical or a generational suffix."""
    text = re.sub(r"\([^)]*\)", " ", text)
    text = SUFFIX.sub("", text.strip())
    return re.sub(r"[^a-z\s-]", "", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
                  .replace("-", " ")).split()


def name_compatible(roster_name, title):
    """Search hits are free text, so the page title must still look like the rostered name: same last name, same first letter."""
    mine, theirs = _name_words(roster_name), _name_words(title)
    return bool(mine and theirs and mine[-1] in theirs and mine[0][0] == theirs[0][0])


def load_config_v2(path=CONFIG_V2_PATH):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --- Names ------------------------------------------------------------------

def load_names(config):
    """Unique players on the 2025 and 2026 rosters and in the 2024-2026 drafts."""
    import nflreadpy

    rosters = nflreadpy.load_rosters(config["rosters_seasons"]).to_pandas()
    picks = nflreadpy.load_draft_picks(config["draft_seasons"]).to_pandas()
    return merge_names(rosters.to_dict("records"), picks.to_dict("records"))


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def merge_names(roster_rows, pick_rows):
    """Players keyed by gsis id (pfr id when gsis is missing), one entry each, sorted by key."""
    players, pfr_to_key = {}, {}
    for row in sorted(roster_rows, key=lambda r: (r["season"], r.get("week") or 0)):
        pfr = _text(row.get("pfr_id"))
        key = _text(row.get("gsis_id")) or (f"pfr:{pfr}" if pfr else None)
        name = _text(row.get("full_name"))
        if not key or not name:
            continue
        birth = str(row.get("birth_date") or "")[:4]
        old = players.get(key, {})
        players[key] = {"key": key, "name": name, "position": _text(row.get("position")) or old.get("position"),
                        "team": _text(row.get("team")) or old.get("team"),
                        "birth_year": int(birth) if birth.isdigit() else old.get("birth_year"),
                        "years": old.get("years", set()) | {int(row["season"])}}
        if pfr:
            pfr_to_key[pfr] = key
    for row in pick_rows:
        pfr = _text(row.get("pfr_player_id"))
        key = _text(row.get("gsis_id")) or pfr_to_key.get(pfr) or (f"pfr:{pfr}" if pfr else None)
        name = _text(row.get("pfr_player_name"))
        if not key or not name:
            continue
        old = players.get(key)
        if old:
            old["years"].add(int(row["season"]))
            continue
        players[key] = {"key": key, "name": name, "position": _text(row.get("position")),
                        "team": _text(row.get("team")), "birth_year": None, "years": {int(row["season"])}}
    return [players[k] for k in sorted(players)]


# --- Resolution -------------------------------------------------------------

def candidate_titles(name, position, words):
    """(title, rule) pairs, most likely first."""
    variants = [name]
    plain = SUFFIX.sub("", name)
    if plain != name:
        variants.append(plain)
    word = words.get((position or "").upper())
    out = []
    for variant in variants:
        out.append((variant, "exact"))
        out.append((f"{variant} (American football)", "american_football"))
        if word:
            out.append((f"{variant} ({word})", "position_word"))
    return out


class Resolver:
    def __init__(self, client, config, football_categories, franchise_names):
        self.client, self.config = client, config
        self.categories = football_categories
        self.franchise_names = franchise_names
        self.pages = {}  # title asked -> {"page_id", "title", "categories", "disambiguation"} or None

    def lookup(self, titles):
        """Fetch categories and disambiguation flags for titles not yet looked up."""
        titles = sorted({t for t in titles if "|" not in t and t not in self.pages})
        size = self.config["batch_size"]
        for start in range(0, len(titles), size):
            batch = titles[start:start + size]
            moved, found = {}, {}
            for query in self.client.query_all(titles="|".join(batch), prop="categories|pageprops",
                                               ppprop="disambiguation", redirects=1, cllimit="max",
                                               clshow="!hidden"):
                for step in query.get("normalized", []) + query.get("redirects", []):
                    moved[step["from"]] = step["to"]
                for page in query.get("pages", []):
                    if page.get("missing") or page.get("invalid"):
                        continue
                    entry = found.setdefault(page["title"], {
                        "page_id": page["pageid"], "title": page["title"], "categories": set(),
                        "disambiguation": False})
                    entry["categories"].update(c["title"].split(":", 1)[1] for c in page.get("categories", []))
                    entry["disambiguation"] |= "disambiguation" in page.get("pageprops", {})
            for title in batch:
                target = title
                for _ in range(3):
                    target = moved.get(target, target)
                self.pages[title] = found.get(target)

    def search(self, name):
        found = []
        for query in self.client.query_all(list="search", srsearch=f"{name} American football",
                                           srlimit=self.config["search_limit"], srnamespace=0):
            found += [hit["title"] for hit in query.get("search", [])]
            break
        return found[:self.config["search_limit"]]

    def football_page(self, page):
        return any(FOOTBALL_CATEGORY.match(c) or c in self.categories for c in page["categories"])

    def judge(self, title, birth_year):
        """None if the page at title is acceptable, else a reason."""
        page = self.pages.get(title)
        if page is None:
            return "no_candidate_page"
        if page["disambiguation"]:
            return "disambiguation"
        if not self.football_page(page):
            return "no_football_category"
        if birth_year and not any(f"{y} births" in page["categories"] for y in (birth_year - 1, birth_year, birth_year + 1)):
            return "birth_year_mismatch"
        return None

    def infobox_ok(self, page_html):
        info, _ = extract(page_html)
        if any(line.startswith("Position") for line in info):
            return True
        return any(name in line for line in info for name in self.franchise_names)

    def resolve(self, player, parse_page, v1_ids):
        """Return (status, page, rule_or_reason). page is parse_page's result for new pages."""
        words = self.config["position_words"]
        reasons, tried = [], set()
        stages = [("titles", candidate_titles(player["name"], player["position"], words)), ("search", None)]
        for stage, candidates in stages:
            if stage == "search":
                found = self.search(player["name"])
                self.lookup(found)
                candidates = [(t, "search") for t in found]
            for title, rule in candidates:
                if stage == "search" and not name_compatible(player["name"], title):
                    reasons.append("name_mismatch")
                    continue
                reason = self.judge(title, player["birth_year"])
                if reason:
                    reasons.append(reason)
                    continue
                page = self.pages[title]
                if page["page_id"] in tried:
                    continue
                tried.add(page["page_id"])
                off_by_one = player["birth_year"] and f"{player['birth_year']} births" not in page["categories"]
                if off_by_one and stage == "search":
                    reasons.append("birth_year_mismatch")
                    continue
                if off_by_one:
                    rule += "+birth_year_off_by_one"  # nflverse birth dates differ from Wikipedia by a year for some players
                if page["page_id"] in v1_ids:
                    return "resolved_v1", {"page_id": page["page_id"]}, rule
                parsed = parse_page(page["title"])
                if parsed is None or not self.infobox_ok(parsed["html"]):
                    reasons.append("infobox_not_nfl")
                    continue
                return "resolved", parsed, rule
        # A name with no real page at all is the common case; keep the most informative reason.
        best = max(reasons, key=REASON_ORDER.index) if reasons else "no_candidate_page"
        return "unresolved", None, best


# --- Fame tier --------------------------------------------------------------

def fame_cut_points(v1_dir, v1_ids):
    """(high_cut, mid_cut): the lowest v1 pageview count in each tier."""
    low = {"high": None, "mid": None}
    for page_id in v1_ids:
        record = json.loads((Path(v1_dir) / "pages" / f"{page_id}.json").read_text(encoding="utf-8"))
        views, tier = record.get("pageviews_12m"), record.get("fame_tier")
        if record.get("article_type") == "player" and tier in low and views is not None:
            low[tier] = views if low[tier] is None else min(low[tier], views)
    if None in low.values():
        raise SystemExit(f"v1 has no pageview data for tier(s): {[t for t, v in low.items() if v is None]}")
    return low["high"], low["mid"]


def fame_tier(views, cuts):
    high, mid = cuts
    if views is None:
        return "low"
    return "high" if views >= high else "mid" if views >= mid else "low"


# --- Build ------------------------------------------------------------------

class BuildV2:
    def __init__(self, config, config_v2, data_dir, v1_dir, client=None):
        self.config, self.config_v2 = config, config_v2
        self.data_dir, self.v1_dir = Path(data_dir), Path(v1_dir)
        self.corpus = Corpus(config, self.data_dir, False)
        if client is not None:
            self.corpus.client = client
        self.client = self.corpus.client
        v1_marker = self.v1_dir / "complete.json"
        self.v1_ids = set(json.loads(v1_marker.read_text(encoding="utf-8"))["page_ids"])
        self.cuts = None
        self.failures = []
        self.new_ids = set()
        self.context_log = {}

    def parse_page(self, title):
        try:
            return self.client.parse(title)
        except Exception as error:
            self.failures.append(f"parse {title}: {type(error).__name__}")
            return None

    def existing(self, page_id):
        path = self.corpus.pages_dir / f"{page_id}.json"
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
        return record if record.get("extractor_version") == wikipedia.EXTRACTOR_VERSION else None

    def views(self, title):
        window = self.config["pageviews"]
        try:
            return self.client.pageviews(title, window["start"], window["end"])
        except Exception as error:
            self.failures.append(f"pageviews {title}: {type(error).__name__}")
            return None

    def save_player(self, player, page):
        if page["page_id"] in self.v1_ids:
            raise AssertionError(f"refusing to rewrite v1 page {page['page_id']}")
        if self.existing(page["page_id"]):
            self.new_ids.add(page["page_id"])
            return
        info, text = extract(page["html"])
        years = career_years(info, self.corpus.names, self.config["season_end"]) or player["years"]
        if years:
            year = statistics.median_low(years)
        else:
            year = player["birth_year"] + 26 if player["birth_year"] else None
        listed = next((line.split(":", 1)[1] for line in info if line.startswith("Position")), "")
        position = pos_group(listed)
        if position == "other":
            position = pos_group(player["position"] or "")
        views = self.views(page["title"])
        self.corpus.save(page, {"article_type": "player", "era": self.corpus.era_of(year),
                                "position": position, "is_star": False, "pageviews_12m": views,
                                "fame_tier": fame_tier(views, self.cuts)}, (info, text))
        self.new_ids.add(page["page_id"])

    def resolve_players(self, players):
        resolver = Resolver(self.client, self.config_v2, self.corpus.categories, self.corpus.names)
        titles = [t for p in players for t, _ in candidate_titles(
            p["name"], p["position"], self.config_v2["position_words"])]
        try:
            resolver.lookup(titles)
        except Exception as error:
            self.failures.append(f"title batch: {type(error).__name__}: {error}")
        rows, by_page = [], {}
        for number, player in enumerate(players, 1):
            try:
                status, page, why = resolver.resolve(player, self.parse_page, self.v1_ids)
            except Exception as error:
                self.failures.append(f"resolve {player['name']}: {type(error).__name__}: {error}")
                status, page, why = "unresolved", None, "fetch_failed"
            if status == "resolved":
                if page["page_id"] not in by_page:
                    self.save_player(player, page)
                    by_page[page["page_id"]] = True
            rows.append({"gsis_id": player["key"], "name": player["name"], "position": player["position"] or "",
                         "team": player["team"] or "", "status": status,
                         "page_id": page["page_id"] if page else "", "rule_or_reason": why})
            if number % 100 == 0:
                print(f"{number} of {len(players)} names resolved", flush=True)
        return rows

    def add_top_viewed(self, titles):
        """Keep the most-viewed players whatever the v1 star cap decided. Returns {title: status}."""
        resolver = Resolver(self.client, self.config_v2, self.corpus.categories, self.corpus.names)
        resolver.lookup(titles)
        log = {}
        for title in titles:
            reason = resolver.judge(title, None)
            if reason:
                log[title] = reason
                continue
            page = resolver.pages[title]
            if page["page_id"] in self.v1_ids:
                log[title] = "already_in_v1"
                continue
            parsed = self.parse_page(page["title"])
            if parsed is None or not resolver.infobox_ok(parsed["html"]):
                log[title] = "infobox_not_nfl"
                continue
            self.save_player({"name": title, "position": None, "birth_year": None, "years": set()}, parsed)
            log[title] = "added"
        return log

    def context_pages(self, smoke):
        probes = [{"title": f"{year} {f['page']} season", "type": "team_season", "year": year}
                  for year in self.config_v2["team_season_years"] for f in self.config["franchises"]]
        probes += self.config_v2["context_pages"]
        if smoke:
            probes = probes[:3]
        for probe in probes:
            try:
                page = self.client.parse(probe["title"])
            except Exception as error:
                self.failures.append(f"parse {probe['title']}: {type(error).__name__}")
                continue
            if page is None:
                self.context_log[probe["title"]] = "missing_page"
            elif page["page_id"] in self.v1_ids:
                self.context_log[probe["title"]] = "already_in_v1"
            elif page["page_id"] in self.new_ids:
                self.context_log[probe["title"]] = "duplicate_of_new_page"
            else:
                if not self.existing(page["page_id"]):
                    self.corpus.save(page, {"article_type": probe["type"],
                                            "era": self.corpus.era_of(probe["year"])})
                self.new_ids.add(page["page_id"])
                self.context_log[probe["title"]] = "added"

    def run(self, players, smoke=False):
        self.cuts = fame_cut_points(self.v1_dir, self.v1_ids)
        rows = self.resolve_players(players)
        self.context_pages(smoke)
        return sorted(rows, key=lambda r: (r["gsis_id"], r["name"]))


def write_resolution(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def top_viewed_titles(config_v2, root=ROOT):
    """The must_include_top_viewed most-viewed titles from the saved pageview ranking."""
    with open(root / config_v2["top_viewed"]["file"], encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row["title"] for row in rows[:config_v2["must_include_top_viewed"]]]


def add_top_viewed_to_marker(build, marker):
    """Add the must-include pages to a finished v2 run: new page ids go into complete_v2.json."""
    done = json.loads(marker.read_text(encoding="utf-8"))
    build.cuts = fame_cut_points(build.v1_dir, build.v1_ids)
    log = build.add_top_viewed(top_viewed_titles(build.config_v2))
    if build.failures:
        raise SystemExit(f"{len(build.failures)} requests failed, marker not changed: {build.failures[:3]}")
    done["page_ids"] = sorted(set(done["page_ids"]) | build.new_ids)
    done["top_viewed"] = dict(sorted(log.items()))
    write_atomic(marker, json.dumps(done).encode("utf-8"))
    return log


def summarize(rows, build):
    status = {}
    for row in rows:
        status[row["status"]] = status.get(row["status"], 0) + 1
    reasons = {}
    for row in rows:
        if row["status"] == "unresolved":
            reasons[row["rule_or_reason"]] = reasons.get(row["rule_or_reason"], 0) + 1
    added = sum(v == "added" for v in build.context_log.values())
    return {"names": len(rows), "status": status, "unresolved_reasons": reasons, "new_pages": len(build.new_ids),
            "context_added": added, "context_not_added": len(build.context_log) - added}


def main(argv=None, client=None, names=None):
    parser = argparse.ArgumentParser(description="Add current-NFL pages to the Wikipedia corpus.")
    parser.add_argument("--smoke", type=int, default=0, metavar="N", help="resolve only N names")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "wikipedia")
    parser.add_argument("--v1-dir", type=Path, default=ROOT / "data" / "raw" / "wikipedia")
    parser.add_argument("--force", action="store_true", help="run even if complete_v2.json exists")
    parser.add_argument("--top-viewed", action="store_true",
                        help="add the must-include most-viewed players to a finished v2 corpus and stop")
    args = parser.parse_args(argv)

    marker = args.data_dir / "complete_v2.json"
    if args.top_viewed:
        config, config_v2 = wikipedia.load_config(), load_config_v2()
        build = BuildV2(config, config_v2, args.data_dir, args.v1_dir, client)
        log = add_top_viewed_to_marker(build, marker)
        print("top viewed:", json.dumps({s: sum(v == s for v in log.values()) for s in sorted(set(log.values()))}),
              flush=True)
        return log
    if marker.exists() and not args.force:
        print("Corpus v2 already complete. Use --force to run again.", flush=True)
        return None
    config, config_v2 = wikipedia.load_config(), load_config_v2()
    started = datetime.now(timezone.utc)
    players = names if names is not None else load_names(config_v2)
    if args.smoke:
        players = sorted(random.Random(config["seed"]).sample(players, min(args.smoke, len(players))),
                         key=lambda p: p["key"])
    build = BuildV2(config, config_v2, args.data_dir, args.v1_dir, client)
    rows = build.run(players, smoke=bool(args.smoke))
    csv_path = args.data_dir / "corpus_v2_resolution.csv" if args.smoke else ROOT / "data" / "corpus_v2_resolution.csv"
    write_resolution(csv_path, rows)
    counts = summarize(rows, build)
    print("counts:", json.dumps(counts), flush=True)
    if build.failures:
        print(f"{len(build.failures)} requests failed. Run again to retry them; complete_v2.json was not written.",
              flush=True)
    elif not args.smoke:
        done = {"as_of": started.date().isoformat(), "started_at": started.isoformat(timespec="seconds"),
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "page_ids": sorted(build.new_ids), "counts": counts, "failures": [],
                "fame_cut_points": {"high_cut": build.cuts[0], "mid_cut": build.cuts[1]},
                "config_hash": hashlib.sha1(json.dumps(config_v2, sort_keys=True).encode()).hexdigest(),
                "context": dict(sorted(build.context_log.items()))}
        write_atomic(marker, json.dumps(done).encode("utf-8"))
    return counts


if __name__ == "__main__":
    main()
