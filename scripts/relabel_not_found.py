"""Relabel dev not_found claims that the stat tables settle. Makes no model calls.

Usage:
  relabel_not_found.py                  dry run: print what would change
  relabel_not_found.py --db COPY        read a copy of cache/stats/nfl.duckdb
  relabel_not_found.py --write          rewrite data/evals/dev.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evals.core import SEASONS, read_csv  # noqa: E402
from src.evals.other import UNRECORDED as UNRECORDED_WORDING  # noqa: E402
from src.evals.stat import FRAMES, STATS, WEEK_FRAMES  # noqa: E402
from src.stats.build import FIRST_CONTACT_SEASON, UNRECORDED  # noqa: E402

DEV = ROOT / "data" / "evals" / "dev.jsonl"
LINKS = ROOT / "data" / "evals" / "nflverse_links.csv"
DB = ROOT / "cache" / "stats" / "nfl.duckdb"
FIRST_SEASON = SEASONS[0]
CONTACT = "yards_after_contact"
METHOD = "table_rule"
NUMBER = r"(?P<value>\d[\d,]*(?:\.\d+)?)"
PHRASES = {column: phrase for column, (_, phrase, _) in STATS.items()}
PHRASES[CONTACT] = next(phrase for wordings in UNRECORDED_WORDING.values() for phrase, *_ in wordings
                        if "after contact" in phrase)


def _pattern(frame, phrase):
    parts = {"{name}": r"(?P<name>.+?)", "{season}": r"(?P<season>\d{4})", "{week}": r"(?P<week>\d{1,2})",
             "{phrase}": re.escape(phrase).replace(r"\{\}", NUMBER)}
    return re.compile("".join(parts.get(p, re.escape(p)) for p in re.split(r"(\{\w+\})", frame)))


# Whole-sentence matches, so a longer wording such as "of 40 or more yards" is never read as the plain stat.
PATTERNS = [(column, _pattern(frame, phrase)) for column, phrase in PHRASES.items()
            for frame in (*FRAMES, *WEEK_FRAMES)]


def parse(text):
    """{name, column, value, season, week} read from a templated claim, or None."""
    for column, pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            found = match.groupdict()
            return {"name": found["name"], "column": column, "value": float(found["value"].replace(",", "")),
                    "season": int(found["season"]), "week": int(found["week"]) if found.get("week") else None}
    return None


def load_links(path=LINKS):
    return {int(r["page_id"]): r["player_id"] for r in read_csv(path)}


def player_of(claim, said, con, links):
    linked = {links[i] for i in claim["page_ids"] if i in links}
    if not linked:
        linked = {r[0] for r in con.execute("SELECT DISTINCT player_id FROM player_season "
                                            "WHERE player_name = ? AND season = ?",
                                            [said["name"], said["season"]]).fetchall()}
    return linked.pop() if len(linked) == 1 else None


def recorded(column, season):
    if season < FIRST_SEASON or (column == CONTACT and season < FIRST_CONTACT_SEASON):
        return False
    first, last = UNRECORDED.get(column, (0, -1))
    return not first <= season <= last


def rows(con, table, column, player_id, season, week=None):
    sql = f"SELECT {column} FROM {table} WHERE player_id = ? AND season = ?"
    values = [player_id, season]
    if week is not None:
        sql, values = sql + " AND week = ?", [*values, week]
    return [r[0] for r in con.execute(sql, values).fetchall()]


def settle(claim, con, links):
    """The new label with its evidence, or None when no table row settles the claim."""
    said = parse(claim["text"])
    if claim["label"] != "not_found" or not said or not recorded(said["column"], said["season"]):
        return None
    column, season, week, value = said["column"], said["season"], said["week"], said["value"]
    player_id = player_of(claim, said, con, links)
    # player_week carries no yards after contact
    if player_id is None or (week is not None and column == CONTACT):
        return None
    ref = {"type": "stat", "table": "player_stats_reg", "player_id": player_id, "season": season}
    weekly = rows(con, "player_week", column, player_id, season, week) if week is not None else []
    if weekly:
        if len(weekly) != 1 or weekly[0] is None:
            return None
        truth = weekly[0]
        label = "supported" if truth == value else "contradicted"
        ref = {**ref, "table": "player_stats_week", "week": week}
    else:
        total = rows(con, "player_season", column, player_id, season)
        if len(total) != 1 or total[0] is None:
            return None
        truth = total[0]
        if week is None:
            label = "supported" if truth == value else "contradicted"
        elif truth < value:
            label = "contradicted"
        else:
            return None
    return {"label": label, "ref": {**ref, "column": column}, "truth": truth, **said, "player_id": player_id}


def relabel(text, con, links):
    """(new file text, changes). Lines that do not change are kept byte for byte."""
    out, changes = [], []
    for line in text.split("\n"):
        claim = json.loads(line) if line.strip() else None
        found = settle(claim, con, links) if claim else None
        if found:
            claim.update(label=found["label"], label_method=METHOD, gold_evidence=[found["ref"]])
            # the same serialization as src.evals.core.write_jsonl
            line = json.dumps(claim, ensure_ascii=False)
            changes.append({"claim_id": claim["claim_id"], **found})
        out.append(line)
    return "\n".join(out), changes


def checked_path(path):
    path = Path(path).resolve()
    if path.name.lower() == "test.jsonl":
        raise SystemExit("refusing to open the test split")
    if path != DEV.resolve():
        raise SystemExit(f"only {DEV} can be relabelled")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=DEV)
    parser.add_argument("--db", default=DB)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    path = checked_path(args.path)
    text = path.read_bytes().decode("utf-8")
    with duckdb.connect(str(args.db), read_only=True) as con:
        new, changes = relabel(text, con, load_links())
    print(f"{'claim_id':15} {'player_id':11} {'name':22} {'column':21} {'season':6} {'week':4} "
          f"{'claimed':>7} {'table':>7}  evidence            new label")
    for c in changes:
        print(f"{c['claim_id']:15} {c['player_id']:11} {c['name']:22} {c['column']:21} {c['season']:<6} "
              f"{c['week'] or '':<4} {c['value']:>7g} {c['truth']:>7g}  {c['ref']['table']:19} {c['label']}")
    print(f"{len(changes)} claims change")
    if args.write:
        path.write_bytes(new.encode("utf-8"))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
