"""Generate configs/stats/aliases_generated.yaml from stat column names.

Phrases come only from column ids and football convention. Claim text, eval
labels and holdout files are never read here, so the generated aliases cannot
be tuned to the held-out claims.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "cache" / "stats" / "nfl.duckdb"
DEFAULT_OUT = ROOT / "configs" / "stats" / "aliases_generated.yaml"

FAMILIES = ("base", "season", "per_game", "rank")
IDENTITY_COLUMNS = frozenset({"player_id", "player_name", "position", "position_group", "season", "team"})
SOURCE_PREFIX = "source_"

# A per-game total only makes sense for counts, so rate-like columns get no per_game family.
RATE_TOKENS = frozenset(
    {"rate", "pct", "percentage", "per", "share", "avg", "adot", "cpoe", "rating", "epa", "success"}
)

# Each group lists words that name the same thing. Any member can replace any other.
CONVENTION_GROUPS = (
    ("yards", "yds"),
    ("touchdowns", "tds", "td", "touchdown"),
    ("rushing", "rush"),
    ("receiving", "rec"),
    ("passing", "pass"),
    ("interceptions", "ints", "int", "picks", "pick"),
    ("attempts", "att", "attempt"),
    ("completions", "comp", "completion"),
    ("percentage", "pct", "percent"),
    ("first downs", "1st downs", "first down", "1st down"),
    ("red zone", "red-zone"),
    ("defensive", "def"),
    ("per", "a"),
)

# Offense records these too, so without "def" they must not name the defensive column.
OFFENSE_ALSO = frozenset({"td", "tds", "touchdown", "touchdowns", "epa", "success"})

# Only head nouns are inflected. Inflecting every word would produce non-phrases such as "epas".
_SINGULAR_TO_PLURAL = {
    "yard": "yards",
    "yd": "yds",
    "touchdown": "touchdowns",
    "td": "tds",
    "attempt": "attempts",
    "completion": "completions",
    "reception": "receptions",
    "target": "targets",
    "carry": "carries",
    "catch": "catches",
    "interception": "interceptions",
    "pick": "picks",
    "tackle": "tackles",
    "sack": "sacks",
    "game": "games",
    "point": "points",
    "down": "downs",
    "fumble": "fumbles",
    "run": "runs",
}
_PLURAL_TO_SINGULAR = {plural: singular for singular, plural in _SINGULAR_TO_PLURAL.items()}

# YAML 1.1 reads these bare keys as booleans, so they are quoted in the output.
_YAML_BARE_RESERVED = frozenset({"yes", "no", "on", "off", "y", "n", "true", "false", "null"})


def _is_rate(name):
    return bool(RATE_TOKENS & set(name.split("_")))


def _word(member):
    return re.compile(rf"(?<![a-z0-9]){re.escape(member)}(?![a-z0-9])")


def _swap_group(phrases, group):
    out = set(phrases)
    for phrase in phrases:
        for member in group:
            pattern = _word(member)
            if pattern.search(phrase):
                out.update(pattern.sub(alt, phrase) for alt in group if alt != member)
    return out


def _without_def(phrase):
    for prefix in ("defensive ", "def "):
        if phrase.startswith(prefix):
            rest = phrase[len(prefix):]
            return None if rest.split()[0] in OFFENSE_ALSO else rest
    return None


def _inflect_head(phrase):
    head, _, last = phrase.rpartition(" ")
    other = _SINGULAR_TO_PLURAL.get(last) or _PLURAL_TO_SINGULAR.get(last)
    return f"{head} {other}".strip() if other else None


def _expand(name):
    """Every spelling of a column's base phrase that the conventions allow."""
    phrases = {name.replace("_", " ").lower()}
    for group in CONVENTION_GROUPS:
        phrases = _swap_group(phrases, group)
    phrases |= {p for p in map(_without_def, phrases) if p}
    phrases |= {p for p in map(_inflect_head, phrases) if p}
    return phrases


def _families(name, counting):
    out = {family: set() for family in FAMILIES}
    for phrase in _expand(name):
        out["base"].add(phrase)
        out["season"].update({f"{phrase} on the season", f"{phrase} this season"})
        out["rank"].update({f"{phrase} rank", f"rank in {phrase}"})
        if counting:
            out["per_game"].update(
                {f"{phrase} per game", f"{phrase} a game", f"{phrase} per contest", f"{phrase}/game"}
            )
    return out


def build(columns):
    """Return (sections, drops, counts, skipped) for {"player_season", "team_season", "team_season_rank"} lists."""
    scopes = {
        "player": set(columns.get("player_season", [])),
        "team": set(columns.get("team_season", [])) | set(columns.get("team_season_rank", [])),
    }
    entries = {}
    skipped = []
    for scope in ("player", "team"):
        for name in sorted(scopes[scope]):
            if name in IDENTITY_COLUMNS or name.startswith(SOURCE_PREFIX):
                skipped.append((scope, name))
                continue
            for family, phrases in _families(name, counting=not _is_rate(name)).items():
                stat = f"{name}_per_game" if family == "per_game" else name
                for phrase in phrases:
                    entries.setdefault((scope, phrase, stat), family)

    ids_by_phrase = {}
    for scope, phrase, stat in entries:
        ids_by_phrase.setdefault((scope, phrase), set()).add(stat)
    drops = [(scope, phrase, sorted(stats)) for (scope, phrase), stats in sorted(ids_by_phrase.items())
             if len(stats) > 1]
    dropped = {(scope, phrase) for scope, phrase, _ in drops}

    sections = {"player": {}, "team": {}}
    counts = {family: {"player": 0, "team": 0} for family in FAMILIES}
    for (scope, phrase, stat), family in sorted(entries.items()):
        if (scope, phrase) in dropped:
            continue
        sections[scope].setdefault(stat, set()).add(phrase)
        counts[family][scope] += 1
    sections = {
        scope: {stat: sorted(phrases) for stat, phrases in sorted(ids.items())}
        for scope, ids in sections.items()
    }
    return sections, drops, counts, skipped


def _yaml_key(stat):
    if stat.isidentifier() and stat not in _YAML_BARE_RESERVED:
        return stat
    return json.dumps(stat)


def render(sections):
    lines = [
        "# Generated by scripts/stat_phrasings.py. Do not edit by hand.",
        "# Phrases come from stat column names and football convention only.",
    ]
    for scope in ("player", "team"):
        lines.append(f"{scope}:")
        for stat, phrases in sections[scope].items():
            if phrases:
                lines.append(f"  {_yaml_key(stat)}: [{', '.join(json.dumps(p) for p in phrases)}]")
    return "\n".join(lines) + "\n"


def columns_from_db(db_path):
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return {
            "player_season": [row[0] for row in con.execute("DESCRIBE player_season").fetchall()],
            "team_season": [row[0] for row in con.execute("DESCRIBE team_season").fetchall()],
            "team_season_rank": [row[0] for row in
                                 con.execute("SELECT DISTINCT stat FROM team_season_rank").fetchall()],
        }
    finally:
        con.close()


def columns_from_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--columns-json", type=Path, default=None,
                        help="JSON with player_season, team_season and team_season_rank lists; skips the DB")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    columns = columns_from_json(args.columns_json) if args.columns_json else columns_from_db(args.db)
    sections, drops, counts, skipped = build(columns)

    for scope, phrase, stats in drops:
        print(f"DROP {scope}: {phrase!r} maps to {', '.join(stats)}")
    print(f"skipped identity/source columns: {len(skipped)}")
    print(f"{'family':<10} {'player':>8} {'team':>8}")
    for family in FAMILIES:
        print(f"{family:<10} {counts[family]['player']:>8} {counts[family]['team']:>8}")
    print(f"{'total':<10} {sum(c['player'] for c in counts.values()):>8} "
          f"{sum(c['team'] for c in counts.values()):>8}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render(sections))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
