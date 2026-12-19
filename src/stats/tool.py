"""Typed lookups over cache/stats/nfl.duckdb that return rows with their source and as-of date.

A name, team or stat that cannot be pinned to one thing returns an error, never a near guess, and absent
data is never reported as zero.
"""

import csv
import functools
import math
import re
import unicodedata
from pathlib import Path

import duckdb
import yaml

from src.stats import build

ROOT = build.ROOT
CONFIG_DIR = ROOT / "configs" / "stats"
CURRENT_SEASON = 2026
MAX_SEASONS = 3

# tool: (required args, optional args)
TOOLS = {
    "player_season": (("player", "season", "stat"), ("through_week", "weeks")),
    "player_career": (("player", "stat"), ()),
    "player_rank": (("player", "season", "stat"), ("min_attempts",)),
    "team_season": (("team", "season", "stat"), ("through_week",)),
    "team_rank": (("team", "season", "stat"), ("through_week",)),
    "game": (("team", "season", "week"), ()),
    "leaders": (("season", "stat", "n"), ()),
}

PLAYER_STATS = "nflverse player_stats"
CONTACT = "Pro Football Reference (via nflverse)"
PER_GAME = "_per_game"
# stat: (SQL template over the columns it names, those columns, "rate" or "count"). A template reads the season
# table as written and the weekly table or a career as sums of each column, so one definition serves all three.
DERIVED = {
    "yards_per_carry": ("{rushing_yards}::DOUBLE / nullif({carries}, 0)", ("rushing_yards", "carries"), "rate"),
    "yards_per_reception": ("{receiving_yards}::DOUBLE / nullif({receptions}, 0)",
                            ("receiving_yards", "receptions"), "rate"),
    "yac_per_reception": ("{receiving_yards_after_catch}::DOUBLE / nullif({receptions}, 0)",
                          ("receiving_yards_after_catch", "receptions"), "rate"),
    "passing_epa_per_attempt": ("{passing_epa}::DOUBLE / nullif({attempts}, 0)", ("passing_epa", "attempts"), "rate"),
    "catch_rate": ("100.0 * {receptions} / nullif({targets}, 0)", ("receptions", "targets"), "rate"),
    "yards_per_target": ("{receiving_yards}::DOUBLE / nullif({targets}, 0)", ("receiving_yards", "targets"), "rate"),
    "adot": ("{receiving_air_yards}::DOUBLE / nullif({targets}, 0)", ("receiving_air_yards", "targets"), "rate"),
    "completion_pct": ("100.0 * {completions} / nullif({attempts}, 0)", ("completions", "attempts"), "rate"),
    "yards_per_attempt": ("{passing_yards}::DOUBLE / nullif({attempts}, 0)", ("passing_yards", "attempts"), "rate"),
    "passer_rating": (build.passer_rating_sql("{completions}", "{attempts}", "{passing_yards}", "{passing_tds}",
                                              "{passing_interceptions}"),
                      ("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions"), "rate"),
    "sack_rate": ("100.0 * {sacks_suffered} / nullif({attempts} + {sacks_suffered}, 0)",
                  ("sacks_suffered", "attempts"), "rate"),
    "air_yards_per_attempt": ("{passing_air_yards}::DOUBLE / nullif({attempts}, 0)",
                              ("passing_air_yards", "attempts"), "rate"),
    "rushing_success_rate": ("100.0 * {rush_successes} / nullif({rush_success_plays}, 0)",
                             ("rush_successes", "rush_success_plays"), "rate"),
    "cpoe": ("{cpoe_sum} / nullif({cpoe_n}, 0)", ("cpoe_sum", "cpoe_n"), "rate"),
    "scrimmage_yards": ("coalesce({rushing_yards}, 0) + coalesce({receiving_yards}, 0)",
                        ("rushing_yards", "receiving_yards"), "count"),
    "touches": ("coalesce({carries}, 0) + coalesce({receptions}, 0)", ("carries", "receptions"), "count"),
    "total_tds": ("coalesce({rushing_tds}, 0) + coalesce({receiving_tds}, 0) + coalesce({special_teams_tds}, 0)",
                  ("rushing_tds", "receiving_tds", "special_teams_tds"), "count"),
}
# target_share needs the team's targets, so it is its own query (build.target_share_sql); its parts are for coverage
SHARES = {"target_share": ("targets",)}
COLUMNS = (*build.PLAYER_COLUMNS, "receiving_air_yards", "passing_air_yards", "rushing_first_downs",
           "rushes_10_plus", "rushes_20_plus", "red_zone_targets", "red_zone_carries",
           "receiving_yards_after_catch", "yards_after_contact")
COUNTING = tuple(c for c in COLUMNS if c != "games") + ("scrimmage_yards", "touches", "total_tds")
PLAYER_IDS = {*COLUMNS, *DERIVED, *SHARES, *(f"{c}{PER_GAME}" for c in COUNTING)}
# stats whose value is one nflverse player_stats column, by the column's name
NFLVERSE_COLUMN = {c: c for c in (*build.PLAYER_COLUMNS, "receiving_air_yards", "passing_air_yards",
                                  "rushing_first_downs", "receiving_yards_after_catch")} | {"rushes_10_plus": "rushing_10",
                                                             "rushes_20_plus": "rushing_20"}
PBP_PARTS = {"receiving_yards_after_catch", "red_zone_targets", "red_zone_carries", "rush_successes",
             "rush_success_plays", "cpoe_sum", "cpoe_n"}
# in a weekly window these come from pbp, so they start with it
WEEKLY_PBP = {"rushing_first_downs", "rushes_10_plus", "rushes_20_plus"}
# the weekly file has no value for these (D129) or no weekly source at all
WEEKLY_NONE = {*build.WEEKLY_EPA, "yards_after_contact"}
SOURCE_SPECIFIC = {"yards_after_contact", "cpoe", "rushing_success_rate", "receiving_air_yards", "passing_air_yards",
                   "adot", "air_yards_per_attempt"}
FAMILIES = {  # family: (stats, qualifier column, default minimum, unit)
    "passing": (("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                 "sacks_suffered", "passing_epa", "passing_epa_per_attempt", "completion_pct", "yards_per_attempt",
                 "passer_rating", "sack_rate", "passing_air_yards", "air_yards_per_attempt", "cpoe"),
                "attempts", 200, "pass attempts"),
    "rushing": (("carries", "rushing_yards", "rushing_tds", "rushing_epa", "yards_per_carry",
                 "yards_after_contact", "rushing_first_downs", "rushes_10_plus", "rushes_20_plus",
                 "red_zone_carries", "rushing_success_rate"), "carries", 100, "carries"),
    "receiving": (("receptions", "targets", "receiving_yards", "receiving_tds", "receiving_epa",
                   "yards_per_reception", "receiving_yards_after_catch", "yac_per_reception", "target_share",
                   "receiving_air_yards", "adot", "catch_rate", "yards_per_target", "red_zone_targets"),
                  "targets", 50, "targets"),
}
# A per game rank also needs this share of the season's games, measured by the most games anyone played in it
GAMES_SHARE = 0.5
FIRST_PBP = build.FIRST_PBP_SEASON
FIRST_SEASON = {
    "receiving_yards_after_catch": FIRST_PBP,
    "yac_per_reception": FIRST_PBP,
    "yards_after_contact": build.FIRST_CONTACT_SEASON,
    **{c: FIRST_PBP for c in ("red_zone_targets", "red_zone_carries", "rush_successes", "rush_success_plays",
                              "cpoe_sum", "cpoe_n", "rushing_success_rate", "cpoe")},
}
LABELS = {
    "attempts": "pass attempts", "passing_tds": "passing touchdowns",
    "passing_interceptions": "interceptions thrown", "sacks_suffered": "times sacked",
    "passing_epa": "total passing EPA", "rushing_tds": "rushing touchdowns", "rushing_epa": "total rushing EPA",
    "receiving_tds": "receiving touchdowns", "receiving_epa": "total receiving EPA",
    "receiving_yards_after_catch": "receiving yards after catch",
    "yac_per_reception": "yards after catch per reception",
    "passing_epa_per_attempt": "passing EPA per pass attempt", "def_sacks": "defensive sacks",
    "def_interceptions": "defensive interceptions", "def_tackles_solo": "solo tackles",
    "def_tackles_for_loss": "tackles for loss", "def_qb_hits": "quarterback hits",
    "def_pass_defended": "passes defended", "def_fumbles_forced": "forced fumbles",
    "def_tds": "defensive touchdowns", "fg_made": "field goals made", "fg_att": "field goal attempts",
    "target_share": "target share (percent of team targets)", "receiving_air_yards": "receiving air yards",
    "adot": "average depth of target (air yards per target)", "catch_rate": "catch rate (percent of targets)",
    "yards_per_target": "yards per target", "red_zone_targets": "red zone targets",
    "rushing_first_downs": "rushing first downs", "rushes_10_plus": "rushes of 10 or more yards",
    "rushes_20_plus": "rushes of 20 or more yards", "red_zone_carries": "red zone carries",
    "rushing_success_rate": "rushing success rate (percent)", "completion_pct": "completion percentage",
    "yards_per_attempt": "yards per pass attempt", "passer_rating": "passer rating",
    "sack_rate": "sack rate (percent of dropbacks)", "passing_air_yards": "passing air yards",
    "air_yards_per_attempt": "air yards per pass attempt",
    "cpoe": "completion percentage over expected (percentage points)",
    "scrimmage_yards": "yards from scrimmage (rushing plus receiving)",
    "touches": "touches (rushes plus receptions)",
    "total_tds": "total touchdowns (rushing, receiving and return)",
}
RECEIVING_CONTEXT = re.compile(r"\b(receiv\w*|reception\w*|catch\w*|caught)\b", re.I)
# "touchdown passes" means receiving when the claim says the player caught them
CAUGHT = re.compile(r"\b(caught|catch\w*|hauled)\b", re.I)
PASS_WORDS = ("passes", "touchdown passes", "touchdown pass", "td passes")
THREW = re.compile(r"\b(threw|thrown|attempted)\b", re.I)
# Claims say "allowed 12.8 points per game" while the router copies only "points per game"
ALLOWED = re.compile(r"\b(allow\w*|gave up|giv\w+ up|conced\w*|surrender\w*)\b", re.I)
SCORED = re.compile(r"\b(scor\w*)\b", re.I)
# "allowed 25 sacks" is the offense's count; "forced 30 turnovers" is the defense's
TOOK_SACKS = re.compile(r"\b(allow\w*|gave up|giv\w+ up|surrender\w*|suffer\w*|taken|took|were sacked)\b", re.I)
FORCED = re.compile(r"\b(forc\w*|creat\w*|generat\w*|caus\w*|gain\w*|recover\w*)\b", re.I)
TEAM_WORDS = re.compile(r"\b(team|teams|defense|defenses|franchise)\b", re.I)
DEFENSIVE_FORM = {"points_for": "points_against", "points_per_game": "points_allowed_per_game"}
DEFENSE_GROUPS = ("DL", "LB", "DB")
POSITION_WORDS = {
    "QB": r"(?i:\bquarterback)|\bQB\b",
    "RB": r"(?i:\b(running ?back|tailback|halfback))|\bRB\b",
    "WR": r"(?i:\b(wide ?receiver|wideout))|\bWR\b",
    "TE": r"(?i:\btight end)|\bTE\b",
    "DE": r"(?i:\bdefensive end)",
    "LB": r"(?i:\blinebacker)",
    "CB": r"(?i:\bcornerback)",
}


class StatsUnavailable(Exception):
    """The stats database has not been built."""


class AmbiguousName(Exception):
    pass


class _Failure(Exception):
    def __init__(self, error):
        super().__init__(error)
        self.error = error


def _fold(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    # Writers say "20+ yard runs" and "completion %"; dropping the symbol would change the stat.
    text = text.replace("+", " plus ").replace("%", " pct ")
    text = re.sub(r"\bpercent(age)?\b", "pct", text)
    return " ".join(re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-_/]", " ", text)).split())


def load_aliases(hand_path=None, generated_path=None):
    """({"player"|"team": {phrase: stat id}}, warnings).

    The hand file wins. A generated phrase that names a different id than an earlier one is skipped and
    recorded in the warnings. The "<phrase> per game" forms of counting stats come last and never override.
    """
    hand_path = Path(hand_path or CONFIG_DIR / "aliases.yaml")
    generated_path = Path(generated_path or CONFIG_DIR / "aliases_generated.yaml")
    hand = yaml.safe_load(hand_path.read_text(encoding="utf-8"))
    generated = (yaml.safe_load(generated_path.read_text(encoding="utf-8")) or {}) if generated_path.is_file() else {}
    out, phrases, warnings = {}, {}, []

    def add(scope, stat, phrase, source):
        found = out.setdefault(scope, {})
        owner = found.setdefault(_fold(phrase), stat)
        phrases.setdefault(scope, {}).setdefault(stat, []).append(phrase)
        if owner != stat:
            if source == "hand":
                raise ValueError(f"alias {phrase!r} names two {scope} stats")
            if source == "generated":
                warnings.append(f"{scope}: {phrase!r} -> {stat} skipped, already {owner}")

    for source, config in (("hand", hand), ("generated", generated)):
        for scope, stats in config.items():
            for stat, listed in (stats or {}).items():
                for phrase in (stat, *(listed or [])):
                    add(scope, stat, phrase, source)
    for scope, bases in (("player", COUNTING), ("team", build.TEAM_COUNTING)):
        for base in bases:
            for phrase in phrases.get(scope, {}).get(base, [base]):
                for form in ("per game", "a game"):
                    add(scope, f"{base}{PER_GAME}", f"{phrase} {form}", "derived")
    return out, warnings


@functools.lru_cache(maxsize=1)
def _aliases():
    """{"player"|"team": {phrase: stat id}}"""
    return load_aliases()[0]


def alias_warnings():
    return load_aliases()[1]


@functools.lru_cache(maxsize=1)
def _teams():
    return yaml.safe_load((CONFIG_DIR / "teams.yaml").read_text(encoding="utf-8"))


def _valid(entry, season):
    return entry.get("from", season) <= season <= entry.get("to", season)


def resolve_team(name, season):
    """Current franchise code for a team named as it could be in that season."""
    wanted = re.sub(r"^the ", "", _fold(name))
    found = [code for code, team in _teams().items()
             if wanted == code.lower() or any(_fold(e["name"]) == wanted and _valid(e, season)
                                              for e in team["display"] + team["aliases"])]
    if len(found) != 1:
        raise _Failure("ambiguous_name" if found else "not_found")
    return found[0]


def team_name(code, season):
    return next((e["name"] for e in _teams().get(code, {}).get("display", ()) if _valid(e, season)), code)


def _teams_named(context, seasons):
    """Franchise codes whose names appear, capitalized as written, in the claim."""
    return {code for code, team in _teams().items() for entry in team["display"] + team["aliases"]
            if any(_valid(entry, s) for s in seasons or range(build.FIRST_STATS_SEASON, CURRENT_SEASON + 1))
            and re.search(rf"\b{re.escape(entry['name'])}\b", context)}


def _positions_named(context):
    return {position for position, pattern in POSITION_WORDS.items() if re.search(pattern, context)}


class WikipediaResolver:
    """gsis ids for a name through the corpus name matcher, without settling ties by fame or v1 membership."""

    def __init__(self):
        self._matcher = None

    def _load(self):
        from src.rag import chunk, hybrid, names

        class Strict(names.NameMatcher):
            tied = False

            def resolve_homonyms(self, pids, cues):
                chosen = super().resolve_homonyms(pids, cues)
                self.tied = self.tied or chosen is None
                return chosen

        pages = [{**page, "fame_tier": None} for page in chunk.load_pages()]
        self._matcher = Strict(pages, active_ids=hybrid.active_page_ids(pages))
        self._gsis = {}
        for path, id_column in ((ROOT / "data" / "evals" / "nflverse_links.csv", "player_id"),
                                (ROOT / "data" / "corpus_v2_resolution.csv", "gsis_id")):
            with open(path, encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    if row["page_id"].strip():
                        self._gsis.setdefault(int(row["page_id"]), set()).add(row[id_column])

    def __call__(self, name, context, season):
        if self._matcher is None:
            self._load()
        self._matcher.tied = False
        text = " ".join(str(part) for part in (f"{name}.", context, season or "") if part)
        ids = set()
        for hit in self._matcher.explain(text):
            if hit["span"][0] < len(name):
                ids |= self._gsis.get(hit["page_id"], set())
        if not ids and self._matcher.tied:
            raise AmbiguousName(name)
        return sorted(ids)


def open_store(db_path=None, resolver=None):
    path = Path(db_path) if db_path else build.DB_PATH
    if not path.is_file():
        raise StatsUnavailable(f"no stats database at {path}; run python -m src.stats.build")
    return StatStore(path, resolver)


def _int(value, low=None):
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or (low is not None and value < low):
        raise _Failure("bad_request")
    return value


def _season(value, first=build.FIRST_STATS_SEASON):
    season = _int(value)
    if not first <= season <= CURRENT_SEASON:
        raise _Failure("out_of_coverage")
    return season


def _split(stat):
    """(base stat, True when it is the per game form)."""
    if stat.endswith(PER_GAME) and stat[:-len(PER_GAME)] in COUNTING:
        return stat[:-len(PER_GAME)], True
    return stat, False


def _parts(stat):
    """The stored columns a stat reads."""
    base, per_game = _split(stat)
    if base in DERIVED:
        parts = DERIVED[base][1]
    else:
        parts = SHARES.get(base, (base,))
    return (*parts, "games") if per_game else parts


def _is_rate(stat):
    """True for a value that needs a volume floor before it can lead a league."""
    base, per_game = _split(stat)
    return per_game or base in SHARES or DERIVED.get(base, (None, None, "count"))[2] == "rate"


def _check_recorded(stat, season, weekly=False):
    """Raise out_of_coverage when the season, or the weekly window, has no trustworthy data for the stat."""
    base, _ = _split(stat)
    parts = _parts(stat)
    names = {base, *parts}
    first = max(FIRST_SEASON.get(n, build.FIRST_STATS_SEASON) for n in names)
    if weekly:
        first = max([first, *(FIRST_PBP for n in names if n in WEEKLY_PBP)])
        if names & WEEKLY_NONE:
            raise _Failure("out_of_coverage")
    if season < first:
        raise _Failure("out_of_coverage")
    for part in parts:
        low, high = build.UNRECORDED.get(part, (1, 0))
        if low <= season <= high:
            raise _Failure("out_of_coverage")


def _family(stat):
    base, _ = _split(stat)
    return next((name for name, spec in FAMILIES.items() if base in spec[0]), None)


def _sql(stat, aggregate=False):
    """The value of a stat from player_season (aggregate False) or from sums over player_week rows or seasons."""
    base, per_game = _split(stat)

    def column(name):
        return f"sum({name})" if aggregate else name

    if base in DERIVED:
        template = DERIVED[base][0]
        expression = template.format_map({c: column(c) for c in DERIVED[base][1]})
    else:
        expression = column(base)
    if per_game:
        return f"({expression})::DOUBLE / nullif({column('games')}, 0)"
    return expression


def _label(stat):
    base, per_game = _split(stat)
    label = LABELS.get(base, base.replace("_", " "))
    return f"{label} per game" if per_game else label


def _tidy(value, stat):
    """Counts come back whole; sums of fractional columns keep their decimals."""
    if _is_rate(stat) or not isinstance(value, float):
        return value
    return int(value) if value == int(value) else value


def _sql_text(value):
    return "'" + str(value).replace("'", "''") + "'"


class StatStore:
    def __init__(self, db_path, resolver=None):
        self._con = duckdb.connect(str(db_path), read_only=True)
        self._resolver = resolver or WikipediaResolver()
        meta = dict(self._rows("SELECT key, value FROM meta"))
        self.through_week = int(meta["through_week"])
        self.as_of = meta["as_of"]
        self._people = {}  # folded name -> {player id}
        self._seasons = {}  # player id -> {season: (name, position, position group)}
        for pid, name, position, group, team, season in self._rows(
                "SELECT player_id, player_name, position, position_group, team, season FROM player_season"):
            self._people.setdefault(_fold(name), set()).add(pid)
            self._seasons.setdefault(pid, {})[season] = (name, position, group, team)

    def close(self):
        self._con.close()

    def _rows(self, sql, params=()):
        return self._con.execute(sql, list(params)).fetchall()

    def execute(self, tool, args, context=""):
        result = {"tool": tool, "args": args, "error": None, "rows": []}
        try:
            if tool not in TOOLS or not isinstance(args, dict):
                raise _Failure("bad_request")
            required, optional = TOOLS[tool]
            if set(required) - set(args) or set(args) - set(required) - set(optional):
                raise _Failure("bad_request")
            given = {k: v for k, v in args.items() if v is not None}
            if set(required) - set(given):
                raise _Failure("bad_request")
            result["rows"] = getattr(self, f"_{tool}")(context or "", **given)
        except _Failure as failure:
            result["error"] = failure.error
        except AmbiguousName:
            result["error"] = "ambiguous_name"
        return result

    # --- resolution ---

    def _player(self, name, seasons, context, stat_words):
        """(player id, stat id). seasons is None for a career lookup."""
        if not isinstance(name, str) or not name.strip():
            raise _Failure("bad_request")

        def played(pid):
            return pid in self._seasons and (seasons is None or any(s in self._seasons[pid] for s in seasons))

        hint = seasons[0] if seasons else None
        ids = sorted(p for p in self._people.get(_fold(name), ()) if played(p))
        if len(ids) > 1:
            ids = self._narrow(ids, seasons, context, stat_words)
        elif not ids:
            ids = sorted(p for p in self._resolver(name, context, hint) if played(p))
        if not ids:
            raise _Failure("not_found")
        if len(ids) > 1:
            raise _Failure("ambiguous_name")
        return ids[0], self._player_stat(stat_words, ids[0], seasons, context)

    def _narrow(self, ids, seasons, context, stat_words):
        """Players sharing a name: keep those who recorded the stat's kind of play, then those the claim's
        team or position words fit. Which of them has a Wikipedia page is never a reason to pick one."""
        stats = {self._player_stat(stat_words, pid, seasons, context, strict=False) for pid in ids}
        # A word that means a different stat for each namesake ("sacks") says nothing about who is meant.
        family = _family(stats.pop()) if len(stats) == 1 else None
        if family:
            column = FAMILIES[family][1]
            column = "receptions" if column == "targets" else column  # targets are unrecorded in some seasons
            cut = "" if seasons is None else f"AND season IN ({', '.join(map(str, seasons))})"
            active = [p for p in ids if self._rows(
                f"SELECT 1 FROM player_season WHERE player_id = ? AND {column} > 0 {cut} LIMIT 1", [p])]
            ids = active or ids
        for index, wanted in ((3, _teams_named(context, seasons)), (1, _positions_named(context))):
            fitting = [p for p in ids if wanted & {row[index] for row in self._held(p, seasons)}]
            ids = fitting or ids
        return ids

    def _held(self, pid, seasons):
        return [row for season, row in self._seasons[pid].items() if seasons is None or season in seasons]

    def _player_stat(self, words, pid, seasons, context, strict=True):
        if not isinstance(words, str):
            raise _Failure("bad_request")
        phrase = _fold(words)
        held = self._seasons[pid]
        known = [s for s in (seasons or held) if s in held] or list(held)
        _, position, group, _ = held[max(known)]
        stat = _aliases()["player"].get(phrase)
        if phrase in ("yac", "yards after catch", "yards after the catch"):
            if "after contact" in context.lower() and phrase == "yac":
                stat = "yards_after_contact"
            elif phrase != "yac" or position in ("WR", "TE") or RECEIVING_CONTEXT.search(context):
                stat = "receiving_yards_after_catch"
        elif phrase in PASS_WORDS and position != "QB" and CAUGHT.search(context):
            stat = "receptions" if phrase == "passes" else "receiving_tds"
        elif phrase == "yards after contact":
            stat = "yards_after_contact"
        elif phrase in ("air yards", "air yards per game"):
            side = "passing" if position == "QB" else "receiving"
            stat = f"{side}_air_yards" + (PER_GAME if phrase.endswith("game") else "")
        elif phrase in ("sacks", "interceptions"):
            if group in DEFENSE_GROUPS:
                stat = f"def_{phrase}"
            elif position == "QB":
                stat = "sacks_suffered" if phrase == "sacks" else "passing_interceptions"
        if stat not in PLAYER_IDS:
            stat = None
        if stat is None and strict:
            raise _Failure("unknown_stat")
        return stat

    def _team_stat(self, words, context=""):
        if not isinstance(words, str):
            raise _Failure("bad_request")
        phrase = _fold(words)
        stat = _aliases()["team"].get(phrase)
        if phrase in ("passes", "pass") and THREW.search(context):
            stat = "pass_attempts"
        elif stat in DEFENSIVE_FORM and ALLOWED.search(context) and not SCORED.search(context):
            stat = DEFENSIVE_FORM[stat]
        elif stat:
            base = stat[:-len(PER_GAME)] if stat.endswith(PER_GAME) else stat
            flipped = None
            if base == "sacks" and TOOK_SACKS.search(context):
                flipped = "sacks_allowed"
            elif base == "turnovers" and FORCED.search(context):
                flipped = "takeaways"
            if flipped:
                stat = flipped + stat[len(base):]
        if stat not in build.TEAM_STATS:
            raise _Failure("unknown_stat")
        return stat

    # --- rows ---

    def _row(self, entity, entity_id, stat, value, *, season=None, week=None, through_week=None,
             column=None, game_id=None, label, rank=None, n_ranked=None, qualifier=None, source,
             contact_or_model=False, from_week=None):
        if through_week is None and season == CURRENT_SEASON:
            through_week = self.through_week
        return {"entity": entity, "entity_id": entity_id, "season": season, "week": week,
                "through_week": through_week, "from_week": from_week, "stat": stat, "column": column,
                "game_id": game_id,
                "label": label, "value": value, "rank": rank, "n_ranked": n_ranked, "qualifier": qualifier,
                "source": source, "measure": "source_specific" if contact_or_model else "box_score",
                "as_of": self.as_of}

    def _player_row(self, pid, stat, value, season, windowed=False, **extra):
        held = self._seasons[pid]
        name = held[season if season in held else max(held)][0]
        base, _ = _split(stat)
        names = {base, *_parts(stat)}
        if base == "yards_after_contact":
            source = CONTACT
        elif names & PBP_PARTS or (windowed and names & WEEKLY_PBP):
            source = build.PBP
        else:
            source = PLAYER_STATS
        column = None if windowed or stat != base else NFLVERSE_COLUMN.get(base)
        return self._row(name, pid, stat, value, season=season, column=column, label=_label(stat), source=source,
                         contact_or_model="epa" in stat or base in SOURCE_SPECIFIC, **extra)

    # --- tools ---

    def _window(self, through_week, weeks):
        """(first week, last week) of a partial season request, or None for the whole season."""
        if through_week is not None and weeks is not None:
            raise _Failure("bad_request")
        if through_week is not None:
            return 1, _int(through_week, 1)
        if weeks is None:
            return None
        if not isinstance(weeks, (list, tuple)) or len(weeks) != 2:
            raise _Failure("bad_request")
        first, last = _int(weeks[0], 1), _int(weeks[1], 1)
        if first > last:
            raise _Failure("bad_request")
        return first, last

    def _windowed_value(self, pid, stat_id, year, window):
        """The stat over the regular season weeks first..last of one season, summed from player_week."""
        first, last = window
        if year == CURRENT_SEASON:
            last = min(last, self.through_week)
        base, _ = _split(stat_id)
        if base in SHARES:
            share = build.target_share_sql(f"AND week BETWEEN {first} AND {last}",
                                           f"AND player_id = {_sql_text(pid)} AND season = {int(year)}")
            found = self._rows(f"SELECT target_share FROM ({share})")
        else:
            found = self._rows(f"SELECT {_sql(stat_id, True)} FROM player_week "
                               "WHERE player_id = ? AND season = ? AND week BETWEEN ? AND ?",
                               [pid, year, first, last])
        return (found[0][0] if found else None), last

    def _player_season(self, context, player, season, stat, through_week=None, weeks=None):
        wanted = season if isinstance(season, list) else [season]
        if not 1 <= len(wanted) <= MAX_SEASONS:
            raise _Failure("bad_request")
        seasons = [_season(s) for s in wanted]
        window = self._window(through_week, weeks)
        pid, stat_id = self._player(player, seasons, context, stat)
        rows = []
        for year in seasons:
            _check_recorded(stat_id, year, weekly=window is not None)
            if window is None:
                found = self._rows(f"SELECT {_sql(stat_id)} FROM player_season WHERE player_id = ? AND season = ?",
                                   [pid, year])
                value, extra = (found[0][0] if found else None), {}
            else:
                value, last = self._windowed_value(pid, stat_id, year, window)
                extra = {"windowed": True, "through_week": last, "from_week": window[0] if window[0] > 1 else None}
            if value is None:
                raise _Failure("not_found")
            rows.append(self._player_row(pid, stat_id, _tidy(value, stat_id), year, **extra))
        return rows

    def _player_career(self, context, player, stat):
        pid, stat_id = self._player(player, None, context, stat)
        held = sorted(self._seasons[pid])
        # The data starts in 1999, so a 1999 row may be the middle of a career.
        if held[0] <= build.FIRST_STATS_SEASON:
            raise _Failure("out_of_coverage")
        for year in held:
            _check_recorded(stat_id, year)
        base, _ = _split(stat_id)
        if base in SHARES:
            share = build.target_share_sql("", f"AND player_id = {_sql_text(pid)}")
            total, gaps = self._rows(f"SELECT sum(mine) * 100.0 / nullif(sum(team_targets), 0), 0 FROM ({share})")[0]
        else:
            activity = FAMILIES[_family(stat_id)][1] if _family(stat_id) else None
            activity = "receptions" if activity == "targets" else activity
            missing = " OR ".join(f"{part} IS NULL" for part in _parts(stat_id))
            gap = f"({missing}) AND coalesce({activity}, 0) > 0" if activity else f"({missing})"
            total, gaps = self._rows(f"SELECT {_sql(stat_id, True)}, count(*) FILTER ({gap}) "
                                     "FROM player_season WHERE player_id = ?", [pid])[0]
        if total is None or gaps:
            raise _Failure("not_found")
        row = self._player_row(pid, stat_id, _tidy(total, stat_id), held[-1])
        through = self.through_week if held[-1] == CURRENT_SEASON else None
        return [{**row, "season": None, "through_week": through, "label": f"career {row['label']}"}]

    def _season_games(self, season):
        """The games a full season row can show: the most any player has in it."""
        return self._rows("SELECT max(games) FROM player_season WHERE season = ?", [season])[0][0] or 0

    def _ranking(self, stat, season, minimum):
        """[(player id, value, rank, n)] for one season and the text of the qualifier applied."""
        family = _family(stat)
        where, qualifier = [], ["all players with a row"]
        floors = minimum != 0
        if family:
            _, column, default, unit = FAMILIES[family]
            minimum = default if minimum is None else minimum
            if minimum > 0:
                _check_recorded(column, season)
                where, qualifier = [f"{column} >= {int(minimum)}"], [f"min {int(minimum)} {unit}"]
        if _split(stat)[1] and floors:
            games = math.ceil(self._season_games(season) * GAMES_SHARE)
            where.append(f"games >= {games}")
            qualifier = [q for q in qualifier if q != "all players with a row"] + [f"min {games} games"]
        found = self._rows(f"""
            SELECT player_id, value, rank() OVER (ORDER BY round(value, 9) DESC), count(*) OVER ()
            FROM (SELECT player_id, {_sql(stat)} AS value FROM player_season
                  WHERE season = ? {''.join(f' AND {w}' for w in where)})
            WHERE value IS NOT NULL ORDER BY value DESC, player_id""", [season])
        return found, ", ".join(qualifier)

    def _player_rank(self, context, player, season, stat, min_attempts=None):
        season = _season(season)
        minimum = None if min_attempts is None else _int(min_attempts, 0)
        pid, stat_id = self._player(player, [season], context, stat)
        _check_recorded(stat_id, season)
        own = self._rows(f"SELECT {_sql(stat_id)} FROM player_season WHERE player_id = ? AND season = ?",
                         [pid, season])
        if not own or own[0][0] is None:
            raise _Failure("not_found")
        found, qualifier = self._ranking(stat_id, season, minimum)
        if not found:
            raise _Failure("not_found")
        rank = next((r for p, _, r, _ in found if p == pid), None)
        if rank is None:
            qualifier += " (player does not qualify)"
        return [self._player_row(pid, stat_id, _tidy(own[0][0], stat_id), season, rank=rank, n_ranked=found[0][3],
                                 qualifier=qualifier)]

    def _team_rows(self, team, season, stat, through_week, context):
        season = _season(season, build.FIRST_PBP_SEASON)
        through = None if through_week is None else _int(through_week, 1)
        code = resolve_team(team, season)
        stat_id = self._team_stat(stat, context)
        table = ("SELECT * FROM team_season_rank" if through is None
                 else build.team_rank_sql(build.team_season_sql(through)))
        found = self._rows(f"SELECT value, rank, n_ranked FROM ({table}) "
                           "WHERE season = ? AND team = ? AND stat = ?", [season, code, stat_id])
        if not found:
            raise _Failure("not_found")
        value, rank, n_ranked = found[0]
        column, label, _, source = build.TEAM_STATS[stat_id]
        if not ("per_" in stat_id or "rate" in stat_id):
            value = int(value)
        if through is not None and season == CURRENT_SEASON:
            through = min(through, self.through_week)
        row = self._row(team_name(code, season), code, stat_id, value, season=season, through_week=through,
                        column=column, label=label, source=source,
                        contact_or_model="epa" in stat_id or "success" in stat_id)
        return row, rank, n_ranked

    def _team_season(self, context, team, season, stat, through_week=None):
        return [self._team_rows(team, season, stat, through_week, context)[0]]

    def _team_rank(self, context, team, season, stat, through_week=None):
        row, rank, n_ranked = self._team_rows(team, season, stat, through_week, context)
        order = "lowest first" if build.TEAM_STATS[row["stat"]][2] else "highest first"
        return [{**row, "rank": rank, "n_ranked": n_ranked, "qualifier": f"all teams, {order}"}]

    def _game(self, context, team, season, week):
        season = _season(season)
        week = _int(week, 1)
        code = resolve_team(team, season)
        found = self._rows(
            "SELECT game_id, home_team, away_team, home_score, away_score FROM game "
            "WHERE season = ? AND week = ? AND ? IN (home_team, away_team) AND home_score IS NOT NULL",
            [season, week, code])
        if not found:
            raise _Failure("not_found")
        game_id, home, away, home_score, away_score = found[0]
        sides = [(home, home_score, "home_score"), (away, away_score, "away_score")]
        sides.sort(key=lambda side: side[0] != code)
        return [self._row(team_name(side, season), side, "points", score, season=season, week=week,
                          column=column, game_id=game_id, source=build.SCHEDULES,
                          label=f"points scored ({'home' if side == home else 'away'})")
                for side, score, column in sides]

    def _leaders(self, context, season, stat, n):
        season = _season(season)
        n = _int(n, 1)
        if not isinstance(stat, str):
            raise _Failure("bad_request")
        phrase = _fold(stat)
        stat_id = _aliases()["player"].get(phrase)
        # "led the league in sacks" means a defender unless the claim says it is about teams
        if phrase in ("sacks", "interceptions"):
            stat_id = None if TEAM_WORDS.search(context) else f"def_{phrase}"
        if stat_id not in PLAYER_IDS:
            return self._team_leaders(season, self._team_stat(stat, context), n)
        _check_recorded(stat_id, season)
        # Only rates and per game values need a volume floor to lead a league.
        found, qualifier = self._ranking(stat_id, season, None if _is_rate(stat_id) else 0)
        if not found:
            raise _Failure("not_found")
        return [self._player_row(pid, stat_id, _tidy(value, stat_id), season, rank=rank, n_ranked=total,
                                 qualifier=qualifier)
                for pid, value, rank, total in found if rank <= n]

    def _team_leaders(self, season, stat_id, n):
        _season(season, build.FIRST_PBP_SEASON)
        found = self._rows("SELECT team FROM team_season_rank WHERE season = ? AND stat = ? AND rank <= ? "
                           "ORDER BY rank, team", [season, stat_id, n])
        if not found:
            raise _Failure("not_found")
        return [self._team_rank("", code, season, stat_id)[0] for (code,) in found]


def _show(value):
    if isinstance(value, int) or value == int(value):
        return f"{int(value):,}"
    return f"{value:,.3f}" if abs(value) < 1 else f"{value:,.2f}"


def render_row(row):
    """One line that names the entity, the period, the value, the source and the as-of date."""
    season, week, through = row["season"], row["week"], row["through_week"]
    if season is None:
        period = "career"
        if through is not None:
            period += f" ({CURRENT_SEASON} season in progress through week {through})"
    elif week is not None:
        period = f"{season} week {week}"
        if season == CURRENT_SEASON:
            period += f" (season in progress through week {through})"
    elif row.get("from_week"):
        period = f"{season} regular season weeks {row['from_week']} through {through}"
        if season == CURRENT_SEASON:
            period += ", season still in progress"
    elif season == CURRENT_SEASON:
        period = f"{season} regular season through week {through}, season still in progress"
    elif through is not None:
        period = f"{season} regular season through week {through}"
    else:
        period = f"{season} regular season"
    line = f"{row['entity']}, {period}: {row['label']} = {_show(row['value'])}"
    if row["rank"] is not None:
        line += f", rank {row['rank']} of {row['n_ranked']}"
    if row["qualifier"]:
        line += f" [{row['qualifier']}]"
    if row["game_id"]:
        line += f" (game {row['game_id']})"
    note = ", source-specific measure" if row["measure"] == "source_specific" else ""
    return f"{line}. Source: {row['source']}{note}, as of {row['as_of']}."
