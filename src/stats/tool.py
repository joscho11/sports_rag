"""Typed lookups over cache/stats/nfl.duckdb that return rows with their source and as-of date.

A name, team or stat that cannot be pinned to one thing returns an error, never a near guess, and absent
data is never reported as zero.
"""

import csv
import functools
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
    "player_season": (("player", "season", "stat"), ()),
    "player_career": (("player", "stat"), ()),
    "player_rank": (("player", "season", "stat"), ("min_attempts",)),
    "team_season": (("team", "season", "stat"), ("through_week",)),
    "team_rank": (("team", "season", "stat"), ("through_week",)),
    "game": (("team", "season", "week"), ()),
    "leaders": (("season", "stat", "n"), ()),
}

PLAYER_STATS = "nflverse player_stats"
CONTACT = "Pro Football Reference (via nflverse)"
RATIOS = {  # stat: (numerator, denominator)
    "yards_per_carry": ("rushing_yards", "carries"),
    "yards_per_reception": ("receiving_yards", "receptions"),
    "yac_per_reception": ("receiving_yards_after_catch", "receptions"),
    "passing_epa_per_attempt": ("passing_epa", "attempts"),
}
FAMILIES = {  # family: (stats, qualifier column, default minimum, unit)
    "passing": (("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                 "sacks_suffered", "passing_epa", "passing_epa_per_attempt"), "attempts", 200, "pass attempts"),
    "rushing": (("carries", "rushing_yards", "rushing_tds", "rushing_epa", "yards_per_carry",
                 "yards_after_contact"), "carries", 100, "carries"),
    "receiving": (("receptions", "targets", "receiving_yards", "receiving_tds", "receiving_epa",
                   "yards_per_reception", "receiving_yards_after_catch", "yac_per_reception"),
                  "targets", 50, "targets"),
}
FIRST_SEASON = {
    "receiving_yards_after_catch": build.FIRST_PBP_SEASON,
    "yac_per_reception": build.FIRST_PBP_SEASON,
    "yards_after_contact": build.FIRST_CONTACT_SEASON,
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
}
RECEIVING_CONTEXT = re.compile(r"\b(receiv\w*|reception\w*|catch\w*|caught)\b", re.I)
# "touchdown passes" means receiving when the claim says the player caught them
CAUGHT = re.compile(r"\b(caught|catch\w*|hauled)\b", re.I)
PASS_WORDS = ("passes", "touchdown passes", "touchdown pass", "td passes")
THREW = re.compile(r"\b(threw|thrown|attempted)\b", re.I)
# Claims say "allowed 12.8 points per game" while the router copies only "points per game"
ALLOWED = re.compile(r"\b(allow\w*|gave up|giv\w+ up|conced\w*|surrender\w*)\b", re.I)
SCORED = re.compile(r"\b(scor\w*)\b", re.I)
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
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-_/]", " ", text.lower())).split())


@functools.lru_cache(maxsize=1)
def _aliases():
    """{"player"|"team": {phrase: stat id}}"""
    config = yaml.safe_load((CONFIG_DIR / "aliases.yaml").read_text(encoding="utf-8"))
    out = {}
    for scope, stats in config.items():
        out[scope] = {}
        for stat, phrases in stats.items():
            for phrase in (stat, *phrases):
                if out[scope].setdefault(_fold(phrase), stat) != stat:
                    raise ValueError(f"alias {phrase!r} names two {scope} stats")
    return out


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


def _check_recorded(stat, season):
    parts = RATIOS.get(stat, (stat,))
    if season < FIRST_SEASON.get(stat, build.FIRST_STATS_SEASON):
        raise _Failure("out_of_coverage")
    for part in parts:
        first, last = build.UNRECORDED.get(part, (1, 0))
        if first <= season <= last:
            raise _Failure("out_of_coverage")


def _family(stat):
    return next((name for name, spec in FAMILIES.items() if stat in spec[0]), None)


def _value_sql(stat):
    if stat in RATIOS:
        top, bottom = RATIOS[stat]
        return f"{top}::DOUBLE / nullif({bottom}, 0)"
    return stat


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
        elif phrase in ("sacks", "interceptions"):
            if group in DEFENSE_GROUPS:
                stat = f"def_{phrase}"
            elif position == "QB":
                stat = "sacks_suffered" if phrase == "sacks" else "passing_interceptions"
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
        if stat is None:
            raise _Failure("unknown_stat")
        return stat

    # --- rows ---

    def _row(self, entity, entity_id, stat, value, *, season=None, week=None, through_week=None,
             column=None, game_id=None, label, rank=None, n_ranked=None, qualifier=None, source,
             contact_or_model=False):
        if through_week is None and season == CURRENT_SEASON:
            through_week = self.through_week
        return {"entity": entity, "entity_id": entity_id, "season": season, "week": week,
                "through_week": through_week, "stat": stat, "column": column, "game_id": game_id,
                "label": label, "value": value, "rank": rank, "n_ranked": n_ranked, "qualifier": qualifier,
                "source": source, "measure": "source_specific" if contact_or_model else "box_score",
                "as_of": self.as_of}

    def _player_row(self, pid, stat, value, season, **extra):
        held = self._seasons[pid]
        name = held[season if season in held else max(held)][0]
        if stat == "yards_after_contact":
            source = CONTACT
        elif stat in ("receiving_yards_after_catch", "yac_per_reception"):
            source = build.PBP
        else:
            source = PLAYER_STATS
        column = None if stat in RATIOS or stat == "yards_after_contact" else stat
        return self._row(name, pid, stat, value, season=season, column=column,
                         label=LABELS.get(stat, stat.replace("_", " ")), source=source,
                         contact_or_model="epa" in stat or stat == "yards_after_contact", **extra)

    # --- tools ---

    def _player_season(self, context, player, season, stat):
        wanted = season if isinstance(season, list) else [season]
        if not 1 <= len(wanted) <= MAX_SEASONS:
            raise _Failure("bad_request")
        seasons = [_season(s) for s in wanted]
        pid, stat_id = self._player(player, seasons, context, stat)
        rows = []
        for year in seasons:
            _check_recorded(stat_id, year)
            found = self._rows(f"SELECT {_value_sql(stat_id)} FROM player_season "
                               "WHERE player_id = ? AND season = ?", [pid, year])
            if not found or found[0][0] is None:
                raise _Failure("not_found")
            rows.append(self._player_row(pid, stat_id, found[0][0], year))
        return rows

    def _player_career(self, context, player, stat):
        pid, stat_id = self._player(player, None, context, stat)
        held = sorted(self._seasons[pid])
        # The data starts in 1999, so a 1999 row may be the middle of a career.
        if held[0] <= build.FIRST_STATS_SEASON:
            raise _Failure("out_of_coverage")
        for year in held:
            _check_recorded(stat_id, year)
        top, bottom = RATIOS.get(stat_id, (stat_id, None))
        activity = FAMILIES[_family(stat_id)][1] if _family(stat_id) else None
        activity = "receptions" if activity == "targets" else activity
        gap = f"{top} IS NULL AND coalesce({activity}, 0) > 0" if activity else f"{top} IS NULL"
        total, under, gaps = self._rows(
            f"SELECT sum({top}), {f'sum({bottom})' if bottom else 'NULL'}, count(*) FILTER ({gap}) "
            "FROM player_season WHERE player_id = ?", [pid])[0]
        if total is None or gaps or (bottom and not under):
            raise _Failure("not_found")
        value = total / under if bottom else (int(total) if total == int(total) else float(total))
        row = self._player_row(pid, stat_id, value, held[-1])
        through = self.through_week if held[-1] == CURRENT_SEASON else None
        return [{**row, "season": None, "through_week": through, "label": f"career {row['label']}"}]

    def _ranking(self, stat, season, minimum):
        """[(player id, value, rank, n)] for one season and the text of the qualifier applied."""
        family = _family(stat)
        where, qualifier = "", "all players with a row"
        if family:
            _, column, default, unit = FAMILIES[family]
            minimum = default if minimum is None else minimum
            if minimum > 0:
                _check_recorded(column, season)
                where, qualifier = f"AND {column} >= {int(minimum)}", f"min {int(minimum)} {unit}"
        found = self._rows(f"""
            SELECT player_id, value, rank() OVER (ORDER BY round(value, 9) DESC), count(*) OVER ()
            FROM (SELECT player_id, {_value_sql(stat)} AS value FROM player_season
                  WHERE season = ? {where})
            WHERE value IS NOT NULL ORDER BY value DESC, player_id""", [season])
        return found, qualifier

    def _player_rank(self, context, player, season, stat, min_attempts=None):
        season = _season(season)
        minimum = None if min_attempts is None else _int(min_attempts, 0)
        pid, stat_id = self._player(player, [season], context, stat)
        _check_recorded(stat_id, season)
        own = self._rows(f"SELECT {_value_sql(stat_id)} FROM player_season "
                         "WHERE player_id = ? AND season = ?", [pid, season])
        if not own or own[0][0] is None:
            raise _Failure("not_found")
        found, qualifier = self._ranking(stat_id, season, minimum)
        if not found:
            raise _Failure("not_found")
        rank = next((r for p, _, r, _ in found if p == pid), None)
        if rank is None:
            qualifier += " (player does not qualify)"
        return [self._player_row(pid, stat_id, own[0][0], season, rank=rank, n_ranked=found[0][3],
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
        stat_id = _aliases()["player"].get(_fold(stat))
        if stat_id is None:
            return self._team_leaders(season, self._team_stat(stat, context), n)
        _check_recorded(stat_id, season)
        # Only rates need a volume floor to lead a league.
        found, qualifier = self._ranking(stat_id, season, None if stat_id in RATIOS else 0)
        if not found:
            raise _Failure("not_found")
        return [self._player_row(pid, stat_id, value, season, rank=rank, n_ranked=total, qualifier=qualifier)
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
