"""Typed lookups over cache/stats/nfl.duckdb that return rows with their source and as-of date.

A name, team or stat that cannot be pinned to one thing returns an error, never a near guess, and absent
data is never reported as zero. With the claim text, a limit the claim puts on its number (a team, a span of games,
one game, a position) is carried by the lookup or the lookup is refused: no row beats the closest row.
"""

import csv
import functools
import math
import re
import unicodedata
from datetime import date
from pathlib import Path

import duckdb
import yaml

from src.stats import build, fit, scope
from src.stats.fit import CURRENT_SEASON, GAME_COUNT_POSITIONS, RECORD_WORDS, Claim, Game
from src.stats.fit import Failure as _Failure

ROOT = build.ROOT
CONFIG_DIR = ROOT / "configs" / "stats"
MAX_SEASONS = 3
MAX_CONNECTION_SEASONS = 12
# the answer prompt takes at most this many stat passages, so a longer answer is refused whole
MAX_ROWS = 5

# tool: (required args, optional args). "filters" comes from the claim text (fit.py), never from the router.
TOOLS = {
    "player_season": (("player", "season", "stat"), ("through_week", "weeks", "filters")),
    "player_career": (("player", "stat"), ("filters",)),
    "player_rank": (("player", "season", "stat"), ("min_attempts", "through_week", "weeks", "filters")),
    "team_season": (("team", "season", "stat"), ("through_week", "weeks", "filters")),
    "team_rank": (("team", "season", "stat"), ("through_week", "weeks", "filters")),
    "game": (("team", "season"), ("week", "opponent", "filters")),
    "leaders": (("season", "stat", "n"), ("through_week", "weeks", "filters")),
    "player_game": (("player", "season"), ("stat", "week", "opponent")),
    "connection": (("passer", "receiver"), ("season", "through_week", "weeks", "filters")),
    "team_record": (("team", "season"), ("through_week", "weeks", "filters")),
}

PLAYER_STATS = "nflverse player_stats"
CONTACT = "Pro Football Reference (via nflverse)"
PER_GAME = "_per_game"
# player_week_rate columns as the season and week views name them; three would collide with box score counts
RATE_VIEW = {c: f"rate_{c}" if c in ("carries", "targets", "receptions") else c for c in build.RATE_COLUMNS}
RATE_PARTS = set(RATE_VIEW.values())
# stat: (SQL template over the columns it names, those columns, "rate" or "count"). A template reads the season
# table as written and the weekly table or a career as sums of each column, so one definition serves all three.
DERIVED = {
    "yards_per_carry": ("{rushing_yards}::DOUBLE / nullif({carries}, 0)", ("rushing_yards", "carries"), "rate"),
    "yards_per_reception": ("{receiving_yards}::DOUBLE / nullif({receptions}, 0)",
                            ("receiving_yards", "receptions"), "rate"),
    "yac_per_reception": ("{receiving_yards_after_catch}::DOUBLE / nullif({receptions}, 0)",
                          ("receiving_yards_after_catch", "receptions"), "rate"),
    # player_stats EPA counts two-point tries (D132), so every player EPA comes from player_week_rate
    "passing_epa": ("{dropback_epa}", ("dropback_epa",), "count"),
    "rushing_epa": ("{carry_epa}", ("carry_epa",), "count"),
    "receiving_epa": ("{target_epa}", ("target_epa",), "count"),
    "epa_per_dropback": ("{dropback_epa} / nullif({dropbacks}, 0)", ("dropback_epa", "dropbacks"), "rate"),
    "epa_per_throw": ("{throw_epa} / nullif({throws}, 0)", ("throw_epa", "throws"), "rate"),
    "epa_per_carry": ("{carry_epa} / nullif({rate_carries}, 0)", ("carry_epa", "rate_carries"), "rate"),
    "epa_per_target": ("{target_epa} / nullif({rate_targets}, 0)", ("target_epa", "rate_targets"), "rate"),
    "epa_per_reception": ("{reception_epa} / nullif({rate_receptions}, 0)", ("reception_epa", "rate_receptions"),
                          "rate"),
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
    "rushing_success_rate": ("100.0 * {carry_successes} / nullif({rate_carries}, 0)",
                             ("carry_successes", "rate_carries"), "rate"),
    "receiving_success_rate": ("100.0 * {target_successes} / nullif({rate_targets}, 0)",
                               ("target_successes", "rate_targets"), "rate"),
    "cpoe": ("{cpoe_sum} / nullif({cpoe_n}, 0)", ("cpoe_sum", "cpoe_n"), "rate"),
    "scrimmage_yards": ("coalesce({rushing_yards}, 0) + coalesce({receiving_yards}, 0)",
                        ("rushing_yards", "receiving_yards"), "count"),
    "touches": ("coalesce({carries}, 0) + coalesce({receptions}, 0)", ("carries", "receptions"), "count"),
    "total_tds": ("coalesce({rushing_tds}, 0) + coalesce({receiving_tds}, 0) + coalesce({special_teams_tds}, 0)",
                  ("rushing_tds", "receiving_tds", "special_teams_tds"), "count"),
    "combined_tds": ("coalesce({passing_tds}, 0) + coalesce({rushing_tds}, 0) + coalesce({receiving_tds}, 0) "
                     "+ coalesce({special_teams_tds}, 0) + coalesce({def_tds}, 0) + coalesce({fumble_return_tds}, 0)",
                     ("passing_tds", "rushing_tds", "receiving_tds", "special_teams_tds", "def_tds",
                      "fumble_return_tds"), "count"),
    "defensive_tds": ("coalesce({def_tds}, 0) + coalesce({fumble_return_tds}, 0)",
                      ("def_tds", "fumble_return_tds"), "count"),
}
# target_share needs the team's targets, so it is its own query (build.target_share_sql); its parts are for coverage
SHARES = {"target_share": ("targets",), "target_share_season": ("targets",)}
COLUMNS = (*build.PLAYER_COLUMNS, "receiving_air_yards", "passing_air_yards", "rushing_first_downs",
           "rushes_10_plus", "rushes_20_plus", "red_zone_targets", "red_zone_carries",
           "receiving_yards_after_catch", "yards_after_contact", "special_teams_tds", "fumble_return_tds")
COUNTING = tuple(c for c in COLUMNS if c != "games") + ("scrimmage_yards", "touches", "total_tds", "combined_tds",
                                                        "defensive_tds")
PLAYER_IDS = {*COLUMNS, *DERIVED, *SHARES, *(f"{c}{PER_GAME}" for c in COUNTING)}
# stats whose value is one nflverse player_stats column, by the column's name
NFLVERSE_COLUMN = {c: c for c in (*build.PLAYER_COLUMNS, "receiving_air_yards", "passing_air_yards",
                                  "rushing_first_downs", "receiving_yards_after_catch")
                   if c not in build.WEEKLY_EPA} | {"rushes_10_plus": "rushing_10", "rushes_20_plus": "rushing_20"}
PBP_PARTS = {"receiving_yards_after_catch", "red_zone_targets", "red_zone_carries", "rush_successes",
             "rush_success_plays", "cpoe_sum", "cpoe_n"} | RATE_PARTS
# in a weekly window these come from pbp, so they start with it
WEEKLY_PBP = {"rushing_first_downs", "rushes_10_plus", "rushes_20_plus"}
WEEKLY_NONE = {"yards_after_contact"}  # no weekly source
SOURCE_SPECIFIC = {"yards_after_contact", "cpoe", "rushing_success_rate", "receiving_success_rate",
                   "receiving_air_yards", "passing_air_yards", "adot", "air_yards_per_attempt"}
FAMILIES = {  # family: (stats, qualifier column, default minimum, unit)
    "passing": (("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                 "sacks_suffered", "passing_epa", "epa_per_dropback", "epa_per_throw", "completion_pct",
                 "yards_per_attempt", "passer_rating", "sack_rate", "passing_air_yards", "air_yards_per_attempt",
                 "cpoe"),
                "attempts", 200, "pass attempts"),
    "rushing": (("carries", "rushing_yards", "rushing_tds", "rushing_epa", "yards_per_carry",
                 "yards_after_contact", "rushing_first_downs", "rushes_10_plus", "rushes_20_plus",
                 "red_zone_carries", "rushing_success_rate", "epa_per_carry"), "carries", 100, "carries"),
    "receiving": (("receptions", "targets", "receiving_yards", "receiving_tds", "receiving_epa",
                   "yards_per_reception", "receiving_yards_after_catch", "yac_per_reception", "target_share",
                   "target_share_season", "receiving_air_yards", "adot", "catch_rate", "yards_per_target", "red_zone_targets",
                   "epa_per_target", "epa_per_reception", "receiving_success_rate"),
                  "targets", 50, "targets"),
}
# the "best" of these is the lowest
LOWER_IS_BETTER = ("sack_rate", "passing_interceptions", "sacks_suffered")
# A per game rank also needs this share of the season's games, measured by the most games anyone played in it
GAMES_SHARE = 0.5
FIRST_PBP = build.FIRST_PBP_SEASON
FIRST_SEASON = {
    "receiving_yards_after_catch": FIRST_PBP,
    "yac_per_reception": FIRST_PBP,
    "yards_after_contact": build.FIRST_CONTACT_SEASON,
    **{c: FIRST_PBP for c in ("red_zone_targets", "red_zone_carries", "cpoe_sum", "cpoe_n", "cpoe", *RATE_PARTS)},
}
LABELS = {
    # a game without a stat has no row, so this can fall short of the games he dressed for
    "games": "games with a recorded stat",
    "attempts": "pass attempts", "passing_tds": "passing touchdowns",
    "passing_interceptions": "interceptions thrown", "sacks_suffered": "times sacked",
    "passing_epa": "total EPA on dropbacks (sacks and scrambles included, penalty plays left out)",
    "rushing_tds": "rushing touchdowns", "rushing_epa": "total rushing EPA (penalty plays left out)",
    "receiving_tds": "receiving touchdowns", "receiving_epa": "total receiving EPA (on targets, penalty plays left out)",
    "epa_per_dropback": "EPA per dropback (sacks and scrambles included, penalty plays left out)",
    "epa_per_throw": "EPA per pass attempt (sacks and scrambles not counted, penalty plays left out)",
    "epa_per_carry": "EPA per carry (scrambles count, kneels do not, penalty plays left out)",
    "epa_per_target": "EPA per target (penalty plays left out)",
    "epa_per_reception": "EPA per reception (penalty plays left out)",
    "receiving_success_rate": "receiving success rate per target (percent, penalty plays left out)",
    "receiving_yards_after_catch": "receiving yards after catch",
    "yac_per_reception": "yards after catch per reception",
    "def_sacks": "defensive sacks",
    "def_interceptions": "defensive interceptions", "def_tackles_solo": "solo tackles",
    "def_tackles_for_loss": "tackles for loss", "def_qb_hits": "quarterback hits",
    "def_pass_defended": "passes defended", "def_fumbles_forced": "forced fumbles",
    "def_tds": "interception return touchdowns",
    "fumble_return_tds": "fumble return touchdowns on defense",
    "special_teams_tds": "return touchdowns on special teams (kicks and punts)",
    "defensive_tds": "defensive touchdowns (interception and fumble returns)",
    "fg_made": "field goals made", "fg_att": "field goal attempts",
    "target_share": "target share in games played (percent of team targets in those games)",
    "target_share_season": "share of the team's season targets (percent, games he missed included)",
    "receiving_air_yards": "receiving air yards",
    "adot": "average depth of target (air yards per target)", "catch_rate": "catch rate (percent of targets)",
    "yards_per_target": "yards per target", "red_zone_targets": "red zone targets",
    "rushing_first_downs": "rushing first downs", "rushes_10_plus": "rushes of 10 or more yards",
    "rushes_20_plus": "rushes of 20 or more yards", "red_zone_carries": "red zone carries",
    "rushing_success_rate": "rushing success rate per carry (percent, penalty plays left out)",
    "completion_pct": "completion percentage (percent)",
    "yards_per_attempt": "yards per pass attempt", "passer_rating": "passer rating",
    "sack_rate": "sack rate (percent of dropbacks)", "passing_air_yards": "passing air yards",
    "air_yards_per_attempt": "air yards per pass attempt",
    "cpoe": "completion percentage over expected (percentage points)",
    "scrimmage_yards": "yards from scrimmage (rushing plus receiving)",
    "touches": "touches (rushes plus receptions)",
    "total_tds": "rushing, receiving and return touchdowns (no passing touchdowns)",
    "combined_tds": "total touchdowns of every kind (passing, rushing, receiving, return and defensive)",
}
# a team success rate is stored as a fraction and shown as the percent every claim uses
SHOWN_AS_PERCENT = ("off_success_rate", "def_success_rate")
# rates whose id has no "per"
RATE_NAMES = {"completion_pct", "passer_rating", "sack_rate", "catch_rate", "adot", "cpoe", "target_share",
              "target_share_season", "rushing_success_rate", "receiving_success_rate", "off_success_rate",
              "def_success_rate", "third_down_rate", "red_zone_td_rate", "third_down_rate_allowed",
              "red_zone_td_rate_allowed"}
PERCENT_WORDS = re.compile(r"\b(?:percent\w*|pct|rate|share)\b", re.I)
_FEW = r"(?:(?!\b(?:yards?|scor\w*|ran|rush\w*|threw|caught|passes|and)\b)[^.;])"
RECEIVING_CONTEXT = re.compile(r"\b(receiv\w*|reception\w*|catch\w*|caught)\b", re.I)
# "touchdown passes" means receiving when the claim says the player caught them
CAUGHT = re.compile(r"\b(caught|catch\w*|hauled)\b", re.I)
PASS_WORDS = ("passes", "touchdown passes", "touchdown pass", "td passes")
THREW = re.compile(r"\b(threw|thrown|attempted)\b", re.I)
# Claims say "allowed 12.8 points per game" while the router copies only "points per game"
ALLOWED = re.compile(r"\b(allow\w*|gave up|giv\w+ up|conced\w*|surrender\w*|(?:held|holding|limit\w*) (?:opponents|teams|opposing)|"
                     r"(?:opponents?|opposing \w+|teams|foes) (?:[\w.,-]+ ){1,8}?against)\b", re.I)
SCORED = re.compile(r"\b(scor\w*(?! defense)|offens\w*|put up|racked up|gained)\b", re.I)
# "allowed 25 sacks" is the offense's count; "forced 30 turnovers" is the defense's
TOOK_SACKS = re.compile(r"\b(allow\w*|gave up|giv\w+ up|surrender\w*|suffer\w*|taken|took|taking|were sacked|was sacked)\b", re.I)
FORCED = re.compile(r"\b(forc\w*|creat\w*|generat\w*|caus\w*|gain\w*|recover\w*|takeaways?)\b", re.I)
TEAM_WORDS = re.compile(r"\b(team|teams|defense|defenses|franchise)\b", re.I)
# "against the best defense" describes the opponent, not the side whose number is claimed
DEFENSE_SIDE = re.compile(r"\bdefens(?:e|es|ive|ively)\b", re.I)
OFFENSE_SIDE = re.compile(r"\boffens(?:e|es|ive|ively)\b|\b(?:against|versus|vs|facing|faced)\b[^.,]{0,40}\bdefens",
                          re.I)
# the same stat on each side of the ball
OTHER_SIDE = {"points_for": "points_against", "points_per_game": "points_allowed_per_game",
              "off_epa_per_play": "def_epa_per_play", "off_success_rate": "def_success_rate",
              "pass_attempts": "pass_attempts_allowed", "rush_attempts": "rush_attempts_allowed",
              "net_passing_yards": "net_passing_yards_allowed", "gross_passing_yards": "net_passing_yards_allowed",
              "rushing_yards": "rushing_yards_allowed", "total_yards": "yards_allowed",
              "yards_per_play": "yards_per_play_allowed", "third_down_rate": "third_down_rate_allowed",
              "red_zone_td_rate": "red_zone_td_rate_allowed"}
OTHER_SIDE |= {f"{offense}{PER_GAME}": f"{defense}{PER_GAME}" for offense, defense in OTHER_SIDE.items()
               if f"{offense}{PER_GAME}" in build.TEAM_STATS}
# stat words that already say which side of the ball they mean
SIDE_NAMED = re.compile(r"\b(?:off|offense|offensive|scored|for)\b")
RUSH_WORDS = re.compile(r"\b(carr(?:y|ies|ied)|rush\w*)\b", re.I)
TARGET_WORDS = re.compile(r"\b(target\w*|receiv\w*|catch\w*|caught)\b", re.I)
# an offensive player's "touchdowns" are not the defensive column, which only counts when the claim says so
BARE_TDS = {"touchdowns", "touchdown", "tds", "td", "touchdowns scored"}
# "total touchdowns" can take in passing ones; a phrase that lists rushing and receiving cannot
SCRIMMAGE_TDS = re.compile(r"\b(?:rush\w*|receiv\w*|scrimmage|non)\b")
MISSED = re.compile(r"\bmiss(?:ed|ing)?\b", re.I)
DEFENSIVE_TDS = re.compile(r"\bdefensive (?:touchdowns?|tds?)\b|\b(?:touchdowns?|tds?) on defense\b", re.I)
# loose wording that writers use for dropbacks and for throws alone
LOOSE_ATTEMPTS = {"epa per attempt", "epa per att", "epa att", "passing epa per attempt"}
# a claim that only says "rushing touchdowns" means those, even when the router copies "touchdowns"
QUALIFIED_TDS = {
    "rushing_tds": r"\brushing (?:touchdowns?|tds?)\b|\b(?:touchdown|td) runs?\b|"
                   rf"\b(?:ran|rush(?:ed|ing)) for {_FEW}{{0,25}}?\b(?:touchdowns?|tds?)\b",
    "receiving_tds": r"\breceiving (?:touchdowns?|tds?)\b|\b(?:touchdown|td) (?:catch(?:es)?|receptions?)\b|"
                     rf"\bcaught {_FEW}{{0,25}}?\b(?:touchdowns?|tds?)\b(?! pass)",
    "passing_tds": r"\b(?:passing|pass) (?:touchdowns?|tds?)\b|\b(?:touchdown|td) (?:pass(?:es)?|throws?)\b|"
                   rf"\b(?:threw|thrown|tossed)(?: for)? {_FEW}{{0,25}}?\b(?:touchdowns?|tds?)\b(?! pass)",
}
ANY_TDS = re.compile(r"\b(?:touchdowns?|tds?)\b", re.I)
INTERCEPTED = re.compile(r"\bintercept\w*", re.I)
_SKILL_LINE = ("receptions", "targets", "receiving_yards", "receiving_tds")
_BACK_LINE = ("carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards")
LINE_STATS = {
    "QB": ("completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions"),
    "RB": _BACK_LINE, "FB": _BACK_LINE, "WR": _SKILL_LINE, "TE": _SKILL_LINE, "K": ("fg_made", "fg_att"),
}
DEFENSE_LINE = ("def_tackles_solo", "def_sacks", "def_interceptions", "defensive_tds")
DEFENSE_GROUPS = build.DEFENSE_GROUPS
POSITION_WORDS = {
    "QB": r"(?i:\bquarterback)|\bQB\b",
    "RB": r"(?i:\b(running ?back|tailback|halfback))|\bRB\b",
    "WR": r"(?i:\b(wide ?receiver|wideout))|\bWR\b",
    "TE": r"(?i:\btight end)|\bTE\b",
    "DE": r"(?i:\bdefensive end)",
    "LB": r"(?i:\blinebacker)",
    "CB": r"(?i:\bcornerback)",
}


# the last of these before a number says what kind of yards or touchdowns it counts
PLAY_WORDS = re.compile(
    r"\b(?:(?P<run>ran|runs?|rushed|rushes|carried|carries)|(?P<throw>threw|throws?|throwing|thrown|passed|tossed|completed)|"
    r"(?P<catch>caught|catch(?:es|ing)?|hauled|receptions?)|(?P<rushing>rushing)|(?P<receiving>receiving)|(?P<passing>passing)|"
    r"(?P<other>scored|had|has|have|accounted|finished|recorded|posted|total\w*|racked|tallied|added|found|put|produced|"
    r"notched|led|reached|combined))\b", re.I)
VERB_KIND = {"run": "rushing", "throw": "passing", "catch": "receiving"}
BARE_YARDS = {"yards": "", "yds": "", "yards per game": PER_GAME, "yards a game": PER_GAME, "yds per game": PER_GAME}
_PEOPLE_WORDS = re.compile(r"[A-Z][\w.'\u2019-]*(?:\s+[A-Z][\w.'\u2019-]*)+")
_SUFFIX = re.compile(r" (?:jr|sr|ii|iii|iv|v)$")
# words the router adds around a stat that change nothing about it
_STAT_NOISE = re.compile(r"\b(?:career|season|regular|single|nfl|league|leading|most|fewest|highest|lowest|best|worst|his|her|their|"
                         r"the|overall|average|averaged)\b")
POOL_NAMES = {"QB": "quarterbacks", "RB": "running backs and fullbacks", "WR": "wide receivers", "TE": "tight ends"}
POOLS = {"QB": ("QB",), "RB": ("RB", "FB", "HB"), "WR": ("WR",), "TE": ("TE",)}
OFFENSE_POSITIONS = {"QB", "RB", "FB", "HB", "WR", "TE", "OT", "G", "C", "OL", "K", "P", "LS", "PR"}
# the positions that could have recorded a kind of stat, for telling namesakes of different eras apart
FAMILY_POSITIONS = {"passing": {"QB"}, "rushing": {"QB", "RB", "FB", "HB", "WR"}, "receiving": {"RB", "FB", "HB", "WR", "TE"}}


def _play_word(text):
    """The name of the last play word in the text ("run", "rushing", "other"), or None."""
    found = [m.lastgroup for m in PLAY_WORDS.finditer(text)]
    return found[-1] if found else None


def _qualified_tds(context):
    """The one kind of touchdown the claim means, when every mention of touchdowns in it says that kind."""
    found = {stat: len(re.findall(pattern, context, re.I)) for stat, pattern in QUALIFIED_TDS.items()}
    kinds = [stat for stat, count in found.items() if count]
    return kinds[0] if len(kinds) == 1 and found[kinds[0]] == len(ANY_TDS.findall(context)) else None


class StatsUnavailable(Exception):
    """The stats database has not been built."""


class AmbiguousName(Exception):
    pass


def _fold(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    # Writers say "20+ yard runs" and "completion %"; dropping the symbol would change the stat.
    text = text.replace("+", " plus ").replace("%", " pct ")
    text = re.sub(r"\bpercent(age)?\b", "pct", text)
    return " ".join(re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-_/]", " ", text)).split())


def _stat_phrase(words, kind):
    """The folded stat words, without the claim's own count, a team's name or filler, when that gives a known stat."""
    phrase = _fold(words)
    known = _aliases()[kind]
    # "43 touchdowns" and "43 touchdowns in 2024" must read as the bare stat in every later branch
    bare = " ".join(w for w in phrase.split() if not w.isdigit()) or phrase
    named = _TEAM_NAMES().sub("team", bare)
    tries = [phrase, bare, named, " ".join(named.replace("team team", "team").split()),
             " ".join(re.sub(r"\bteams?\b", " ", named).split())]
    tries += [" ".join(_STAT_NOISE.sub(" ", t).split()) for t in tries]
    return next((t for t in tries if t in known or t in BARE_YARDS), bare)


@functools.lru_cache(maxsize=1)
def _TEAM_NAMES():
    names = {_fold(e["name"]) for team in _teams().values() for e in team["display"] + team["aliases"]}
    return re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")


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
            if source == "label":
                raise ValueError(f"the label {phrase!r} of {scope} stat {stat} already names {owner}")
            if source == "generated":
                warnings.append(f"{scope}: {phrase!r} -> {stat} skipped, already {owner}")

    for source, config in (("hand", hand), ("generated", generated)):
        for scope, stats in config.items():
            for stat, listed in (stats or {}).items():
                # the def_tds column leaves out fumble returns, which "defensive touchdowns" always includes
                if source == "generated" and stat.startswith("def_tds"):
                    stat = stat.replace("def_tds", "defensive_tds", 1)
                for phrase in (stat, *(listed or [])):
                    add(scope, stat, phrase, source)
    for scope, bases in (("player", COUNTING), ("team", build.TEAM_COUNTING)):
        for base in bases:
            for phrase in phrases.get(scope, {}).get(base, [base]):
                for form in ("per game", "a game"):
                    add(scope, f"{base}{PER_GAME}", f"{phrase} {form}", "derived")
    for stat in sorted(PLAYER_IDS):
        add("player", stat, _label(stat), "label")
    for stat, spec in build.TEAM_STATS.items():
        add("team", stat, spec[1], "label")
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


@functools.lru_cache(maxsize=256)
def team_phrases(seasons):
    """((name, franchise codes, is a city), ...) for the seasons, longest name first, as scope.read takes them."""
    names = {}
    entries = [(code, e) for code, team in _teams().items() for e in team["display"] + team["aliases"]]
    for code, entry in entries:
        if not seasons or any(_valid(entry, s) for s in seasons):
            names.setdefault(entry["name"], set()).add(code)
    current = set(names)
    # a franchise's old name still names it in a claim about a later season
    for code, entry in entries:
        if entry["name"] not in current:
            names.setdefault(entry["name"], set()).add(code)
    full = [e["name"] for team in _teams().values() for e in team["display"]]
    return tuple((name, tuple(sorted(codes)), any(f.startswith(f"{name} ") for f in full))
                 for name, codes in sorted(names.items(), key=lambda item: (-len(item[0]), item[0])))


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


def _in(values):
    return f"IN ({', '.join(_sql_text(v) if isinstance(v, str) else str(int(v)) for v in values)})"


def _success_side(context, position):
    """"rushing" or "receiving" for a bare "success rate": the claim's words first, then the position."""
    rush, target = bool(RUSH_WORDS.search(context)), bool(TARGET_WORDS.search(context))
    if rush != target:
        return "rushing" if rush else "receiving"
    return {"RB": "rushing", "FB": "rushing", "WR": "receiving", "TE": "receiving"}.get(position)


def _bare_yards(phrase, claim):
    """"yards" takes its kind from the play word just before the number: "ran for 1,005 yards"."""
    if claim.pinned:
        kinds = {_play_word(claim.before)}
    else:
        kinds = {m.lastgroup for m in PLAY_WORDS.finditer(claim.text)} - {"other"}
    kind = kinds.pop() if len(kinds) == 1 else None
    kind = VERB_KIND.get(kind, kind)
    return f"{kind}_yards{BARE_YARDS[phrase]}" if kind in FAMILIES else None


def _from_low(end, lower_is_better, default):
    """True when a rank counts from the lowest value. end is the claim's word for it, if it has one."""
    if end in ("lowest", "highest"):
        return end == "lowest"
    if end in ("best", "worst"):
        return lower_is_better if end == "best" else not lower_is_better
    return default


def _ranked(values, from_low):
    """{key: (rank, others with the same value)}; ties share the best rank (1, 2, 2, 4)."""
    # float noise from different summing orders must not break a tie
    rounded = {key: round(value, 9) for key, value in values.items()}
    ordered = sorted(rounded.values(), reverse=not from_low)
    return {key: (ordered.index(value) + 1, ordered.count(value) - 1) for key, value in rounded.items()}


def _check_pool(filters, ranked):
    """Refuse a rank among another number of players or teams than the claim ranks: its cutoff is not this one."""
    if (filters or {}).get("of", ranked) != ranked:
        raise _Failure("unsupported_scope")


def _rate_views(con):
    """season_stats and week_stats: the box score tables with the player_week_rate sums beside them."""
    weekly = ("SELECT player_id, season, week, "
              + ", ".join(f"sum({c}) AS {name}" for c, name in RATE_VIEW.items())
              + " FROM player_week_rate GROUP BY ALL")
    totals = ", ".join(f"sum({name}) AS {name}" for name in RATE_VIEW.values())
    con.execute(f"CREATE TEMP VIEW season_stats AS SELECT * FROM player_season LEFT JOIN "
                f"(SELECT player_id, season, {totals} FROM ({weekly}) GROUP BY ALL) USING (player_id, season)")
    con.execute(f"CREATE TEMP VIEW week_stats AS SELECT * FROM player_week FULL JOIN ({weekly}) "
                "USING (player_id, season, week)")


@functools.lru_cache(maxsize=1)
def _vocabulary():
    """Every word the known stat phrases use, which therefore limits nothing in a claim."""
    return frozenset(word for phrases in _aliases().values() for phrase in phrases for word in phrase.split())


class StatStore:
    fold = staticmethod(_fold)
    vocabulary = staticmethod(_vocabulary)
    team_phrases = staticmethod(team_phrases)
    team_code = staticmethod(resolve_team)

    def __init__(self, db_path, resolver=None):
        self._con = duckdb.connect(str(db_path), read_only=True)
        _rate_views(self._con)
        self._resolver = resolver or WikipediaResolver()
        meta = dict(self._rows("SELECT key, value FROM meta"))
        self.through_week = int(meta["through_week"])
        self.as_of = meta["as_of"]
        self._schedules = {}
        self._load_people()

    def _load_people(self):
        self._named = {}  # folded name -> {player id} with a stats row
        self._shortened = {}  # first and last word of a longer folded name -> {player id}
        self._held = {}  # player id -> {season: (name, position, position group)}
        self._clubs = {}  # player id -> {season: {team}}; player_season alone keeps only his last team
        for pid, name, position, group, team, season in self._rows(
                "SELECT player_id, player_name, position, position_group, team, season FROM player_season"):
            folded = _fold(name)
            self._named.setdefault(folded, set()).add(pid)
            plain = _SUFFIX.sub("", folded).split()
            if len(plain) > 1 and f"{plain[0]} {plain[-1]}" != folded:
                self._shortened.setdefault(f"{plain[0]} {plain[-1]}", set()).add(pid)
            self._held.setdefault(pid, {})[season] = (name, position, group)
            self._clubs.setdefault(pid, {}).setdefault(season, set()).add(team)
        for pid, season, team in self._rows("SELECT DISTINCT player_id, season, team FROM player_week"):
            self._clubs.setdefault(pid, {}).setdefault(season, set()).add(team)
        self._person = {}  # player id -> (position, rookie season, last season, latest team)
        self._everyone = {}  # folded name -> [player id], players from before the data included
        for pid, name, *facts in self._rows(
                "SELECT player_id, player_name, position, rookie_season, last_season, latest_team FROM person"):
            self._person[pid] = tuple(facts)
            self._everyone.setdefault(_fold(name), []).append(pid)

    def close(self):
        self._con.close()

    def _rows(self, sql, params=()):
        return self._con.execute(sql, list(params)).fetchall()

    def execute(self, tool, args, context="", value=None, limits=()):
        """Run one lookup. With the claim as context every limit it states is applied, or the lookup is refused.

        value is the claim's number and limits the words that narrow it, both as the router read them."""
        result = {"tool": tool, "args": args, "error": None, "rows": []}
        try:
            given = self._given(tool, args)
            claim = Claim.of(context, value, given.get("stat"))
            if context:
                tool, given = fit.fit(self, tool, given, claim, value, limits)
                result["fitted"] = {"tool": tool, "args": given}
            rows = getattr(self, f"_{tool}")(claim, **given)
            if len(rows) > MAX_ROWS:
                raise _Failure("too_many_rows")
            result["rows"] = [_noted(row, claim, value) for row in rows]
        except _Failure as failure:
            result["error"] = failure.error
        except AmbiguousName:
            result["error"] = "ambiguous_name"
        return result

    @staticmethod
    def _given(tool, args):
        if tool not in TOOLS or not isinstance(args, dict):
            raise _Failure("bad_request")
        required, optional = TOOLS[tool]
        given = {k: v for k, v in args.items() if v is not None}
        if set(required) - set(given) or set(args) - set(required) - set(optional):
            raise _Failure("bad_request")
        return given

    # --- facts the claim is fitted against ---

    def people(self, text):
        """{name as the text writes it: player ids} for the players the text names in full."""
        found = {}
        for run in _PEOPLE_WORDS.finditer(text):
            words = [m.span() for m in re.finditer(r"\S+", run[0])]
            at = 0
            while at < len(words):
                step = 1
                for size in range(min(5, len(words) - at), 1, -1):
                    raw = run[0][words[at][0]:words[at + size - 1][1]]
                    name = re.sub(r"['\u2019]s?$", "", raw.rstrip(".")).rstrip(".")
                    ids = self._named.get(_fold(name)) or self._shortened.get(_fold(name))
                    if ids:
                        found[name] = ids
                        step = size
                        break
                at += step
        return found

    def active(self, ids, seasons):
        return not seasons or any(s in self._held[pid] for pid in ids for s in seasons)

    def first_season(self, pid):
        rookie = self._person.get(pid, (None, None))[1]
        return rookie or min(self._held[pid])

    def teams_by_season(self, pid):
        return self._clubs.get(pid, {})

    def _role(self, pid, seasons=None):
        """(name, position, position group) in the last of the seasons he has, or in his last season."""
        held = self._held[pid]
        return held[max([s for s in (seasons or held) if s in held] or held)]

    def position(self, pid, season):
        return self._role(pid, [season])[1]

    def plays(self, pid, season, pool):
        return self.position(pid, season) in POOLS[pool]

    @functools.lru_cache(maxsize=1)
    def stadiums(self):
        found = self._rows("SELECT DISTINCT stadium FROM game WHERE stadium IS NOT NULL")
        return tuple(sorted((name for (name,) in found), key=lambda name: (-len(name), name)))

    def last_week(self, season):
        """The last regular season week the data holds."""
        if season == CURRENT_SEASON:
            return self.through_week
        found = self._rows("SELECT max(week) FROM game WHERE season = ? AND game_type = 'REG'", [season])
        return found[0][0] or self.through_week

    def _schedule(self, season):
        """{team: [Game]} of the finished regular season games, in order."""
        if season not in self._schedules:
            out = self._schedules[season] = {}
            for game_id, week, home, away, home_score, away_score, division, location, day, weekday, kickoff, stadium in \
                    self._rows("SELECT game_id, week, home_team, away_team, home_score, away_score, div_game, location, "
                               "gameday, weekday, gametime, stadium FROM game WHERE season = ? AND game_type = 'REG' "
                               "AND home_score IS NOT NULL ORDER BY week, gameday", [season]):
                shared = dict(game_id=game_id, week=week, day=date.fromisoformat(day[:10]), weekday=weekday or "",
                              kickoff=kickoff or "", stadium=stadium or "", division=bool(division))
                neutral = location == "Neutral"
                out.setdefault(home, []).append(Game(
                    team=home, opponent=away, home=True, venue=None if neutral else "home",
                    points_for=home_score, points_against=away_score, **shared))
                out.setdefault(away, []).append(Game(
                    team=away, opponent=home, home=False, venue=None if neutral else "away",
                    points_for=away_score, points_against=home_score, **shared))
        return self._schedules[season]

    def games(self, season, code=None, pid=None):
        """A team's finished regular season games, or the ones where the player has a stat."""
        schedule = self._schedule(season)
        if pid is None:
            return schedule.get(code, [])
        played = self._rows("SELECT week, team FROM player_week WHERE player_id = ? AND season = ?", [pid, season])
        return sorted((g for week, team in played for g in schedule.get(team, ()) if g.week == week),
                      key=lambda g: g.week)

    @staticmethod
    def listed_teams(codes, season):
        return _listed(team_name(code, season) for code in sorted(codes))

    @staticmethod
    def game_text(games, season):
        """How a row names one game, or every game against one opponent."""
        versus = f"against the {team_name(games[0].opponent, season)}"
        if len(games) == 1:
            return f"week {games[0].week} {versus}"
        return f"{len(games)} games {versus} (weeks {_listed(g.week for g in games)})"

    # --- who and which stat ---

    def find_player(self, name, seasons, claim, stat_words):
        """The one player the name means. seasons is None for a career."""
        if not isinstance(name, str) or not name.strip():
            raise _Failure("bad_request")

        def played(pid):
            return pid in self._held and (seasons is None or any(s in self._held[pid] for s in seasons))

        folded = _fold(name)
        exact = sorted(p for p in self._named.get(folded, ()) if played(p))
        # a player listed under a longer name ("Jr.", a hyphenated surname) than the claim uses
        longer = sorted(p for p in self._shortened.get(folded, ()) if played(p) and p not in exact)
        ids = exact or longer
        if not ids:
            hint = seasons[0] if seasons else None
            ids = sorted(p for p in self._resolver(name, claim.text, hint) if played(p))
        if not ids:
            raise _Failure("not_found")
        ids = [p for p in ids if self._on_named_team(p, seasons, claim)] \
            or [p for p in longer if self._on_named_team(p, seasons, claim)]
        if len(ids) > 1:
            ids = self._narrow(ids, seasons, claim, stat_words)
        if len(ids) != 1:
            raise _Failure("ambiguous_name")
        if ids[0] in exact and self._a_defender_fits_better(ids[0], longer, seasons, claim, stat_words):
            raise _Failure("ambiguous_name")
        if seasons is None:
            self._rule_out_older(folded, ids[0], claim, stat_words)
        return ids[0]

    def _on_named_team(self, pid, seasons, claim):
        """False when the claim puts him on a team he had no game for in these seasons."""
        clubs = self._clubs.get(pid, {})
        then = {t for s, teams in clubs.items() if seasons is None or s in seasons for t in teams}
        if claim.own and not any(codes & then for codes in claim.own):
            return False
        ever = {t for teams in clubs.values() for t in teams} | {self._person.get(pid, (None,) * 4)[3]}
        return not claim.described or any(codes & ever for codes in claim.described)

    def _narrow(self, ids, seasons, claim, stat_words):
        """Players sharing a name: keep those who recorded the stat's kind of play, then those the claim's
        team or position words fit. Which of them has a Wikipedia page is never a reason to pick one."""
        if stat_words is not None:
            stats = {self._player_stat(stat_words, pid, seasons, claim, strict=False) for pid in ids}
            if stats == {None}:
                raise _Failure("unknown_stat")
            if all(str(stat).startswith("def") for stat in stats):
                ids = [p for p in ids if self._role(p, seasons)[2] in DEFENSE_GROUPS] or ids
            # A word that means a different stat for each namesake ("sacks") says nothing about who is meant.
            family = _family(stats.pop()) if len(stats) == 1 else None
            if family:
                column = FAMILIES[family][1]
                column = "receptions" if column == "targets" else column  # targets are unrecorded in some seasons
                cut = "" if seasons is None else f"AND season {_in(seasons)}"
                ids = [p for p in ids if self._rows(
                    f"SELECT 1 FROM player_season WHERE player_id = ? AND {column} > 0 {cut} LIMIT 1", [p])] or ids
        teams = {c for codes in (*claim.own, *claim.described) for c in codes}
        ids = [p for p in ids if any(teams & held for s, held in self._clubs.get(p, {}).items()
                                     if seasons is None or s in seasons)] or ids
        positions = _positions_named(claim.text)
        return [p for p in ids if positions & {row[1] for s, row in self._held[p].items()
                                               if seasons is None or s in seasons}] or ids

    def _a_defender_fits_better(self, pid, others, seasons, claim, stat_words):
        """True when the stat is a defender's, this player is not one and a namesake with a longer name is."""
        if not others or stat_words is None or self._role(pid, seasons)[2] in DEFENSE_GROUPS:
            return False
        stat = self._player_stat(stat_words, pid, seasons, claim, strict=False) or ""
        defensive = stat.startswith("def") or (stat.startswith("sacks") and not TOOK_SACKS.search(claim.text))
        return defensive and any(self._role(p, seasons)[2] in DEFENSE_GROUPS for p in others)

    def _rule_out_older(self, folded, pid, claim, stat_words):
        """Raise when an older player shares the name, his career lies before the data and the claim could mean him."""
        family = _family(self._player_stat(stat_words, pid, None, claim, strict=False) or "")
        teams = {c for codes in (*claim.own, *claim.described) for c in codes}
        positions = _positions_named(claim.text)
        if any(year >= build.FIRST_STATS_SEASON for year in scope.years(claim.text)):
            return
        for other in self._everyone.get(folded, ()):
            position, _, last, team = self._person[other]
            if other in self._held or (last or 0) >= build.FIRST_STATS_SEASON:
                continue
            if family and position not in FAMILY_POSITIONS[family]:
                continue
            if (teams and team not in teams) or (positions and position not in positions):
                continue
            raise _Failure("ambiguous_name")

    def _player_stat(self, words, pid, seasons, claim, strict=True):
        """The stat id the words mean for this player. Without strict, None for words that name no stat."""
        if not isinstance(words, str):
            raise _Failure("bad_request")
        phrase = _stat_phrase(words, "player")
        _, position, group = self._role(pid, seasons)
        context = claim.text
        stat = _aliases()["player"].get(phrase)
        if phrase in BARE_YARDS and stat is None:
            stat = _bare_yards(phrase, claim)
        elif phrase in ("success rate", "success pct"):
            side = _success_side(context, position)
            stat = f"{side}_success_rate" if side else None
        elif phrase in LOOSE_ATTEMPTS and phrase != "passing epa per attempt" and position != "QB":
            stat = {"RB": "epa_per_carry", "FB": "epa_per_carry", "WR": "epa_per_target",
                    "TE": "epa_per_target"}.get(position, stat)
        elif phrase in ("yac", "yards after catch", "yards after the catch"):
            if "after contact" in context.lower() and phrase == "yac":
                stat = "yards_after_contact"
            elif phrase != "yac" or position in ("WR", "TE") or RECEIVING_CONTEXT.search(context):
                stat = "receiving_yards_after_catch"
        elif phrase in PASS_WORDS and position != "QB" and CAUGHT.search(claim.said or context):
            stat = "receptions" if phrase == "passes" else "receiving_tds"
        elif phrase in ("passes", "pass") and INTERCEPTED.search(context):
            stat = "passing_interceptions" if position == "QB" else "def_interceptions"
        elif stat == "passing_interceptions" and group in DEFENSE_GROUPS:
            stat = "def_interceptions"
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

    def _player_stats(self, words, pid, seasons, claim, whole=False):
        """The stat ids to answer with. Wording with more than one common meaning gets a row for each.

        whole says the row will cover one full season, which the share of season targets needs."""
        stat = self._player_stat(words, pid, seasons, claim)
        base, per_game = _split(stat)
        phrase = _stat_phrase(words, "player")
        _, position, group = self._role(pid, seasons)
        if base == "games" and (position not in GAME_COUNT_POSITIONS or MISSED.search(claim.said)):
            raise _Failure("out_of_coverage")
        if stat == "target_share" and whole and len(self._clubs[pid].get(seasons[0], ())) == 1:
            return ["target_share", "target_share_season"]
        if stat == "epa_per_dropback" and phrase in LOOSE_ATTEMPTS:
            return ["epa_per_dropback", "epa_per_throw"]
        if base != "total_tds" or SCRIMMAGE_TDS.search(phrase):
            return [stat]
        suffix = PER_GAME if per_game else ""
        if DEFENSIVE_TDS.search(claim.said):
            return [f"defensive_tds{suffix}"]
        meant = _qualified_tds(claim.said)
        if meant:
            if meant == "passing_tds" and position != "QB" and CAUGHT.search(claim.said):
                meant = "receiving_tds"
            return [f"{meant}{suffix}"]
        if group in DEFENSE_GROUPS:
            kinds = ["total_tds", "defensive_tds", "combined_tds"]
        elif position == "QB" or self._threw_a_touchdown(pid, seasons):
            kinds = ["passing_tds", "total_tds", "combined_tds"]
        else:
            return [stat]
        # one row per season is all the row limit leaves room for
        kinds = kinds[-1:] if seasons and len(seasons) > 1 else kinds
        return [f"{kind}{suffix}" for kind in kinds]

    def _threw_a_touchdown(self, pid, seasons):
        cut = "" if seasons is None else f"AND season {_in(seasons)}"
        return bool(self._rows(f"SELECT 1 FROM player_season WHERE player_id = ? AND passing_tds > 0 {cut} LIMIT 1", [pid]))

    def _team_stats(self, words, claim):
        """The team stat ids the words mean: two when the number's clause speaks of both sides of the ball."""
        if not isinstance(words, str):
            raise _Failure("bad_request")
        phrase = _stat_phrase(words, "team")
        stat, said = _aliases()["team"].get(phrase), claim.said
        if phrase in ("passes", "pass") and THREW.search(said):
            stat = "pass_attempts"
        if stat not in build.TEAM_STATS:
            raise _Failure("unknown_stat")
        base = stat[:-len(PER_GAME)] if stat.endswith(PER_GAME) else stat
        if base == "sacks" and TOOK_SACKS.search(said):
            return [f"sacks_allowed{stat[len(base):]}"]
        if base == "turnovers" and FORCED.search(said):
            return [f"takeaways{stat[len(base):]}"]
        if stat not in OTHER_SIDE or SIDE_NAMED.search(phrase):
            return [stat]
        allowed = ALLOWED.search(said) or (DEFENSE_SIDE.search(said) and not OFFENSE_SIDE.search(said))
        if not allowed:
            return [stat]
        return [stat, OTHER_SIDE[stat]] if SCORED.search(said) else [OTHER_SIDE[stat]]

    # --- rows ---

    def _row(self, entity, entity_id, stat, value, *, season=None, week=None, through_week=None,
             column=None, game_id=None, label, rank=None, n_ranked=None, counted_from=None, ties=0, qualifier=None,
             source, source_specific=False, from_week=None, opponent=None, meetings=None, passer_id=None, seasons=None,
             limit=None):
        """limit names the part of the season or career a row covers, for the label and for whoever matches rows."""
        if through_week is None and (season == CURRENT_SEASON or CURRENT_SEASON in (seasons or ())):
            through_week = self.through_week
        return {"entity": entity, "entity_id": entity_id, "season": season, "week": week,
                "through_week": through_week, "from_week": from_week, "stat": stat, "column": None if limit else column,
                "game_id": game_id, "opponent": opponent, "meetings": meetings, "passer_id": passer_id,
                "seasons": seasons, "filter": limit,
                "label": f"{label} ({limit} only)" if limit else label, "value": value, "note": None,
                "rank": rank, "n_ranked": n_ranked, "counted_from": counted_from, "ties": ties, "qualifier": qualifier,
                "source": source, "measure": "source_specific" if source_specific else "box_score",
                "as_of": self.as_of}

    def _player_row(self, pid, stat, value, season, windowed=False, **extra):
        name = self._role(pid, [season])[0]
        base, _ = _split(stat)
        names = {base, *_parts(stat)}
        if base == "yards_after_contact":
            source = CONTACT
        elif names & PBP_PARTS or (windowed and names & WEEKLY_PBP):
            source = build.PBP
        else:
            source = PLAYER_STATS
        column = None if windowed or stat != base else NFLVERSE_COLUMN.get(base)
        return self._row(name, pid, stat, _tidy(value, stat), season=season, column=column,
                         label=extra.pop("label", _label(stat)), source=source,
                         source_specific="epa" in stat or base in SOURCE_SPECIFIC, **extra)

    # --- player values ---

    def _window(self, season, through_week, weeks):
        """(first week, last week) of a partial season request, or None for the whole season."""
        if through_week is not None and weeks is not None:
            raise _Failure("bad_request")
        if through_week is not None:
            first, last = 1, _int(through_week, 1)
        elif weeks is None:
            return None
        elif not isinstance(weeks, (list, tuple)) or len(weeks) != 2:
            raise _Failure("bad_request")
        else:
            first, last = _int(weeks[0], 1), _int(weeks[1], 1)
        if first > last:
            raise _Failure("bad_request")
        if season == CURRENT_SEASON and last > self.through_week:
            raise _Failure("out_of_coverage")
        return first, last

    def _season_value(self, pid, stat, season):
        if stat == "target_share_season":
            found = self._rows(
                "SELECT 100.0 * p.targets / nullif(sum(t.targets), 0) FROM player_season p "
                "JOIN team_target_week t ON t.season = p.season AND t.team = p.team "
                "WHERE p.player_id = ? AND p.season = ? GROUP BY p.targets", [pid, season])
        else:
            found = self._rows(f"SELECT {_sql(stat)} FROM season_stats WHERE player_id = ? AND season = ?",
                               [pid, season])
        return found[0][0] if found else None

    def _weeks_value(self, pid, stat, season, weeks_sql):
        """The stat over the weeks of one season that weeks_sql keeps."""
        base, _ = _split(stat)
        if base in SHARES:
            share = build.target_share_sql(f"AND {weeks_sql}", f"AND player_id = {_sql_text(pid)} AND season = {season}")
            found = self._rows(f"SELECT target_share FROM ({share})")
        else:
            found = self._rows(f"SELECT {_sql(stat, True)} FROM week_stats "
                               f"WHERE player_id = ? AND season = ? AND {weeks_sql}", [pid, season])
        return found[0][0] if found else None

    def _career_value(self, pid, stat, whole, parts):
        """The stat summed over whole seasons and over parts, {season: weeks}. None when a season lacks the stat."""
        base, _ = _split(stat)
        mine = f"player_id = {_sql_text(pid)}"
        spans = [f"season {_in(whole)}"] if whole else []
        spans += [f"(season = {season} AND week {_in(weeks)})" for season, weeks in parts.items()]
        if base in SHARES:
            share = build.target_share_sql(f"AND ({' OR '.join(spans)})", f"AND {mine}")
            total, gaps = self._rows(f"SELECT sum(mine) * 100.0 / nullif(sum(team_targets), 0), 0 FROM ({share})")[0]
        else:
            activity = FAMILIES[_family(stat)][1] if _family(stat) else None
            activity = "receptions" if activity == "targets" else activity
            columns = ", ".join(dict.fromkeys((*_parts(stat), "games", *([activity] if activity else []))))
            # rate sums are complete from 2015, and a season of kneels alone leaves them empty without a gap
            missing = " OR ".join(f"{part} IS NULL" for part in _parts(stat) if part not in RATE_PARTS) or "false"
            gap = f"({missing}) AND coalesce({activity}, 0) > 0" if activity else f"({missing})"
            tables = [f"SELECT {columns} FROM season_stats WHERE {mine} AND {spans[0]}"] if whole else []
            tables += [f"SELECT {columns} FROM week_stats WHERE {mine} AND {span}" for span in spans[len(tables):]]
            total, gaps = self._rows(f"SELECT {_sql(stat, True)}, count(*) FILTER ({gap}) "
                                     f"FROM ({' UNION ALL BY NAME '.join(tables)})")[0]
        return None if gaps else total

    # --- player tools ---

    def _player_season(self, claim, player, season, stat, through_week=None, weeks=None, filters=None):
        wanted = season if isinstance(season, list) else [season]
        if not 1 <= len(wanted) <= MAX_SEASONS:
            raise _Failure("bad_request")
        seasons = [_season(s) for s in wanted]
        window = self._window(max(seasons), through_week, weeks)
        filters = filters or {}
        pid = self.find_player(player, seasons, claim, stat)
        stats = self._player_stats(stat, pid, seasons, claim, whole=len(seasons) == 1 and window is None and not filters)
        rows = []
        if filters.get("beside") or "weeks" not in filters:
            for year in seasons:
                rows += [self._season_row(pid, stat_id, year, window) for stat_id in stats]
        if "weeks" in filters:
            rows += [self._filtered_row(pid, stat_id, seasons[0], filters) for stat_id in stats]
        if filters.get("together") and all(_split(s)[0] not in SHARES for s in stats):
            rows += [self._together_row(pid, stat_id, seasons) for stat_id in stats]
        return rows

    def _season_row(self, pid, stat, season, window):
        _check_recorded(stat, season, weekly=window is not None)
        if window is None:
            value, extra = self._season_value(pid, stat, season), {}
        else:
            value = self._weeks_value(pid, stat, season, f"week BETWEEN {window[0]} AND {window[1]}")
            extra = {"windowed": True, "through_week": window[1], "from_week": window[0] if window[0] > 1 else None}
        if value is None:
            raise _Failure("not_found")
        return self._player_row(pid, stat, value, season, **extra)

    def _filtered_row(self, pid, stat, season, filters):
        _check_recorded(stat, season, weekly=True)
        value = self._weeks_value(pid, stat, season, f"week {_in(filters['weeks'])}")
        if value is None:
            raise _Failure("not_found")
        return self._player_row(pid, stat, value, season, windowed=True, limit=filters["text"])

    def _together_row(self, pid, stat, seasons):
        value = self._career_value(pid, stat, seasons, {})
        if value is None:
            raise _Failure("not_found")
        row = self._player_row(pid, stat, value, max(seasons), windowed=True, seasons=sorted(seasons))
        return {**row, "season": None}

    def _player_career(self, claim, player, stat, filters=None):
        pid = self.find_player(player, None, claim, stat)
        held = sorted(self._held[pid])
        rookie = self._person.get(pid, (None, None))[1]
        # the data starts in 1999, so without a rookie season a 1999 row may be the middle of a career
        if (rookie or held[0]) < build.FIRST_STATS_SEASON or (rookie is None and held[0] == build.FIRST_STATS_SEASON):
            raise _Failure("out_of_coverage")
        whole, parts, text = self._career_span(pid, held, filters or {})
        if not whole and not parts:
            raise _Failure("not_found")
        rows = []
        for stat_id in self._player_stats(stat, pid, None, claim):
            for year in whole:
                _check_recorded(stat_id, year)
            for year in parts:
                _check_recorded(stat_id, year, weekly=True)
            total = self._career_value(pid, stat_id, whole, parts)
            if total is None:
                raise _Failure("not_found")
            last = max((*whole, *parts))
            row = self._player_row(pid, stat_id, total, last, limit=text, label=f"career {_label(stat_id)}")
            rows.append({**row, "season": None, "through_week": self.through_week if last == CURRENT_SEASON else None})
        return rows

    def _career_span(self, pid, held, filters):
        """(whole seasons, {season: weeks} for the partial ones, text) of a career cut to a team or an end date."""
        teams, until = set(filters.get("team") or ()), filters.get("until")
        whole, parts, text = [], {}, []
        for season in held:
            if until and season > until[0]:
                continue
            games = self.games(season, pid=pid)
            kept = [g.week for g in games if (not teams or g.team in teams)
                    and (not until or until[1] is None or season < until[0] or g.week <= until[1])]
            if len(kept) == len(games):
                whole.append(season)
            elif kept:
                parts[season] = kept
        if teams:
            text.append(f"with the {self.listed_teams(teams, max((*whole, *parts), default=CURRENT_SEASON))}")
        if until:
            text.append(f"through week {until[1]} of the {until[0]} season" if until[1] else f"through the {until[0]} season")
        return whole, parts, ", ".join(text) or None

    def _all_values(self, stat, season, window, teams):
        """[(player id, value, the volume column of the stat's family, games)] for a season or a part of it."""
        family = _family(stat)
        column = FAMILIES[family][1] if family else "games"
        if window is None and not teams:
            return self._rows(f"SELECT player_id, {_sql(stat)}, {column}, games FROM season_stats WHERE season = ?", [season])
        cut = f"season = {season}"
        cut += f" AND week BETWEEN {window[0]} AND {window[1]}" if window else ""
        cut += f" AND team {_in(sorted(teams))}" if teams else ""
        if _split(stat)[0] in SHARES:
            return self._rows(
                f"SELECT player_id, s.target_share, w.targets, w.games FROM ({build.target_share_sql(f'AND {cut}')}) s "
                f"JOIN (SELECT player_id, sum(targets) AS targets, sum(games) AS games FROM player_week WHERE {cut} "
                "GROUP BY player_id) w USING (player_id)")
        return self._rows(f"SELECT player_id, {_sql(stat, True)}, sum({column}), sum(games) FROM week_stats "
                          f"WHERE {cut} GROUP BY player_id")

    def _ranking(self, stat, season, minimum, window=None, pool=None):
        """({player id: value} of the players who qualify, the value of every player, the qualifier text)."""
        pool = pool or {}
        teams, position = set(pool.get("team") or ()), pool.get("position")
        found = self._all_values(stat, season, window, teams)
        family = _family(stat)
        needs, texts = [], []
        if family:
            _, column, default, unit = FAMILIES[family]
            if minimum is None:
                share = 1 if window is None else (window[1] - window[0] + 1) / self.last_week(season)
                minimum_here = math.ceil(default * min(1, share))
            else:
                minimum_here = int(minimum)
            if minimum_here > 0:
                _check_recorded(column, season, weekly=window is not None)
                needs.append((2, minimum_here))
                texts.append(f"min {minimum_here} {unit}")
        if _split(stat)[1] and minimum != 0:
            games = math.ceil(max((row[3] or 0 for row in found), default=0) * GAMES_SHARE)
            needs.append((3, games))
            texts.append(f"min {games} games")
        everyone = {row[0]: row[1] for row in found if row[1] is not None}
        qualified = {row[0]: row[1] for row in found if row[1] is not None
                     and all((row[i] or 0) >= least for i, least in needs)
                     and (position is None or self.plays(row[0], season, position))}
        qualifier = ", ".join(texts) or "all players with a row"
        if position:
            qualifier = f"{POOL_NAMES[position]} only, {qualifier}"
        if teams:
            qualifier = f"{self.listed_teams(teams, season)} players only, {qualifier}"
        return qualified, everyone, qualifier

    def _player_rank(self, claim, player, season, stat, min_attempts=None, through_week=None, weeks=None, filters=None):
        season = _season(season)
        minimum = None if min_attempts is None else _int(min_attempts, 0)
        window = self._window(season, through_week, weeks)
        pid = self.find_player(player, [season], claim, stat)
        end = (filters or {}).get("end")
        teams = set((filters or {}).get("team") or ())
        rows = []
        for stat_id in self._player_stats(stat, pid, [season], claim):
            partial = window is not None or bool(teams)
            _check_recorded(stat_id, season, weekly=partial)
            from_low = _from_low(end, _split(stat_id)[0] in LOWER_IS_BETTER, False)
            floor = minimum
            if floor is None and filters is not None and not _is_rate(stat_id) and not from_low:
                # a count led from the top needs no floor, and one would drop a part-time player from the order
                floor = 0
            qualified, everyone, qualifier = self._ranking(stat_id, season, floor, window, filters)
            if pid not in everyone or not qualified:
                raise _Failure("not_found")
            _check_pool(filters, len(qualified))
            rank, ties = _ranked(qualified, from_low).get(pid, (None, 0))
            if rank is None:
                qualifier += " (player does not qualify)"
            extra = {}
            if window:
                extra = {"through_week": window[1], "from_week": window[0] if window[0] > 1 else None}
            if teams and self._clubs[pid].get(season, set()) - teams:
                extra["limit"] = f"games with the {self.listed_teams(teams, season)}"
            rows.append(self._player_row(
                pid, stat_id, everyone[pid], season, windowed=partial, rank=rank, n_ranked=len(qualified), ties=ties,
                counted_from=None if rank is None else "lowest" if from_low else "highest", qualifier=qualifier, **extra))
        return rows

    def _line(self, pid, season):
        _, position, group = self._role(pid, [season])
        return DEFENSE_LINE if group in DEFENSE_GROUPS else LINE_STATS.get(position, ())

    def _player_game(self, claim, player, season, stat=None, week=None, opponent=None):
        """One game by week, or every game against one opponent: the asked stat, then the rest of the line."""
        season = _season(season)
        if week is None and opponent is None:
            raise _Failure("bad_request")
        pid = self.find_player(player, [season], claim, stat)
        asked = [] if stat is None else self._player_stats(stat, pid, [season], claim)
        meetings = self.games(season, pid=pid)
        # a week pins the game by itself, and the row then names the real opponent
        if week is not None:
            meetings = [g for g in meetings if g.week == _int(week, 1)]
        else:
            versus = resolve_team(opponent, season)
            meetings = [g for g in meetings if g.opponent == versus]
        if not meetings:
            raise _Failure("not_found")
        for stat_id in asked:
            _check_recorded(stat_id, season, weekly=True)
        line = [s for s in self._line(pid, season) if s not in asked]
        if len(meetings) == 1:
            plan = [(s, meetings) for s in (*asked, *line[:max(0, MAX_ROWS - len(asked))])]
        else:
            # a share over games that are weeks apart would take in the team targets between them
            plan = [(s, meetings) for s in (asked or line) if _split(s)[0] not in SHARES]
            each = [(s, [meeting]) for meeting in meetings for s in asked]
            plan += each if len(plan) + len(each) <= MAX_ROWS else []
        rows = []
        for stat_id, games in plan:
            if stat_id not in asked:
                try:
                    _check_recorded(stat_id, season, weekly=True)
                except _Failure:
                    continue
            value = self._weeks_value(pid, stat_id, season, f"week {_in(g.week for g in games)}")
            if value is None:
                if stat_id in asked:
                    raise _Failure("not_found")
                continue
            one = games[0] if len(games) == 1 else None
            row = self._player_row(pid, stat_id, value, season, windowed=True, week=one and one.week,
                                   game_id=one and one.game_id, opponent=games[0].opponent, meetings=len(games))
            base, _ = _split(stat_id)
            rows.append({**row, "column": NFLVERSE_COLUMN.get(base) if stat_id == base else None})
        if not rows:
            raise _Failure("not_found")
        return rows

    def _connection(self, claim, passer, receiver, season=None, through_week=None, weeks=None, filters=None):
        """What one receiver did on one passer's throws, summed over the asked seasons."""
        seasons = None
        if season is not None:
            wanted = season if isinstance(season, list) else [season]
            if not 1 <= len(wanted) <= MAX_CONNECTION_SEASONS:
                raise _Failure("bad_request")
            seasons = sorted({_season(s, FIRST_PBP) for s in wanted})
        if (through_week is not None or weeks is not None) and (seasons is None or len(seasons) != 1):
            raise _Failure("bad_request")
        window = self._window(seasons[0], through_week, weeks) if seasons else None
        filters = filters or {}
        # the team in the claim is the passer's and the receiver's alike, so either name can fail on it
        passer_id = self.find_player(passer, seasons, claim, "passing yards")
        receiver_id = self.find_player(receiver, seasons, claim, "receiving yards")
        if seasons is None:
            together = [s for s, teams in self._clubs[passer_id].items()
                        if teams & self._clubs[receiver_id].get(s, set())]
            if not together:
                raise _Failure("not_found")
            if min(together) < FIRST_PBP:
                raise _Failure("out_of_coverage")
        where, params = ["passer_id = ?", "receiver_id = ?"], [passer_id, receiver_id]
        where += [f"season {_in(seasons)}"] if seasons else []
        where += [f"week BETWEEN {window[0]} AND {window[1]}"] if window else []
        where += [f"week {_in(filters['weeks'])}"] if filters.get("weeks") else []
        limit = filters.get("text")
        if filters.get("team"):
            where.append(f"team {_in(filters['team'])}")
            if seasons is None and set().union(*self._clubs[receiver_id].values()) - set(filters["team"]):
                limit = f"with the {self.listed_teams(filters['team'], max(self._clubs[receiver_id]))}"
        stats = ("targets", "receptions", "receiving_yards", "receiving_tds")
        found = self._rows(f"SELECT {', '.join(f'sum({s})' for s in stats)}, list_sort(list(DISTINCT season)) "
                           f"FROM connection WHERE {' AND '.join(where)}", params)[0]
        if found[0] is None:
            raise _Failure("not_found")
        covered = seasons or found[-1]
        single = covered[0] if len(covered) == 1 else None
        name, thrown_by = self._role(receiver_id, covered)[0], self._role(passer_id)[0]
        return [self._row(name, receiver_id, stat, int(value), season=single,
                          seasons=None if single else covered, through_week=window[1] if window else None,
                          from_week=window[0] if window and window[0] > 1 else None, column=stat, limit=limit,
                          passer_id=passer_id, label=f"{_label(stat)} from {thrown_by}", source=build.PBP)
                for stat, value in zip(stats, found)]

    # --- team tools ---

    def _team_record(self, claim, team, season, through_week=None, weeks=None, filters=None):
        season = _season(season)
        window = self._window(season, through_week, weeks)
        code = resolve_team(team, season)
        games = self.games(season, code=code)
        if window:
            games = [g for g in games if window[0] <= g.week <= window[1]]
        if filters:
            games = [g for g in games if g.week in filters["weeks"]]
        if not games:
            raise _Failure("not_found")
        wins, losses, ties = (sum(g.result == kind for g in games) for kind in ("win", "loss", "tie"))
        record = f"record {wins}-{losses}-{ties} (wins-losses-ties)"
        return [self._row(team_name(code, season), code, stat, value, season=season, column=stat, label=stat,
                          through_week=window[1] if window else None, qualifier=record, source=build.SCHEDULES,
                          from_week=window[0] if window and window[0] > 1 else None, limit=filters and filters["text"])
                for stat, value in (("wins", wins), ("losses", losses), ("ties", ties))]

    def _team_values(self, season, stat, keep=None):
        """{team: value} for a season, or for the games the SQL condition keep leaves."""
        table = f"({build.team_season_sql(keep=f'season = {season} AND {keep}')})" if keep else "team_season"
        return dict(self._rows(f"SELECT team, {stat}::DOUBLE FROM {table} WHERE season = ? AND {stat} IS NOT NULL", [season]))

    def _team_row(self, code, stat, value, season, **extra):
        column, label, _, source = build.TEAM_STATS[stat]
        if not ("per_" in stat or "rate" in stat):
            value = int(value)
        return self._row(team_name(code, season), code, stat, value, season=season, column=column, label=label,
                         source=source, source_specific="epa" in stat or "success" in stat, **extra)

    def _team_season(self, claim, team, season, stat, through_week=None, weeks=None, filters=None):
        if isinstance(stat, str) and _fold(stat) in RECORD_WORDS:
            return self._team_record(claim, team, season, through_week, weeks, filters)
        season = _season(season, FIRST_PBP)
        window = self._window(season, through_week, weeks)
        code = resolve_team(team, season)
        keep = f"week BETWEEN {window[0]} AND {window[1]}" if window else None
        extra = {"through_week": window[1], "from_week": window[0] if window[0] > 1 else None} if window else {}
        if filters:
            keep, extra = f"team = '{code}' AND week {_in(filters['weeks'])}", {"limit": filters["text"]}
        rows = []
        for stat_id in self._team_stats(stat, claim):
            value = self._team_values(season, stat_id, keep).get(code)
            if value is None:
                raise _Failure("not_found")
            rows.append(self._team_row(code, stat_id, value, season, **extra))
        return rows

    def _team_rank(self, claim, team, season, stat, through_week=None, weeks=None, filters=None):
        season = _season(season, FIRST_PBP)
        window = self._window(season, through_week, weeks)
        code = resolve_team(team, season)
        rows = []
        for stat_id in self._team_stats(stat, claim):
            rows += self._team_standing(season, stat_id, window, filters, lambda team, rank: team == code)
        if not rows:
            raise _Failure("not_found")
        return rows

    def _team_standing(self, season, stat, window, limits, wanted):
        """Rows of the teams that wanted(team, rank) keeps, best rank first."""
        end = (limits or {}).get("end")
        lower = build.TEAM_STATS[stat][2]
        # the team that "led the league" in what its defense allowed allowed the least
        from_low = _from_low(end, lower, stat in OTHER_SIDE.values() if end == "led" else lower)
        values = self._team_values(season, stat, f"week BETWEEN {window[0]} AND {window[1]}" if window else None)
        extra = {"through_week": window[1], "from_week": window[0] if window[0] > 1 else None} if window else {}
        order = "lowest" if from_low else "highest"
        _check_pool(limits, len(values))
        ranked = sorted(_ranked(values, from_low).items(), key=lambda item: (item[1][0], item[0]))
        return [self._team_row(code, stat, values[code], season, rank=rank, n_ranked=len(values), ties=ties,
                               counted_from=order, qualifier=f"all teams, {order} first", **extra)
                for code, (rank, ties) in ranked if wanted(code, rank)]

    def _game(self, claim, team, season, week=None, opponent=None, filters=None):
        season = _season(season)
        if week is None and opponent is None and not filters:
            raise _Failure("bad_request")
        code = resolve_team(team, season)
        games = self.games(season, code=code)
        if filters:
            games = [g for g in games if g.week in filters["weeks"]]
        elif week is not None:
            games = [g for g in games if g.week == _int(week, 1)]
        else:
            versus = resolve_team(opponent, season)
            games = [g for g in games if g.opponent == versus]
        if not games:
            raise _Failure("not_found")
        rows = []
        for g in games:
            for side, score, home in ((g.team, g.points_for, g.home), (g.opponent, g.points_against, not g.home)):
                where = "neutral site" if g.venue is None else "home" if home else "away"
                rows.append(self._row(team_name(side, season), side, "points", score, season=season, week=g.week,
                                      column="home_score" if home else "away_score", game_id=g.game_id,
                                      source=build.SCHEDULES, label=f"points scored ({where})"))
        return rows

    def _leaders(self, claim, season, stat, n, through_week=None, weeks=None, filters=None):
        season = _season(season)
        n = _int(n, 1)
        if not isinstance(stat, str):
            raise _Failure("bad_request")
        window = self._window(season, through_week, weeks)
        filters = filters or {}
        phrase, position = _stat_phrase(stat, "player"), filters.get("position")
        stat_id = _aliases()["player"].get(phrase)
        about_teams = bool(TEAM_WORDS.search(claim.text)) and position is None
        # "led the league in sacks" means a defender unless the claim says it is about teams or quarterbacks
        if phrase in ("sacks", "interceptions"):
            stat_id = None if about_teams else f"def_{phrase}"
            if position == "QB":
                stat_id = "sacks_suffered" if phrase == "sacks" else "passing_interceptions"
        elif phrase in ("success rate", "success pct"):
            named = {position} if position else _positions_named(claim.text)
            side = _success_side(claim.text, next(iter(named))) if len(named) == 1 else None
            stat_id = f"{side}_success_rate" if side and not about_teams else None
        elif stat_id == "total_tds" and not SCRIMMAGE_TDS.search(phrase):
            stat_id = "defensive_tds" if DEFENSIVE_TDS.search(claim.said) else _qualified_tds(claim.said) or stat_id
        if stat_id not in PLAYER_IDS:
            season = _season(season, FIRST_PBP)
            rows = [row for team_stat in self._team_stats(stat, claim)
                    for row in self._team_standing(season, team_stat, window, filters, lambda team, rank: rank <= n)]
            if not rows:
                raise _Failure("not_found")
            return rows
        _check_recorded(stat_id, season, weekly=window is not None)
        from_low = _from_low(filters.get("end"), _split(stat_id)[0] in LOWER_IS_BETTER, False)
        # Only rates and per game values, or a count from the low end, need a volume floor to lead a league.
        floor = None if _is_rate(stat_id) or from_low else 0
        qualified, _, qualifier = self._ranking(stat_id, season, floor, window, filters)
        if not qualified:
            raise _Failure("not_found")
        _check_pool(filters, len(qualified))
        extra = {"through_week": window[1], "from_week": window[0] if window[0] > 1 else None} if window else {}
        order = sorted(_ranked(qualified, from_low).items(), key=lambda item: (item[1][0], item[0]))
        return [self._player_row(pid, stat_id, qualified[pid], season, windowed=window is not None, rank=rank, ties=ties,
                                 n_ranked=len(qualified), counted_from="lowest" if from_low else "highest",
                                 qualifier=qualifier, **extra)
                for pid, (rank, ties) in order if rank <= n]


# --- printing ---

def _shown(row):
    """The row's value on the scale its label names."""
    return row["value"] * 100 if row["stat"] in SHOWN_AS_PERCENT else row["value"]


def _show(value):
    if isinstance(value, int) or value == int(value):
        return f"{int(value):,}"
    return f"{scope.rounded(value, _decimals(value)):,}"


def _decimals(value):
    return 3 if abs(value) < 1 else 2


def _noted(row, claim, value):
    """The row with its value at the precision the claim writes its number in, when that number is of this kind."""
    figure = scope.located(claim.text, value) if claim.text else None
    rate = "per_" in row["stat"] or "epa" in row["stat"] or row["stat"] in RATE_NAMES
    if figure is None or not rate or scope.hedged(claim.text, figure):
        return row
    digits = len(figure[2].partition(".")[2])
    finer = any("." in other[2] for other in scope.figures(claim.text) if other != figure)
    after, said = claim.text[figure[1]:], claim.said
    percent = bool(re.match(r"\s*(?:%|percent|pct\b)", after, re.I))
    if percent != ("percent" in row["label"]) and not (not percent and PERCENT_WORDS.search(said)):
        return row
    if (digits == 0 and finer) or digits == _decimals(_shown(row)):
        return row
    return {**row, "note": scope.note(_shown(row), figure[2])}


def _listed(items):
    *head, last = [str(i) for i in items]
    return f"{', '.join(head)} and {last}" if head else last


def _period(row):
    season, week, through = row["season"], row["week"], row["through_week"]
    years, opponent = row.get("seasons"), row.get("opponent")
    if years:
        period = f"{_listed(years)} regular seasons combined"
        if CURRENT_SEASON in years:
            period += f" ({CURRENT_SEASON} season in progress through week {through})"
    elif season is None:
        period = "career"
        if through is not None:
            period += f" ({CURRENT_SEASON} season in progress through week {through})"
    elif week is not None:
        period = f"{season} week {week}"
        if opponent:
            period += f" against the {team_name(opponent, season)}"
        if season == CURRENT_SEASON:
            period += f" (season in progress through week {through})"
    elif opponent:
        period = f"{season} regular season, {row['meetings']} games against the {team_name(opponent, season)}"
        if season == CURRENT_SEASON:
            period += ", season still in progress"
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
    return period


def render_row(row):
    """One line that names the entity, the period, the value, the source and the as-of date."""
    line = f"{row['entity']}, {_period(row)}: {row['label']} = {_show(_shown(row))}"
    if row.get("note"):
        line += f" ({row['note']})"
    if row["rank"] is not None:
        line += f", rank {row['rank']} of {row['n_ranked']}"
        if row.get("counted_from"):
            line += f" counting from the {row['counted_from']}"
        if row.get("ties"):
            line += f" (tied with {row['ties']} other{'s' if row['ties'] > 1 else ''})"
    if row["qualifier"]:
        line += f" [{row['qualifier']}]"
    if row["game_id"]:
        line += f" (game {row['game_id']})"
    note = ", source-specific measure" if row["measure"] == "source_specific" else ""
    return f"{line}. Source: {row['source']}{note}, as of {row['as_of']}."
