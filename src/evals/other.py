"""Claims nothing in the corpus can settle (not_found), and claims from Joseph's scripts."""

import random
import re
from collections import Counter

from src.corpus.manifest import normalize_title
from src.evals.core import (PRIVATE, SEASONS, SEED, SPLITS, career_lines, display_name, has_value, last_name,
                            read_jsonl, sha, split_sentences,
                            spread)
from src.evals.stat import STATS, show, week_wording, wording
from src.evals.text import CARDINALS, ORDINALS, OUTSIDE

# position: [(wording, smallest, largest)]
PER_GAME = {
    "QB": [("threw for {} passing yards", 120, 380), ("threw {} touchdown passes", 2, 4)],
    "RB": [("ran for {} rushing yards", 25, 160), ("had {} rushing attempts", 8, 28)],
    "WR": [("caught {} passes", 2, 9), ("had {} receiving yards", 20, 140)],
    "TE": [("caught {} passes", 2, 8), ("had {} receiving yards", 15, 100)],
    "DL": [("recorded {} sacks", 2, 3)],
    "LB": [("recorded {} sacks", 2, 3)],
    "DB": [("intercepted {} passes", 2, 2)],
}
# position: [(wording, smallest, largest, word that would mean a page covers it)]
UNRECORDED = {
    "QB": [("had {} passes dropped by his receivers", 10, 40, r"drop")],
    "RB": [("broke {} tackles", 10, 60, r"broke\w* [\w ]*tackle|broken tackle"),
           ("gained {} yards after contact", 150, 700, r"after contact")],
    "WR": [("dropped {} passes", 2, 12, r"drop"), ("broke {} tackles", 5, 30, r"broken tackle")],
    "TE": [("dropped {} passes", 2, 9, r"drop")],
    "OL": [("recorded {} pancake blocks", 15, 90, r"pancake"),
           ("allowed {} quarterback pressures", 8, 35, r"pressure")],
    "DL": [("recorded {} quarterback pressures", 12, 60, r"pressure|hurr")],
    "LB": [("missed {} tackles", 3, 15, r"missed [\w ]*tackle"),
           ("recorded {} quarterback pressures", 8, 40, r"pressure|hurr")],
    "DB": [("missed {} tackles", 3, 15, r"missed [\w ]*tackle"),
           ("allowed {} yards in coverage", 250, 800, r"in coverage")],
}
LONG_PLAYS = {"RB": "rushing attempts", "WR": "receptions", "TE": "receptions"}
QUOTES = ("I never worried about the numbers, only about the man next to me.",
          "That was the loudest stadium I ever stood in.",
          "Coach told us to play every snap as if it were the last one.",
          "I slept maybe two hours the night before.",
          "Nobody in that locker room thought we were finished.",
          "My legs felt better in the fourth quarter than in the first.")
KINDS = ("per_game", "unrecorded", "per_game", "quote", "unrecorded", "long_plays")  # the other half
# position: stat claim columns, reused for seasons before the tables start
OLD_COLUMNS = {
    "QB": ("passing_yards", "passing_tds", "completions", "passing_interceptions"),
    "RB": ("rushing_yards", "rushing_tds", "carries", "receptions"),
    "WR": ("receptions", "receiving_yards", "receiving_tds"),
    "TE": ("receptions", "receiving_yards", "receiving_tds"),
    "DL": ("def_sacks",), "LB": ("def_sacks", "def_interceptions"), "DB": ("def_interceptions",),
    "ST": ("fg_made",),
}
RELATIVE_SEASON = re.compile(r"\b(following|next|rookie|that|same|previous) (season|year)", re.I)
GAME_WORDS = re.compile(r"\bWeek \d|\bagainst\b|\bvs\.? |\b(January|September|October|November|December) \d")
LONG_WORDS = re.compile(r"40\+|\b[4-9]\d[- ]yard|40 or more|forty", re.I)


def could_settle(data, page_id, season, teams, kind, keyword=None):
    """True if the player's page or his team's season page might confirm or refute the claim."""
    name = last_name(data.pages[page_id]["title"])
    pages = [(page_id, False)]
    pages += [(i, True) for i in team_pages(data, season, teams)]
    for target, team_page in pages:
        for section, line in data.lines(target):
            where = f"{section} {line}"
            if team_page and name not in where:
                continue
            if kind == "per_game" and (team_page or str(season) in where) and GAME_WORDS.search(where):
                return True
            if kind == "unrecorded" and re.search(keyword, line, re.I):
                return True
            if kind == "long_plays" and (team_page or str(season) in where) and LONG_WORDS.search(line):
                return True
    return False


def mentions(data, page_id, season, teams, column, value):
    """True if a player, team-season, season or list page gives this stat or number for that year."""
    name, last = display_name(data.pages[page_id]["title"]), last_name(data.pages[page_id]["title"])
    forms, keyword = {show(value), show(value).replace(",", "")}, re.compile(STATS[column][2], re.I)

    def given(line):
        return any(has_value(line, form) for form in forms)

    for section, line in data.lines(page_id):
        where = f"{section} {line}"
        if given(line) or (str(season) in where and (keyword.search(where) or " | " in line)):
            return True
        if RELATIVE_SEASON.search(line) and keyword.search(line):
            return True
    for team_page in team_pages(data, season, teams):
        for section, line in data.lines(team_page):
            if last in line and (" | " in line or keyword.search(f"{section} {line}") or given(line)):
                return True
    for target in data.reference_pages:
        if name in data.pages[target]["text"]:
            if any(name in line and (str(season) in f"{section} {line}" or given(line))
                   for section, line in data.lines(target)):
                return True
    return False


LONG_COLUMNS = {"rushing attempts": "carries", "receptions": "receptions"}


def kind_of(claim):
    """(kind, stat column, number claimed) read back from a not_found claim's words."""
    words = claim["text"]
    if "told reporters" in words:
        return "quote", None, None
    long_play = re.search(r"had (\d+) (rushing attempts|receptions) of 40 or more", words)
    if long_play:
        return "long_plays", LONG_COLUMNS[long_play[2]], float(long_play[1])
    for column, (_, phrase, _) in STATS.items():
        match = re.search(re.escape(phrase).replace(r"\{\}", r"([\d,]*\d(?:\.5)?)"), words)
        if match:
            kind = "per_game" if re.search(r"\bWeek \d", words) else "old_season"
            if kind == "per_game" or claim["claim_season"] < SEASONS[0]:
                return kind, column, float(match[1].replace(",", ""))
    return "unrecorded", None, None


def ruled_out(data, page_id, column, value, any_total):
    """True if a career total or multi-season figure on the player's page could settle the number.

    An infobox total below the number rules it out. any_total (season claims) also rejects on
    a one-season career total and on career or multi-season figures in the text.
    """
    keyword = STATS[column][2]
    keyword += r"|\bTDs?\b" if "touchdown" in keyword else r"|\bINTs?\b" if "intercept" in keyword else ""
    one_season = len(data.team_years(page_id)) <= 1
    for section, line in data.lines(page_id):
        label = re.match(r"([^:.]{0,40}):\s*(\d[\d,]*(?:\.\d+)?)", line)  # infobox "Sacks: 1.5"
        if label and re.search(keyword, label[1], re.I):
            total = float(label[2].replace(",", ""))  # a total above the number settles nothing,
            if total < value or (any_total and one_season):  # unless it is all from one season
                return True
        if not any_total:
            continue
        if " | " in line and re.search(r"career|total", line, re.I):
            return True
        for sentence in split_sentences(line):
            if (re.search(keyword, sentence, re.I)
                    and re.search(r"\d|\b(a|an|one|two|three|four|five|six|seven|eight|nine|ten|only)\b", sentence, re.I)
                    and (one_season or re.search(r"\bcareer\b|\btotal|\bseasons\b|\bgames\b|\bonly\b|"
                                                 r"(19|20)\d\d\s*(–|-|to |and )\s*(19|20)?\d\d", sentence, re.I))):
                return True
    return False


# words in the claim -> infobox labels of the same or a related career total (first match wins)
RELATED = (
    (r"of 40 or more yards", None),  # handled in over_half
    (r"receiving yards", r"receiving yards"),
    (r"after contact|rushing yards", r"rushing yards"),
    (r"passing yards", r"passing yards"),
    (r"touchdown passes", r"passing touchdowns|receiving touchdowns|\bTD"),
    (r"rushing touchdowns", r"rushing touchdowns"),
    (r"broke \d+ tackles", r"rushing (attempts|yards)|receptions|receiving yards"),
    (r"missed \d+ tackles", r"tackles"),
    (r"rushing attempts", r"rushing (attempts|yards)"),
    (r"completed|dropped by his receivers", r"completions|passing yards"),
    (r"intercept", r"interceptions|\bINT"),
    (r"caught \d+ passes|dropped \d+ passes", r"receptions|receiving yards"),
    (r"sacks|pressures", r"sacks"),
    (r"field goals", r"field goals"),
)
CHARTED = re.compile(r"pressures|after contact|broke \d+ tackles|missed \d+ tackles|in coverage|dropped|pancake")
FIRST_SACKS, FIRST_CHARTED = 1982, 2006  # official sacks; charting stats (an assumption)


def number_claimed(words):
    rest = re.sub(r"Week \d+|\b(19|20)\d\d\b|40 or more", " ", words)
    match = re.search(r"\d[\d,]*(?:\.5)?", rest)
    return float(match[0].replace(",", "")) if match else None


def over_half(data, page_id, words, value):
    """True if the number is more than half of an infobox career total of that or a related stat."""
    if "of 40 or more yards" in words:
        labels = r"rushing yards" if "rushing" in words else r"receptions|receiving yards"
    else:
        labels = next((found for claim, found in RELATED if re.search(claim, words)), None)
    if not labels:
        return False
    for _, line in data.lines(page_id):
        match = re.match(r"([^:.]{0,40}):\s*(\d[\d,]*(?:\.\d+)?)(?:\s*[–-]\s*(\d+))?", line)
        if (not match or not re.search(labels, match[1], re.I)
                or re.search(r"average|percentage|rating|long|per ", match[1], re.I)):
            continue
        # "TD–INT: 12–15" holds two totals
        total = match[3] if match[3] and "intercept" in words and "INT" in match[1] else match[2]
        if value > float(total.replace(",", "")) / 2:
            return True
    return False


def still_open(data, claim):
    """False if the stat was not tracked that season, or the subject's page can settle the claim."""
    kind, column, value = kind_of(claim)
    words, season = claim["text"], claim["claim_season"]
    if kind == "quote":
        return True
    if (re.search(r"\bsacks?\b", words) and season < FIRST_SACKS) or (CHARTED.search(words) and season < FIRST_CHARTED):
        return False
    page_id, number = claim["page_ids"][0], value if value is not None else number_claimed(words)
    if number is not None and over_half(data, page_id, words, number):
        return False
    return column is None or not ruled_out(data, page_id, column, value, kind != "per_game")


def old_season_claim(data, split, page_id, rng):
    """A stat claim, worded as usual, about a season before the tables start."""
    page = data.pages[page_id]
    columns = OLD_COLUMNS.get(page["position"])
    played = data.team_years(page_id)
    seasons = [y for y in sorted(played) if 1950 <= y < SEASONS[0]]
    if not columns or not seasons:
        return None
    season, column = rng.choice(seasons), rng.choice(columns)
    minimum, phrase, _ = STATS[column]
    value = rng.choice(list(data.stats.loc[data.stats[column] >= minimum, column]))
    if mentions(data, page_id, season, played[season], column, value):
        return None
    text = wording(display_name(page["title"]), phrase.format(show(value)), season, f"{page_id}|{season}|{column}")
    claim = data.claim(text, "not_found", "not_found", split, page_ids=[page_id], season=season)
    if not still_open(data, claim):
        return None
    data.notes[claim["claim_id"]] = {"kind": "old_season"}
    return claim


def team_pages(data, season, teams):
    """Season pages of these teams in that year, under any of the franchise's names."""
    aliases = {n for f in data.config["franchises"] if set(f["names"]) & set(teams) for n in f["names"]}
    return [data.titles[t] for t in (f"{season} {n} season" for n in sorted(aliases)) if t in data.titles]


def not_found_claim(data, split, page_id, kind, rng):
    """A claim of this kind about this player, or None if it does not fit or a page covers it."""
    page = data.pages[page_id]
    position, name = page["position"], display_name(page["title"])
    played = data.team_years(page_id)
    seasons = [y for y in sorted(played) if y <= SEASONS[1]]
    if kind == "per_game":
        seasons = [y for y in seasons if y >= 1950 and y != 1982]
    if kind == "long_plays":
        seasons = [y for y in seasons if y < SEASONS[0]]  # the tables have these counts from 1999
    if not seasons:
        return None
    season, keyword = rng.choice(seasons), None
    key = f"{page_id}|{season}|{kind}"

    if kind == "per_game" and position in PER_GAME:
        phrase, low, high = rng.choice(PER_GAME[position])
        week, phrase = rng.randint(1, 12), phrase.format(rng.randint(low, high))
        text = week_wording(name, phrase, week, season, key)
    elif kind == "unrecorded" and position in UNRECORDED:
        phrase, low, high, keyword = rng.choice(UNRECORDED[position])
        text = wording(name, phrase.format(show(rng.randint(low, high))), season, key)
    elif kind == "long_plays" and position in LONG_PLAYS:
        text = wording(name, f"had {rng.randint(2, 5)} {LONG_PLAYS[position]} of 40 or more yards", season, key)
    elif kind == "quote":
        text = f'After a game in the {season} season, {name} told reporters, "{rng.choice(QUOTES)}"'
    else:
        return None
    if could_settle(data, page_id, season, played[season], kind, keyword):
        return None
    claim = data.claim(text, "not_found", "not_found", split, page_ids=[page_id], season=season)
    if not still_open(data, claim):
        return None
    data.notes[claim["claim_id"]] = {"kind": kind}
    return claim


def not_found(data, split, count, keep=()):
    """Up to count not_found claims for one split: half worded like stat claims, half of other kinds.

    Kept claims stay and only the gap is filled.
    """
    rng = random.Random(f"{SEED}-notfound-{split}")
    used = {c["page_ids"][0] for c in keep}
    cells = {}
    for page_id in data.players(split):
        if page_id not in used:
            cells.setdefault(data.cell(page_id), []).append(page_id)
    for cell in sorted(cells):
        rng.shuffle(cells[cell])
    for claim in keep:
        data.notes[claim["claim_id"]] = {"kind": kind_of(claim)[0]}

    old_kept = sum(kind_of(c)[0] == "old_season" for c in keep)
    old = spread({k: list(v) for k, v in cells.items()}, min(count // 2 - old_kept, count - len(keep)),
                 lambda page_id, _: old_season_claim(data, split, page_id, rng))
    used = {c["page_ids"][0] for c in old}
    cells = {k: [i for i in v if i not in used] for k, v in cells.items()}
    return [*keep, *old, *spread(cells, count - len(keep) - len(old),
                                 lambda page_id, kind: not_found_claim(data, split, page_id, kind, rng), KINDS)]


# --- Script claims ----------------------------------------------------------

NUMBER = r"(\d[\d,]*(?:\.5)?)"
# column: ways a script states it. Matched text is removed, so a leftover number means "not understood".
STATED = [
    ("passing_yards", rf"{NUMBER} passing yards"),
    ("rushing_yards", rf"{NUMBER} rushing yards|rushed for {NUMBER} yards"),
    ("rushing_tds", rf"{NUMBER} rushing touchdowns|(?<=rushed for)[^.]*? and {NUMBER} touchdowns"),
    ("receiving_tds", rf"{NUMBER} receiving touchdowns"),
    ("passing_tds", rf"{NUMBER} (?:touchdown passes|passing touchdowns)"),
    ("receiving_yards", rf"{NUMBER} receiving yards|(?<=passes) for {NUMBER} yards"),
    ("receptions", rf"{NUMBER} receptions|(?:caught|had) {NUMBER} passes"),
    ("completions", rf"completed {NUMBER} passes"),
    ("carries", rf"{NUMBER} carries|carried the ball {NUMBER} times"),
    ("def_sacks", rf"{NUMBER} sacks"),
    ("targets", rf"{NUMBER} targets"),
    ("games", rf"(?:in|over|all|played(?: only)?) {NUMBER} games"),
]
HEDGES = re.compile(r"\b(week|game|games|career|playoffs?|postseason|college|per|rank\w*|most|least|since|half|more|"
                    r"over|under|nearly|almost|about|around|combined|total\w*|average\w*|record|led|first|last|"
                    r"final|rest|through|before|after|only|topped|fewer|same|point|so far|to date|stretch|span|"
                    r"straight|starts?|weeks|halfway|midseason|opening|than|with)\b|\+", re.I)


def as_digits(text):
    for number, word in enumerate(CARDINALS, 1):
        text = re.sub(rf"\b{word}\b", str(number), text, flags=re.I)
    return text


def season_label(data, row, player_id):
    """(label, evidence) when the claim states only full-season totals the stat table holds."""
    try:
        season = int(row["season"])
    except (TypeError, ValueError):
        return None
    mine = data.stats[(data.stats["player_id"] == player_id) & (data.stats["season"] == season)]
    if mine.empty or str(season) not in row["text"]:
        return None
    mine = mine.iloc[0]
    rest = as_digits(row["text"].replace(str(row.get("subject_name")), ""))
    found = {}
    for column, pattern in STATED:
        for match in re.finditer(pattern, rest, re.I):
            found[column] = float(next(g for g in match.groups() if g).replace(",", ""))
        rest = re.sub(pattern, " ", rest, flags=re.I)
    if not found:
        return None
    if re.search(r"the most in the NFL", rest):
        column = next(iter(found))
        if found[column] != data.stats.loc[data.stats["season"] == season, column].max():
            return None
        rest = rest.replace("the most in the NFL", " ")
    for team in sorted(data.team_names, key=len, reverse=True):
        if f"with the {team}" in rest:
            if team not in data.code_names.get(mine["recent_team"], set()):
                return None
            rest = rest.replace(f"with the {team}", " ")
    rest = re.sub(rf"\b{season}\b|regular[- ]season", " ", rest)
    if re.search(r"\d", rest) or HEDGES.search(rest):
        return None
    matches = {column: mine[column] == value for column, value in found.items()}
    if "games" in matches and not matches["games"]:
        return None  # a different game count may mean part of a season
    refs = [{"type": "stat", "table": "player_stats_reg", "player_id": player_id, "season": season,
             "column": column} for column in found]
    return ("supported" if all(matches.values()) else "contradicted"), refs


def draft_label(data, row, page_id):
    """(label, evidence, draft year) when the claim states only draft facts the infobox holds."""
    claim = row["text"]
    if not re.search(r"\bdraft(ed)?\b", claim, re.I):
        return None
    lines = career_lines(data.pages[page_id]["text"])
    box = next((m for line in data.pages[page_id]["text"].split("\n")[:60] if (m := re.match(
        r"(?:NFL|AFL) [Dd]raft: (\d{4}): (\d+)\w\w round, (\d+)\w\w overall", line))), None)
    if not box:
        return None
    year, rounds, pick = map(int, box.groups())
    rest = claim.replace(str(row.get("subject_name")), "")
    said = {}
    ordinal = "|".join(ORDINALS[:7])
    for key, pattern in (("pick", r"\b(\d+)(?:st|nd|rd|th) overall|\bpick (\d+)"),
                         ("round", rf"\b({ordinal}|[1-7](?:st|nd|rd|th))[- ]round"),
                         ("year", r"\b((?:19|20)\d\d)\b")):
        match = re.search(pattern, rest, re.I)
        if match:
            value = next(g for g in match.groups() if g).lower()
            said[key] = ORDINALS.index(value) + 1 if value in ORDINALS else int(re.sub(r"\D", "", value))
            rest = rest[:match.start()] + " " + rest[match.end():]
    if not ({"pick", "round"} & set(said)) or re.search(r"\d", rest) or HEDGES.search(rest):
        return None
    team = next((t for t in data.team_names if t in claim), None)
    if team and not any(f"{team} ({year}" in line for line in lines):
        return None
    right = all(said[key] == truth for key, truth in (("pick", pick), ("round", rounds), ("year", year))
                if key in said)
    return ("supported" if right else "contradicted"), [data.sentence_ref(page_id, "infobox", box[0])], year


def hash_split(key):
    point, total = int(sha(key)[:8], 16) / 16 ** 8, 0.0
    for split, share in SPLITS.items():
        total += share
        if point < total:
            return split


def script(data):
    """Claims from script_extracted.jsonl, labelled by tables or infobox when exact, else by Joseph."""
    rows = read_jsonl(PRIVATE / "script_extracted.jsonl")
    print("script article_type_needed:", dict(Counter(str(r.get("article_type_needed")) for r in rows)))
    ids = data.stats[["player_id", "player_display_name"]].drop_duplicates().dropna()
    by_name = {}
    for player_id, name in ids.values:
        by_name.setdefault(normalize_title(name), set()).add(player_id)
    linked = {player_id: page_id for page_id, player_id in data.links.items()}
    claims, dropped, seen = [], Counter(), set()
    for row in rows:
        text, subject = row["text"].strip(), str(row.get("subject_name") or "")
        players = by_name.get(normalize_title(subject), set())
        player_id = next(iter(players)) if len(players) == 1 else None
        pages = data.names.get(normalize_title(subject), [])
        page_id = linked.get(player_id) or (pages[0] if len(pages) == 1 else None)
        stat_found = season_label(data, row, player_id) if player_id else None
        draft_found = draft_label(data, row, page_id) if page_id and not stat_found else None
        season = int(row["season"]) if str(row.get("season")).isdigit() else None
        if stat_found:
            label, gold = stat_found
        elif draft_found:
            label, gold, season = draft_found
        else:
            label, gold = "needs_joseph", []
        if not page_id:  # a team's season page, when the subject is a team
            page_id = data.titles.get(f"{season} {subject} season")
        split = data.splits[page_id] if page_id else hash_split(player_id or text)
        others = data.named_players(text) - set(pages) - {page_id}
        # a stat claim names its page only when the nflverse link ties the two together
        attach = page_id if page_id and (not stat_found or linked.get(player_id) == page_id) else None
        if OUTSIDE.search(text) or re.search(r"\bseasons? at\b|inches tall|\bweighs\b", text):
            dropped["not about the NFL"] += 1
        elif text in seen:
            dropped["duplicate"] += 1
        elif any(data.splits[i] != split for i in others):
            dropped["spans splits"] += 1
        elif label == "needs_joseph" and split == "test":
            dropped["needs_joseph in test"] += 1
        else:
            seen.add(text)
            claims.append(data.claim(text, label, "script", split, gold=gold,
                                     page_ids=[*([attach] if attach else []), *sorted(others)], season=season,
                                     method="joseph" if label == "needs_joseph" else "auto"))
    print(f"script claims found {len(claims)}, dropped {dict(dropped)}")
    return claims
