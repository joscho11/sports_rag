"""Claims from the season stat tables, worded by template.

Only columns without a known defect are used (DECISIONS.md D8): no tackles for loss, QB hits,
fantasy points or targets.
"""

import random
import re

from src.evals.core import SEED, interleave, sha, shares_run, spread

# column: (smallest value worth a claim, wording, word a matching sentence must contain)
STATS = {
    "passing_yards": (500, "threw for {} passing yards", r"yard|pass|threw"),
    "passing_tds": (4, "threw {} touchdown passes", r"touchdown"),
    "completions": (50, "completed {} passes", r"complet"),
    "passing_interceptions": (4, "threw {} interceptions", r"intercept"),
    "rushing_yards": (200, "ran for {} rushing yards", r"yard|rush"),
    "rushing_tds": (3, "scored {} rushing touchdowns", r"touchdown"),
    "carries": (50, "had {} rushing attempts", r"carr|rush|attempt"),
    "receptions": (15, "caught {} passes", r"catch|caught|reception|passes"),
    "receiving_yards": (200, "had {} receiving yards", r"yard|receiv"),
    "receiving_tds": (3, "caught {} touchdown passes", r"touchdown"),
    "def_sacks": (3, "recorded {} sacks", r"sack"),
    "def_interceptions": (2, "intercepted {} passes", r"intercept"),
    "fg_made": (10, "made {} field goals", r"field goal"),
}
FRAMES = ("{name} {phrase} in the {season} NFL regular season.",
          "In the {season} NFL regular season, {name} {phrase}.")
PATTERN = ("supported", "number", "supported", "year", "supported", "player")  # half supported
# Shared with the per-game not_found claims, so "Week N" wording says nothing about the label.
WEEK_FRAMES = ("In Week {week} of the {season} NFL season, {name} {phrase}.",
               "{name} {phrase} in Week {week} of the {season} NFL season.")
GAME_PATTERN = ("supported", "number", "supported", "team")
MOVED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def show(value):
    return f"{int(value):,}" if value == int(value) else f"{value:.1f}"


def wording(name, phrase, season, key):
    """The frame depends on the key only, never on the label."""
    return FRAMES[int(sha(key), 16) % len(FRAMES)].format(name=name, phrase=phrase, season=season)


def nudge(value, minimum, rng):
    """A different value of about the same size, still at or above the minimum."""
    step = max(round(value * rng.uniform(0.08, 0.25)), 1) if value >= 30 else rng.randint(1, 3)
    new = value + rng.choice((-step, step))
    return new if new >= minimum else value + step


def candidates(data, split, rng):
    """(page, season, column) queued by fame x era cell, mixing the columns."""
    pages = {data.links[i]: i for i in data.players(split) if i in data.links}
    mine = data.stats[data.stats["player_id"].isin(pages)]
    cells = {}
    for column, (minimum, _, _) in STATS.items():
        for player_id, season in mine.loc[mine[column] >= minimum, ["player_id", "season"]].values:
            page_id = pages[player_id]
            cells.setdefault(data.cell(page_id), {}).setdefault(column, []).append((page_id, int(season), column))
    for columns in cells.values():
        for queue in columns.values():
            rng.shuffle(queue)
    # each cell starts with a different column
    return {cell: interleave({(rng.random(), column): queue for column, queue in columns.items()})
            for cell, columns in cells.items()}


def gold_sentence(data, page_id, season, value, keyword):
    """A sentence on the player's page giving this season total, if there is one.

    The number has to sit next to the stat's word, and single-game, college and playoff text is skipped.
    """
    number = "(?:" + "|".join({show(value), show(value).replace(",", "")}) + r")(?!\w|[.,]\d)"
    near = (rf"(?<![\w.,]){number}(?:[\s-]+(?!and\b)[\w-]+){{0,2}}?[\s-]+(?:{keyword})|"
            rf"(?:{keyword})\w*(?:\s+\w+)?\s+{number}")
    for section, sentence in data.sentences(page_id):
        if (str(season) in f"{section} {sentence}" and re.search(near, sentence, re.I)
                and not re.search(r"college|high school|playoff|postseason", section, re.I)
                and not re.search(r"\bweek\b|\bagainst\b|\bgame\b", sentence, re.I)):
            return section, sentence
    return None


def make(data, split, candidate, kind, teammates, rng):
    """Turn one candidate into a supported claim or one of three contradicted kinds."""
    page_id, season, column = candidate
    minimum, phrase, keyword = STATS[column]
    player_id = data.links[page_id]
    rows = data.stats[data.stats["player_id"] == player_id].set_index("season")
    value, claimed, year = rows.at[season, column], rows.at[season, column], season
    if kind == "number":
        claimed = nudge(value, minimum, rng)
    elif kind == "year":
        others = [s for s in rows.index if rows.at[s, column] > 0 and rows.at[s, column] != value]
        if not others:
            return None
        year = int(rng.choice(others))
    elif kind == "player":
        mates = teammates.get_group((season, rows.at[season, "recent_team"]))
        values = mates.loc[(mates["player_id"] != player_id) & (mates[column] >= minimum)
                           & (mates[column] != value), column]
        if values.empty:
            return None
        claimed = rng.choice(list(values))
    truth = rows.at[year, column]  # what the table says about the season the claim names

    gold = [{"type": "stat", "table": "player_stats_reg", "player_id": player_id, "season": year,
             "column": column}]
    name = data.pages[page_id]["title"].split(" (")[0]
    text = wording(name, phrase.format(show(claimed)), year, f"{page_id}|{year}|{column}")
    found = gold_sentence(data, page_id, year, truth, keyword) if truth > 0 else None
    if found:
        if shares_run(text, found[1]):
            return None
        gold.append(data.sentence_ref(page_id, *found))
    label = "supported" if kind == "supported" else "contradicted"
    claim = data.claim(text, label, "stat", split, "none" if kind == "supported" else kind, gold, [page_id], year)
    data.notes[claim["claim_id"]] = {"column": column, "claimed": show(claimed), "table_value": show(truth)}
    return claim


def week_wording(name, phrase, week, season, key):
    text = WEEK_FRAMES[int(sha(key), 16) % len(WEEK_FRAMES)].format(name=name, phrase=phrase, week=week,
                                                                    season=season)
    return text[0].upper() + text[1:]


def games(data, split, count):
    """"Team scored N points in Week W" claims. The team's season page places them in a split."""
    rng = random.Random(f"{SEED}-games-{split}")
    played = data.schedules[data.schedules["game_type"] == "REG"].dropna(subset=["home_score", "away_score"])
    cells = {}
    for game in played.to_dict("records"):
        for side, other in (("home", "away"), ("away", "home")):
            code = MOVED.get(game[f"{side}_team"], game[f"{side}_team"])
            for name in sorted(data.code_names[code]):
                page_id = data.titles.get(f"{game['season']} {name} season")
                if page_id and data.splits[page_id] == split:
                    cells.setdefault(data.cell(page_id), []).append((page_id, name, side, other, game))
    for cell in sorted(cells):
        rng.shuffle(cells[cell])
    seen = set()

    def take(candidate, kind):
        page_id, name, side, other, game = candidate
        truth, claimed = int(game[f"{side}_score"]), int(game[f"{side}_score"])
        if kind == "number":
            claimed = rng.choice([n for n in range(max(truth - 10, 2), truth + 11) if n != truth])
        elif kind == "team":
            claimed = int(game[f"{other}_score"])
            if claimed == truth:
                return None
        week, season = int(game["week"]), int(game["season"])
        text = week_wording(f"the {name}", f"scored {claimed} points", week, season, f"{game['game_id']}|{side}")
        if (page_id, week) in seen:
            return None
        seen.add((page_id, week))
        gold = [{"type": "stat", "table": "schedules", "game_id": game["game_id"], "column": f"{side}_score",
                 "value": truth}]
        label = "supported" if kind == "supported" else "contradicted"
        claim = data.claim(text, label, "stat", split, "none" if kind == "supported" else kind, gold, [page_id], season)
        data.notes[claim["claim_id"]] = {"column": "game score", "claimed": str(claimed), "table_value": str(truth)}
        return claim

    return spread(cells, count, take, GAME_PATTERN)


def build(data, split, count):
    """Up to count stat claims for one split."""
    rng = random.Random(f"{SEED}-stat-{split}")
    teammates = data.stats.groupby(["season", "recent_team"])
    used, seen = {}, set()

    def take(candidate, kind):
        if used.get(candidate[0], 0) >= 2:  # at most two claims per player
            return None
        claim = make(data, split, candidate, kind, teammates, rng)
        if not claim or claim["text"] in seen:
            return None
        seen.add(claim["text"])
        used[candidate[0]] = used.get(candidate[0], 0) + 1
        return claim

    return spread(candidates(data, split, rng), count, take, PATTERN)
