"""Fit a routed lookup to the claim it checks: carry every limit the claim puts on its number, or refuse.

scope.read lists the limits. The ones the tables can apply become args here (weeks, one game, a team's part of a
season, the pool of a rank); any other one refuses the lookup. The router's own window and week are only hints,
because a model that misses one would turn a partial total into a season total.
"""

import re
from dataclasses import dataclass
from datetime import date

from src.stats import build, scope

CURRENT_SEASON = 2026
# player_week has a row for every game with a stat, which a lineman or a quiet defender can lack
GAME_COUNT_POSITIONS = ("QB", "RB", "FB", "WR", "TE")
PLAYER_TOOLS = ("player_season", "player_career", "player_rank", "player_game")
TEAM_TOOLS = ("team_season", "team_rank", "team_record", "game")
SEASON_LISTS = {"player_season": 3, "connection": 12}
RECORD_WORDS = {"wins", "losses", "ties", "record", "win loss record", "games won", "games lost"}
SCORE_WORDS = re.compile(r"\b(?:points?|score[sd]?|final|scoring)\b", re.I)
# wording that a window arg from the router could stand for; without it the arg is noise
ANY_WINDOW = re.compile(r"\bweeks?\b|\bthrough\b|\bstart\w*\b|\bso far\b|\bto date\b|\bgames?\b|\bsince\b|\buntil\b|\bmonth\b|"
                        r"\bstretch\b|\bspan\b", re.I)
NIGHT_KICKOFF = "19:00"
BESIDE = re.compile(r"\b(?:behind|ahead of|trailing|edging(?: out)?|passing|surpassing|tied with|joining)\s+(?:only\s+)?(?:\w+\s+)?$", re.I)


class Failure(Exception):
    def __init__(self, error):
        super().__init__(error)
        self.error = error


@dataclass(frozen=True)
class Game:
    game_id: str
    week: int
    team: str
    opponent: str
    home: bool  # listed as the home team, which on neutral ground says nothing
    venue: str | None  # home, away, or None on neutral ground
    day: date
    weekday: str
    kickoff: str
    stadium: str
    division: bool
    points_for: int
    points_against: int

    @property
    def result(self):
        margin = self.points_for - self.points_against
        return "win" if margin > 0 else "loss" if margin < 0 else "tie"


@dataclass
class Claim:
    """The claim a lookup serves: its text, the clause that holds the number and the text up to that number."""

    text: str = ""
    said: str = ""
    before: str = ""
    pinned: bool = False  # the number was found in the text
    own: tuple = ()  # franchise sets the claim says the player played for
    described: tuple = ()  # franchise sets that only describe him ("Eagles running back ...")

    @classmethod
    def of(cls, text, value=None, stat=""):
        text = text or ""
        spot = scope.located(text, value) if text else None
        said = scope.clause(text, value, str(stat or "")) if text else ""
        return cls(text, said, text[:spot[0]] if spot else text, spot is not None)


def refuse():
    raise Failure("unsupported_scope")


def fit(store, tool, args, claim, value=None, limits=()):
    """(tool, args) that carry every limit of the claim. claim is a Claim and gains its team wording here."""
    return _Fit(store, tool, dict(args), claim, value).run(limits)


class _Fit:
    def __init__(self, store, tool, args, claim, value):
        self.store, self.tool, self.args, self.claim, self.value = store, tool, args, claim, value
        self.people = store.people(claim.text)
        asked = [args[k] for k in ("player", "passer", "receiver") if isinstance(args.get(k), str)]
        self.found = scope.read(
            claim.text, names=tuple(sorted({*self.people, *asked})), teams=store.team_phrases(self._asked_seasons()),
            stadiums=store.stadiums(), vocabulary=store.vocabulary())

    # --- shared checks ---

    def _asked_seasons(self):
        season = self.args.get("season")
        listed = season if isinstance(season, list) else [season]
        return tuple(int(s) for s in listed if isinstance(s, int) or str(s).isdigit())

    def run(self, limits):
        found, text = self.found, self.claim.text
        stat = str(self.args.get("stat") or "")
        if found.unresolved or scope.uncovered(limits, found, self.store.vocabulary()):
            refuse()
        if scope.CONFERENCE.search(text):
            refuse()
        said_stat = _plain(stat)
        if any(_plain(split) not in said_stat for split in found.splits):
            refuse()
        if any(length not in re.findall(r"\d+", stat) for length in found.lengths):
            refuse()
        if self.tool == "leaders":
            self._name_the_leader()
        if self.tool in PLAYER_TOOLS or self.tool == "connection":
            self._read_own_teams()
        self._career_or_season()
        if self.tool != "player_career":
            self._fit_seasons()
        if self.tool in PLAYER_TOOLS or self.tool == "connection":
            self._no_other_people()
        if self.tool == "player_career":
            return self._career()
        if self.tool == "connection":
            return self._connection()
        if self.tool in PLAYER_TOOLS:
            return self._player()
        if self.tool in TEAM_TOOLS:
            return self._team()
        return self._leaders()

    def _name_the_leader(self):
        """A claim that says who led is about that player or team, whose own row also shows a tie or a lower place."""
        seasons = self._asked_seasons()
        active = [name for name, ids in self.people.items() if self.store.active(ids, seasons)]
        subjects = [m for m in self.found.mentions if m.cue in ("plain", "own", "led")]
        rest = {k: v for k, v in self.args.items() if k != "n"}
        if len(active) == 1:
            self.tool, self.args = "player_rank", {"player": active[0], **rest}
        elif not active and len({m.codes for m in subjects}) == 1 and len(subjects[0].codes) == 1:
            self.tool, self.args = "team_rank", {"team": next(iter(subjects[0].codes)), **rest}

    def _career_or_season(self):
        """Move between the season and career lookups when the claim plainly speaks of the other one."""
        career_number = scope.CAREER.search(self.claim.said) or (self.found.career and len(scope.figures(self.claim.text)) < 2)
        if self.tool == "player_season" and career_number:
            self.tool = "player_career"
            self.args = {k: v for k, v in self.args.items() if k in ("player", "stat")}
        elif self.found.career and self.tool in ("player_rank", "leaders") and career_number:
            refuse()
        elif self.tool == "player_career" and not self.found.career and len(self.found.years) == 1 \
                and not (self.found.open_years or self.found.until_year):
            self.tool, self.args = "player_season", {**self.args, "season": self.found.years[0]}

    def _fit_seasons(self):
        """Keep the requested seasons to the ones the claim speaks of."""
        found, seasons = self.found, list(self._asked_seasons())
        if self.tool == "connection" and not seasons:
            if found.years or found.open_years or found.n_seasons:
                refuse()
            return
        dated = self._date_season()
        if found.open_years or found.until_year:
            refuse()
        if found.together:
            seasons = found.together
            if len(seasons) > SEASON_LISTS.get(self.tool, 1):
                refuse()
        elif dated:
            seasons = [dated]
        elif found.years:
            seasons = [s for s in seasons if s in found.years]
        elif found.relative is not None:
            seasons = [s for s in seasons if s == CURRENT_SEASON + found.relative]
        elif found.nth and not self._is_nth(seasons):
            refuse()
        if not seasons or (found.n_seasons and found.n_seasons != len(seasons)):
            refuse()
        self.args["season"] = seasons if len(seasons) > 1 else seasons[0]

    def _date_season(self):
        """The season of a full date in the claim. January and February belong to the season before."""
        pinned = self.found.pin.get("date")
        if not pinned or not pinned[2]:
            return None
        return pinned[2] - 1 if pinned[0] <= 2 else pinned[2]

    def _is_nth(self, seasons):
        """True when the one requested season is the place in his career that the claim names."""
        if "player" not in self.args or len(seasons) != 1:
            return False
        pid = self.store.find_player(self.args["player"], seasons, self.claim, self.args.get("stat"))
        first = self.store.first_season(pid)
        held = self.store.teams_by_season(pid)
        if self.found.nth == "last":
            return seasons[0] == max(held) and seasons[0] < CURRENT_SEASON
        if self.found.nth_with_team:
            own = {c for m in self.found.mentions if m.cue in ("own", "in") for c in m.codes}
            with_team = sorted(s for s, teams in held.items() if teams & own)
            return len(with_team) >= self.found.nth and with_team[self.found.nth - 1] == seasons[0]
        return first is not None and seasons[0] == first + self.found.nth - 1

    def _no_other_people(self):
        """A number shared with, or given up to, somebody the request does not name is not this row's number."""
        seasons = self._asked_seasons() or None
        asked = {self.store.fold(self.args[k]) for k in ("player", "passer", "receiver") if k in self.args}
        for name, ids in self.people.items():
            if self.store.fold(name) in asked or not self.store.active(ids, seasons):
                continue
            start = self.claim.text.index(name)
            # "Kelce's quarterback" and "second behind Barkley" name somebody without sharing the number
            if not (re.match(r"['\u2019]s?\b", self.claim.text[start + len(name):])
                    or BESIDE.search(self.claim.text[:start])):
                refuse()

    def _read_own_teams(self):
        self.claim.own = tuple(m.codes for m in self.found.mentions if m.cue == "own")
        self.claim.described = tuple(m.codes for m in self.found.mentions if m.cue in ("apposition", "led"))

    def _window(self, season):
        """(first, last) week of a partial season, or None. The claim's words decide, never the router's arg."""
        weeks = self.found.weeks
        if weeks is None:
            if (self.args.get("through_week") or self.args.get("weeks")) and not self.found.one_game and not self.found.games \
                    and ANY_WINDOW.search(self.claim.text) and self.found.game_count is None:
                refuse()
            return None
        final = self.store.last_week(season)
        first, last = weeks
        if last is not None and last > final and season == CURRENT_SEASON:
            raise Failure("out_of_coverage")
        last = final if last is None else min(last, final)
        first = max(1, last + first + 1) if first < 0 else first
        if not 1 <= first <= last:
            raise Failure("out_of_coverage")
        return first, last

    def _opponents(self, own):
        """(franchises, venue) of the one opponent the claim names, given the subject's own franchises."""
        foes = []
        for m in self.found.mentions:
            theirs = m.codes - own
            if m.cue in ("opponent", "at", "in") and theirs:
                foes.append((theirs, "away" if m.cue in ("at", "in") else None))
            elif m.cue == "at":
                foes.append((None, "home"))
            elif m.cue == "plain" and not m.codes & own:
                foes.append((theirs, None))
        named = {codes for codes, _ in foes if codes}
        if len(named) > 1:
            # "Los Angeles" beside "Rams" names one team twice
            shared = frozenset.intersection(*named)
            if not shared:
                refuse()
            named = {shared}
        venues = {venue for _, venue in foes if venue}
        if len(venues) > 1:
            refuse()
        return next(iter(named), None), next(iter(venues), None)

    def _pinned(self, games, schedule, opponent, venue):
        """The games that fit every detail of the claim's one-game wording. schedule is the team's own season."""
        found, pin = self.found, self.found.pin
        venue = venue or found.venue
        if found.week is not None:
            games = [g for g in games if g.week == found.week]
        if pin.get("date"):
            month, day, _ = pin["date"]
            games = [g for g in games if (g.day.month, g.day.day) == (month, day)]
        # a week or a date names the game alone, and the row then shows who it was against
        if opponent and found.week is None and not pin.get("date"):
            games = [g for g in games if g.opponent in opponent]
        if venue:
            games = [g for g in games if g.venue == venue]
        if pin.get("weekday"):
            games = [g for g in games if g.weekday == pin["weekday"]]
        if pin.get("night"):
            games = [g for g in games if g.kickoff >= NIGHT_KICKOFF]
        if pin.get("stadium"):
            games = [g for g in games if pin["stadium"] in g.stadium]
        if pin.get("result"):
            games = [g for g in games if g.result == pin["result"]]
        if pin.get("holiday"):
            games = [g for g in games if _holiday(g.day) == pin["holiday"]]
        if pin.get("edge") and schedule:
            if pin["edge"] == "last" and self._asked_seasons()[0] == CURRENT_SEASON:
                raise Failure("out_of_coverage")
            week = schedule[0 if pin["edge"] == "first" else -1].week
            games = [g for g in games if g.week == week]
        if found.division:
            games = self._in_division(games)
        return games

    def _in_division(self, games):
        name = self.found.division
        if name == "any" or (games and games[0].team in scope.DIVISIONS[name].split()):
            return [g for g in games if g.division]
        if games and games[0].day.year < scope.FIRST_DIVISION_SEASON:
            raise Failure("out_of_coverage")
        return [g for g in games if g.opponent in scope.DIVISIONS[name].split()]

    def _count_fits(self, played):
        """A stated number of games is no limit when it covers every game the row counts."""
        return self.found.game_count is None or self.found.game_count >= played

    # --- players ---

    def _player(self):
        store, found, args = self.store, self.found, self.args
        seasons = list(self._asked_seasons())
        stat = args.get("stat")
        pid = store.find_player(args["player"], seasons, self.claim, stat)
        if len(seasons) > 1:
            return self._several_seasons(pid, seasons)
        season = seasons[0]
        teams = store.teams_by_season(pid).get(season, set())
        games = store.games(season, pid=pid)
        window = self._window(season)
        opponent, venue = self._opponents(teams)
        opponent = opponent or self._router_opponent(season)
        keep = self._team_part(teams, games)
        base = {"player": args["player"], "season": season, **({} if stat is None else {"stat": stat})}
        skilled = store.position(pid, season) in GAME_COUNT_POSITIONS

        if found.one_game or opponent or venue or found.division or found.venue:
            if found.games:
                refuse()
            chosen = [g for g in games if window is None or window[0] <= g.week <= window[1]]
            chosen = self._pinned(chosen, store.games(season, code=chosen[0].team) if chosen else [], opponent, venue)
            only_foe = opponent and not (found.one_game or venue or found.venue or found.division or window)
            if len(chosen) == 1 and (found.game_count in (None, 1)):
                return "player_game", {**base, "week": chosen[0].week}
            if only_foe and len(chosen) > 1 and found.game_count in (None, len(chosen)):
                return "player_game", {**base, "opponent": chosen[0].opponent}
            if found.week is not None and not chosen:
                raise Failure("not_found")
            refuse()
        if stat is None:
            refuse()
        pool = self._pool(pid, season, teams)
        if found.games or keep:
            # nobody else's last four games are ranked, nor his part of a season with one team
            if (found.games and not skilled) or self.tool == "player_rank" or pool is not None:
                refuse()
            chosen = [g for g in games if window is None or window[0] <= g.week <= window[1]]
            chosen = [g for g in chosen if not keep or g.team in keep]
            text = f"games with the {store.listed_teams(keep, season)}" if keep else ""
            if found.games:
                chosen, edge = self._first_or_last(chosen)
                text = f"{edge} played" + (f" with the {store.listed_teams(keep, season)}" if keep else "")
            if not chosen or not self._count_fits(len(chosen)):
                refuse()
            text += _weeks_text(chosen) if found.games else f" in weeks {window[0]} through {window[1]}" if window else ""
            filters = {"weeks": [g.week for g in chosen], "text": text}
            if keep and self.claim.described and not self.claim.own and not found.after_trade:
                filters["beside"] = True
            return "player_season", {**base, "filters": filters}
        weeks = {"weeks": list(window)} if window else {}
        played = [g for g in games if window is None or window[0] <= g.week <= window[1]]
        if not self._count_fits(len(played)):
            refuse()
        if pool is None and self.tool != "player_rank":
            return "player_season", {**base, **weeks}
        minimum = {"min_attempts": args["min_attempts"]} if args.get("min_attempts") is not None and window is None else {}
        return "player_rank", {**base, **weeks, **minimum, "filters": pool or {}}

    def _several_seasons(self, pid, seasons):
        """Totals over more than one season carry no other limit than the seasons."""
        found = self.found
        if found.partial or found.game_count is not None or found.position or self._opponents(set())[0] and any(
                m.cue in ("opponent", "at") for m in found.mentions):
            refuse()
        own = {c for codes in self.claim.own for c in codes}
        held = self.store.teams_by_season(pid)
        if own and any(held.get(s, set()) - own for s in seasons):
            refuse()
        self._window(seasons[0])
        together = {"filters": {"together": True}} if found.together or found.n_seasons else {}
        return "player_season", {"player": self.args["player"], "season": seasons, "stat": self.args["stat"], **together}

    def _router_opponent(self, season):
        """The router's opponent, when it is a team the claim names."""
        name = self.args.get("opponent")
        if not isinstance(name, str):
            return None
        code = self.store.team_code(name, season)
        if any(code in m.codes and m.cue in ("opponent", "at", "in", "plain") for m in self.found.mentions):
            return frozenset({code})
        return None

    def _team_part(self, teams, games):
        """The franchises whose games count, when he played for more than one that season. Empty for no limit."""
        if len(teams) < 2:
            return set()
        wanted = {c for codes in self.claim.own for c in codes} & teams
        if self.found.after_trade and not wanted:
            wanted = {games[-1].team}
        if not wanted:
            wanted = {c for m in self.found.mentions if m.cue in ("apposition", "plain", "in", "led") for c in m.codes} & teams
            if len(wanted) == 1 and not self.claim.described:
                self.claim.described = (frozenset(wanted),)
        return set() if wanted == teams else wanted

    def _first_or_last(self, games):
        end, count = self.found.games
        if len(games) < count:
            refuse()
        chosen = games[:count] if end == "first" else games[-count:]
        return chosen, f"{end} {count} games"

    def _pool(self, pid, season, teams):
        """The filters of a rank, or None when the claim ranks nobody."""
        led = {c for m in self.found.mentions if m.cue == "led" for c in m.codes}
        if led:
            if not led & teams:
                refuse()
            return {"team": sorted(led & teams), **self._end()}
        if self.found.position:
            if not self.store.plays(pid, season, self.found.position):
                refuse()
            return {"position": self.found.position, **self._end()}
        return self._end() if scope.LEAGUE_RANK.search(self.claim.said) else None

    def _end(self):
        """The filters every rank shares: the end the claim counts from and the size of its pool, when it says so."""
        said = self.claim.said
        ends = ((scope.LOW, "lowest"), (scope.HIGH, "highest"), (scope.WORST, "worst"), (scope.BEST, "best"),
                (scope.LED_LEAGUE, "led"))
        end = next((name for pattern, name in ends if pattern.search(said)), None)
        return ({"end": end} if end else {}) | ({"of": self.found.pool_size} if self.found.pool_size else {})

    # --- careers and pairs ---

    def _career(self):
        found, store = self.found, self.store
        pid = store.find_player(self.args["player"], None, self.claim, self.args["stat"])
        held = store.teams_by_season(pid)
        filters = {}
        if (found.one_game or found.games or found.venue or found.division or found.position or found.open_years
                or found.nth or found.together):
            refuse()
        if scope.LEAGUE_RANK.search(self.claim.text) and not scope.ALL_TIME.search(self.claim.text):
            refuse()
        if any(m.cue in ("opponent", "at", "led") for m in found.mentions):
            refuse()
        own = {c for m in found.mentions if m.cue in ("own", "in") for c in m.codes}
        ever = {t for teams in held.values() for t in teams}
        years = [y for y in found.years]
        if own:
            if not own & ever:
                raise Failure("ambiguous_name")
            if ever - own:
                filters["team"] = sorted(own & ever)
                joined = min(s for s, teams in held.items() if teams & own)
                years = [y for y in years if y != joined]
        if found.weeks:
            if found.weeks[0] != 1 or found.weeks[1] is None or len(years) != 1:
                refuse()
            season = years[0]
            self._window(season)
            filters["until"] = [season, found.weeks[1]]
        elif found.until_year:
            filters["until"] = [found.until_year, None]
        elif years:
            refuse()
        if "until" in filters and filters["until"][0] >= CURRENT_SEASON and (filters["until"][1] or 0) >= store.through_week:
            del filters["until"]
        if found.n_seasons and found.n_seasons != len(held):
            refuse()
        if found.game_count is not None and found.game_count < sum(len(store.games(s, pid=pid)) for s in held):
            refuse()
        return "player_career", {"player": self.args["player"], "stat": self.args["stat"], **({"filters": filters} if filters else {})}

    def _connection(self):
        found, store = self.found, self.store
        seasons = list(self._asked_seasons()) or None
        base = {"passer": self.args["passer"], "receiver": self.args["receiver"], **({"season": self.args["season"]} if seasons else {})}
        own = {c for codes in self.claim.own for c in codes}
        foe, venue = self._opponents({c for m in found.mentions if m.cue in ("own", "apposition") for c in m.codes})
        if found.games or found.division or found.position:
            refuse()
        if not (found.partial or foe or venue):
            return "connection", {**base, **({"filters": {"team": sorted(own)}} if own else {})}
        if not seasons or len(seasons) != 1:
            refuse()
        season = seasons[0]
        window = self._window(season)
        if not (found.one_game or foe or venue or found.venue):
            return "connection", {**base, "weeks": list(window), **({"filters": {"team": sorted(own)}} if own else {})}
        pid = store.find_player(self.args["passer"], seasons, self.claim, "passing yards")
        teams = store.teams_by_season(pid).get(season, set())
        games = [g for g in store.games(season, pid=pid) if window is None or window[0] <= g.week <= window[1]]
        foe = foe - teams if foe else None
        chosen = self._pinned(games, store.games(season, code=games[0].team) if games else [], foe, venue)
        single = found.one_game or venue or found.venue
        if not chosen or (single and len(chosen) != 1) or len(chosen) > 2:
            refuse()
        return "connection", {**base, "filters": {"weeks": [g.week for g in chosen], "text": store.game_text(chosen, season)}}

    # --- teams ---

    def _team(self):
        store, found, args = self.store, self.found, self.args
        stat = args.get("stat")
        record = self.tool in ("team_record", "game") or (isinstance(stat, str) and store.fold(stat) in RECORD_WORDS)
        if not record:
            # a player's name beside a team stat leaves open whose number it is; a win belongs to the team alone
            self._no_other_people()
        season = self._asked_seasons()[0]
        code = store.team_code(args["team"], season)
        others = [m for m in found.mentions if code not in m.codes]
        mine = [m for m in found.mentions if code in m.codes]
        if others and not mine:
            refuse()
        if mine and all(m.cue == "opponent" for m in mine):
            subjects = {c for m in others if m.cue in ("plain", "own") for c in m.codes}
            if len(subjects) == 1:
                # the claim is about the other side, so its number belongs there
                code = subjects.pop()
        if not record and scope.ANY_POSITION.search(self._unnamed_text()):
            refuse()
        games = store.games(season, code=code)
        window = self._window(season)
        opponent, venue = self._opponents({code})
        venue = venue or found.venue
        base = {"team": code, "season": season}
        limited = found.one_game or opponent or venue or found.division or found.games
        if not limited:
            weeks = {"weeks": list(window)} if window else {}
            if not self._count_fits(len([g for g in games if window is None or window[0] <= g.week <= window[1]])):
                refuse()
            if record:
                if self.tool == "game":
                    refuse()
                return "team_record", {**base, **weeks}
            if self.tool == "team_rank" or scope.LEAGUE_RANK.search(self.claim.said):
                return "team_rank", {**base, "stat": stat, **weeks, "filters": self._end()}
            return "team_season", {**base, "stat": stat, **weeks}
        schedule = games
        games = [g for g in games if window is None or window[0] <= g.week <= window[1]]
        chosen = self._pinned(games, schedule, opponent, venue)
        if found.games:
            chosen, edge = self._first_or_last(chosen)
        if not chosen:
            raise Failure("not_found")
        if (found.one_game and len(chosen) != 1) or not self._count_fits(len(chosen)):
            refuse()
        weeks = [g.week for g in chosen]
        if len(chosen) == 1 and (record or SCORE_WORDS.search(str(stat))):
            return "game", {**base, "week": weeks[0]}
        if self.tool == "game":
            if len(chosen) > 2 or not opponent:
                refuse()
            return "game", {**base, "filters": {"weeks": weeks}}
        text = self._team_text(chosen, season, opponent, venue, window)
        if found.games:
            text = edge + (f", {text}" if text else "") + _weeks_text(chosen)
        filters = {"weeks": weeks, "text": text}
        if record:
            return "team_record", {**base, "filters": filters}
        return "team_season", {**base, "stat": stat, "filters": filters}

    def _unnamed_text(self):
        """The claim without its people, so a name cannot read as a position."""
        text = self.claim.text
        for name in self.people:
            text = text.replace(name, " ")
        return text

    def _team_text(self, chosen, season, opponent, venue, window):
        if len(chosen) == 1:
            return self.store.game_text(chosen, season)
        parts = []
        if venue:
            parts.append({"home": "home games", "away": "road games"}[venue])
        if self.found.division:
            name = self.found.division
            inside = name == "any" or chosen[0].team in scope.DIVISIONS[name].split()
            parts.append("games inside its own division" if inside else f"games against the {name}")
        if opponent:
            parts.append(self.store.game_text(chosen, season))
        if window:
            parts.append(f"weeks {window[0]} through {window[1]}")
        return ", ".join(parts)

    def _leaders(self):
        found, args = self.found, self.args
        if found.one_game or found.games or found.venue or found.division or found.mentions:
            refuse()
        season = self._asked_seasons()[0]
        window = self._window(season)
        filters = self._end() | ({"position": found.position} if found.position else {})
        return "leaders", {"season": season, "stat": args["stat"], "n": args["n"], **({"weeks": list(window)} if window else {}),
                           **({"filters": filters} if filters else {})}


def _plain(text):
    """Lower case with ordinals as words and no plural, so "3rd-down" and "third downs" read alike."""
    text = text.lower().replace("-", " ")
    for digit, word in (("1st", "first"), ("2nd", "second"), ("3rd", "third"), ("4th", "fourth")):
        text = text.replace(digit, word)
    return re.sub(r"s\b", "", text)


def _weeks_text(games):
    return f" (weeks {games[0].week} through {games[-1].week})" if len(games) > 1 else f" (week {games[0].week})"


def _holiday(day):
    if (day.month, day.day) == (12, 25):
        return "christmas"
    if day.month == 11 and day.weekday() == 3 and 22 <= day.day <= 28:
        return "thanksgiving"
    if day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29:
        return "black friday"
    return None
