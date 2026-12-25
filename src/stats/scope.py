"""Read the limits a claim puts on its number, so the tool can carry every one of them or return nothing.

A limit is anything that narrows the number to fewer games, plays, players or one side of the ball. The ones the
tables can apply come back as fields. Every other scoping phrase lands in `unresolved`, which refuses the lookup:
the closest row would otherwise overrule text that had the right number.
"""

import functools
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
ORDINALS = {w: n for n, w in enumerate(
    "rookie sophomore third fourth fifth sixth seventh eighth ninth tenth".split(), start=1)} | {"first": 1, "second": 2}
N = r"(?:\d{1,3}|" + "|".join(NUMBER_WORDS) + r")"
YEAR = r"(?:19|20)\d\d"
MASK = "\u00a4"
NAME_MASK = "\u00a5"  # a person's name, so a team right before it reads as his team

# division: the franchises in it since the 2002 realignment
DIVISIONS = {
    "AFC East": "BUF MIA NE NYJ", "AFC North": "BAL CIN CLE PIT", "AFC South": "HOU IND JAX TEN",
    "AFC West": "DEN KC LV LAC", "NFC East": "DAL NYG PHI WAS", "NFC North": "CHI DET GB MIN",
    "NFC South": "ATL CAR NO TB", "NFC West": "ARI LA SF SEA",
}
FIRST_DIVISION_SEASON = 2002

MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"), start=1)}
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE = rf"({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+({YEAR}))?(?!\s*[-\u2013])"

# Limits no table can apply, in any wording that could sit outside a scoping phrase.
UNSUPPORTED = re.compile("|".join((
    r"\bplay-?offs?\b", r"\bpost-?season\b", r"\bsuper bowls?\b", r"\bwild[- ]card\b", r"\bdivisional (?:round|playoff)\b",
    r"\b[an]fc (?:championship|title)\b", r"\bconference (?:championship|title)\b", r"\btitle (?:game|run)\b",
    r"\b(?:their|his|the|'s?)\s+(?:\d{4}\s+)?title\b", r"\bchampionship\b", r"\bpre-?season\b", r"\bcollege\b",
    r"\bagainst the (?:spread|number)\b", r"\bATS\b", r"\bcover(?:ed|ing)? the spread\b", r"\b(?:favou?rites?|underdogs?)\b",
    r"\b(?:one|two|single)[- ](?:score|possession)\b", r"\bdecided by\b", r"\bclose games\b", r"\bgame-winning\b",
    r"\bstraight\b", r"\bconsecutive\b", r"\bin a row\b", r"\bstreaks?\b", r"\bback[- ]to[- ]back\b",
    r"\b(?:first|second|opening|back|front)[- ]half\b", r"\bhalf of\b", r"\bhalfway\b", r"\bmid-?season\b", r"\bbye\b",
    r"\bmonths?\b", r"\bfourth[- ]quarter\b", r"\b(?:first|second|third)[- ]quarter\b", r"\bprime[- ]?time\b",
    r"\bhome opener\b", rf"\b(?:each|every|all) of (?:his|her|their|its|the) (?:first|last|past|previous) {N}\b",
    r"\b(?:among|led|leading|of|all|any|other|fellow|by an?|for an?|topped) (?:\w+ )?rookies?\b",
    r"\b(?:with|among|having|on|minimum|min\.?)\b[^.;,]{0,30}?\b(?:at least|a minimum of|minimum|min\.?|\d+ or more|\d+\+)"
    r"(?! yard)", r"\bminimum\b", r"\bper route\b", r"\bpre-?trade\b", r"\bstint\b", r"\bsame point\b",
    r"\bbefore (?:the|a|his|being|getting) (?:mid-?season )?trade(?:d)?\b",
    r"\b(?:when|while) (?:trailing|leading|blitzed|pressured|targeted|facing|lined|under|tied|kept|throwing)\b",
    r"\bnon-?\w+ games\b", r"\bgames (?:with|where|when|in which|that|decided|started)\b",
    r"\bin (?:their |his |the team's )?(?:\w+ )?(?:wins|losses|victories|defeats)\b",
    r"\bjanuary\b|\bfebruary\b|\bseptember\b|\boctober\b|\bnovember\b|\bdecember\b",
)), re.I)
# reaching the playoffs is a result of the season, not a limit on the number
PLAYOFF_RESULT = re.compile(
    r"\b(?:made|make|making|miss(?:ed|ing)?|reach(?:ed|ing)?|clinch(?:ed|ing)?|earn(?:ed|ing)?|secur(?:ed|ing))\s+"
    r"(?:\w+\s+){0,3}?(?:play-?offs?|post-?season)(?:\s+(?:berth|spot|bye|appearance))?\b|"
    r"\b(?:play-?off|post-?season)\s+(?:berth|spot|appearance|push|contention|seed)\b", re.I)
# a part of the plays: allowed only when the requested stat is itself about that part
SPLITS = re.compile(
    r"\bred[- ]zone\b|\bgoal[- ]line\b|\b(?:first|second|third|fourth|1st|2nd|3rd|4th)[- ]downs?\b|\bovertime\b|"
    r"\bplay[- ]action\b|\bgarbage[- ]time\b|\btwo[- ]minute\b|\bshort[- ]yardage\b|\bcontested\b|\bslot\b|"
    r"\bblitz\w*\b|\bpressure\b|\bclean pocket\b|\bdeep\b|\bscreens?\b|\bdesigned\b|\bscrambl\w+\b", re.I)
_PLAYS = (r"(?:runs?|rush(?:es|ing)?|carr(?:y|ies)|catch(?:es)?|receptions?|receiving|pass(?:es|ing)?|completions?|"
          r"touchdowns?|tds?|scores?|plays?|gains?|field goals?|kicks?|games?)")
# plays of a given length ("runs of 20 or more yards"): allowed only when the requested stat names the same length.
# "an 11-yard touchdown" describes one play and cuts nothing off.
LENGTHS = re.compile(
    rf"\b{_PLAYS}\s+(?:of|from|beyond|over|longer than)\s+(?:at least\s+|more than\s+|over\s+|beyond\s+)?(\d+)"
    rf"(?:(?:\+|[- ]plus|\s+or (?:more|longer))|[- ]?yards?\b)|(?<!\ba )(?<!\ban )\b(\d+)(?:\+|-plus)?[- ]yard\s+{_PLAYS}\b", re.I)

POSITIONS = {
    "QB": r"quarterbacks?|QBs?|passers|signal[- ]callers?", "RB": r"running backs?|RBs?|tailbacks?|halfbacks?|backs",
    "WR": r"wide ?receivers?|wideouts?|WRs?", "TE": r"tight ends?|TEs?",
}
OTHER_POSITIONS = (r"line ?backers?|LBs?|edge(?: rushers?| defenders?)?|pass rushers?|defensive (?:ends?|tackles?|backs?|"
                   r"linem[ae]n)|corner ?backs?|corners|CBs?|safeties|safety|DBs?|DEs?|DTs?|interior \w+|kickers?|punters?|"
                   r"defenders?|linem[ae]n|slot \w+|returners?|full ?backs?")
ANY_POSITION = re.compile(rf"\b(?:{'|'.join(POSITIONS.values())}|{OTHER_POSITIONS}|receivers?|pass[- ]catchers?)\b", re.I)
_ANY = r"(?:(?:all|any|other|the|league's|NFL|NFL's|qualified|qualifying|a|an|fellow|\d+|starting) )*"
_POOL = (r"\b(?:among|led|leads|leading|lead|topped|paced|of (?:all|any)|by an?|for an?|than any(?: other)?|atop|of \d+|"
         r"(?:most|fewest|highest|lowest|best|worst|first|second|third|fourth|fifth) (?:of|for|by)) " + _ANY)
APPOSITION = re.compile(
    r"^(?:\s+(?:star|starting|rookie|veteran|backup|second-year|third-year|All-Pro|Pro Bowl|defensive|offensive|great|legend))*"
    r"\s+(?:" + "|".join(POSITIONS.values()) + "|" + OTHER_POSITIONS + r"|star|legend|great|receivers?|starter)\b", re.I)

_THE = r"(?:(?:the|his|new|their)\s+)*(?:\d{4}\s+)?$"
OWN = re.compile(r"\b(?:for|with|as an?|joining|joined|between|in an?|his|became an?|(?:traded?|dealt|sent|moved|came|going|"
                 r"went|back|headed)\s+(?:back\s+)?to|signed (?:with|by)|acquired by|arriving in|arrived in|left)\s+" + _THE, re.I)
AGAINST = re.compile(r"\b(?:against|versus|vs\.?|facing|faced|over|beat|beating|defeating|defeated|past|downed|torched|"
                     r"shredded|burned|gashed|torching|swept|to|upset|routed|crushed|thrashed|edged|hosting|visiting)\s+"
                     r"(?:(?:the|a|an|rival|division|visiting|previously|unbeaten)\s+)*$", re.I)
LED = re.compile(r"\b(?:led|leads|leading|paced|topped)\s+(?:the\s+)?(?:\d{4}\s+)?$", re.I)
AT = re.compile(r"(?:\bat|@|\bvisiting)\s+(?:the\s+)?$", re.I)
IN = re.compile(r"\bin\s+$", re.I)

HARMLESS = set("""
a an the his her their its this that these those he she they it him them who which nfl league leagues football season
seasons year years campaign career regular game games history franchise all whole entire full just only mere total
totals combined single own breakout mvp rookie sophomore historic record records sensational best big monster dominant
huge great incredible stellar elite strong remarkable impressive disappointing offense offensive defense defensive
pro bowl all-pro heisman award winning triple crown process air ground span mark clip rate average pace efficiency total
and or of to for by was were had has have led leads leading lead ranked rank ranking first second third fourth fifth
sixth seventh eighth ninth tenth top most fewest highest lowest high low place spot percent team teams club overall
number numbers stat stats category board standings way far also well even though qualified qualifying players player
anyone everyone everybody nobody one snaps opponents opponent opposing more less than no about roughly nearly almost
approximately exactly attempts plays per every each average minus negative both starter
""".split()) - {"way"}
SCOPING = re.compile(r"\b(in|on|at|during|over|after|before|since|until|through|throughout|from|against|versus|vs|with|"
                     r"without|when|under|outside|inside|within|among|amongst|behind|despite|off|down|between|as|across|"
                     r"following|prior to|entering)\b", re.I)
_STOP = re.compile(r"[.;:()!?]|,(?!\d)|\b(?:in|on|at|during|over|after|before|since|until|through|throughout|from|against|"
                   r"versus|vs|with|without|when|under|outside|inside|within|among|behind|despite|off|down|between|as|"
                   r"across|and|but|while|which|who|that|to|for|by|where|even|had|was|were|has|led|ran|threw|caught)\b|"
                   + f"[{MASK}{NAME_MASK}]", re.I)

LOW = re.compile(r"\b(?:fewest|lowest|least|smallest)\b(?! \d)|\b(?:nobody|no one|no (?:other )?(?:player|team|\w+back))\b[^.,;]{0,30}\b"
                 r"(?:fewer|lower|less)\b", re.I)
HIGH = re.compile(r"(?<!at )\b(?:most|highest|largest|biggest)\b|\b(?:nobody|no one|no (?:other )?(?:player|team|\w+back))\b"
                  r"[^.,;]{0,30}\b(?:more|higher|better)\b", re.I)
WORST = re.compile(r"\bworst\b", re.I)
BEST = re.compile(r"\bbest\b", re.I)
LED_LEAGUE = re.compile(r"\b(?:led|leads|leading|lead|topped|tops|paced) (?:the )?(?:entire )?(?:league|NFL)\b|"
                        r"\b(?:league|NFL)[- ](?:high|leading)\w*|\bthe league lead\b", re.I)
_PLACE = (r"(?:most|fewest|highest|lowest|best|worst|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
          r"\d+(?:st|nd|rd|th)|last)")
LEAGUE_RANK = re.compile(
    LED_LEAGUE.pattern + r"|\bleague[- ](?:low|best|worst)\b|\bNFL[- ](?:low|best|worst)\b|"
    r"\brank(?:ed|s|ing)?\b|\btop[- ](?:\d+|five|ten|three)\b|\bno\. ?\d+\b|"
    rf"\b{_PLACE}\b[^.,;]{{0,45}}\b(?:in|of) (?:the )?(?:entire )?(?:league|NFL)\b(?! history)|"
    r"\b(?:nobody|no one|no (?:other )?(?:player|team|\w+back))\b[^.,;]{0,30}\b(?:more|fewer|higher|lower|better)\b", re.I)
ALL_TIME = re.compile(r"\b(?:NFL|league|franchise|team|club) (?:history|record)\b|\ball[- ]time\b|\bever\b", re.I)
# "52nd of 53": the size says which players were ranked, whatever cutoff produced it
POOL_SIZE = re.compile(rf"\b(?:{_PLACE}|dead last)\s+(?:out )?(?:of|among)\s+(?:the\s+|all\s+)?(\d{{1,3}})\b(?!\s*(?:-|games|weeks|yards))", re.I)
CONFERENCE = re.compile(r"\b(?:led|leads|leading|topped|in|among|of) the (?:AFC|NFC)\b(?! (?:east|west|north|south))", re.I)
CAREER = re.compile(r"\bcareer\b(?![- ](?:high|best|low|worst|year|day|night|long))|\bsince (?:joining|signing with|arriving)|"
                    r"\b(?:in|during) his (?:time|tenure|years) (?:with|in)\b|\bas a (?:pro|professional)\b", re.I)


@dataclass
class Mention:
    codes: frozenset
    cue: str  # own, apposition, led, opponent, at, in, plain
    start: int
    end: int
    city: bool = False


@dataclass
class Scope:
    weeks: list | None = None  # [first, last], last None for the rest of the season
    week: int | None = None
    games: list | None = None  # ["first" or "last", count]
    game_count: int | None = None
    mentions: list = field(default_factory=list)
    position: str | None = None
    pool_size: int | None = None
    venue: str | None = None
    division: str | None = None  # "any" or a division's name
    pin: dict = field(default_factory=dict)  # date, weekday, night, holiday, edge, result, stadium
    years: list = field(default_factory=list)
    together: list = field(default_factory=list)  # seasons one number covers, as in "2024 and 2025"
    open_years: bool = False  # since 2020, the 2010s
    until_year: int | None = None  # a career "through 2024"
    nth: int | str | None = None  # which season of his career, or "last"
    nth_with_team: bool = False
    relative: int | None = None  # this season 0, last season -1
    n_seasons: int | None = None
    career: bool = False
    after_trade: bool = False
    splits: list = field(default_factory=list)
    lengths: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    covered: set = field(default_factory=set)

    @property
    def one_game(self):
        """True when the wording speaks of a single game, whichever of its details name it."""
        return bool(self.week or self.pin)

    @property
    def partial(self):
        return bool(self.weeks or self.games or self.one_game or self.unresolved or self.venue or self.division)


def number(text):
    text = text.lower()
    return NUMBER_WORDS[text] if text in NUMBER_WORDS else int(text)


class _Reader:
    """The claim with every phrase already accounted for masked out of `left`."""

    def __init__(self, text):
        self.text = self.left = text
        self.scope = Scope()

    def take(self, match, mask=MASK):
        start, end = match.span()
        self.scope.covered |= words(self.text[start:end])
        self.left = self.left[:start] + mask * (end - start) + self.left[end:]

    def each(self, pattern, flags=re.I, mask=MASK):
        for match in list(re.finditer(pattern, self.left, flags)):
            yield match
            self.take(match, mask)

    def first(self, pattern, flags=re.I):
        found = re.search(pattern, self.left, flags)
        if found:
            self.take(found)
        return found


def words(text):
    return {w.strip("'-") for w in re.findall(r"[a-z0-9][a-z0-9'.-]*", text.lower().replace("\u2019", "'"))}


def years(text):
    """Season years in the text. A count such as "2000 yards" is not one."""
    found = re.findall(rf"(?<![\d,.$-])({YEAR})(?![\d,]\d|\d|[- ]?(?:yards?|yds|rushing|receiving|passing|points|snaps)\b)", text)
    return [int(y) for y in found]


def _windows(r):
    s, week = r.scope, r"week\s+(" + N + r")\b"
    end = r"(?:\s+(?:on(?:wards?)?|forward|(?:through|to|until) the end of (?:the )?(?:\d{4} )?(?:regular )?(?:season|year)))"
    found = []
    for m in r.each(rf"\b(?:(?:from|in|over|between|during|through|across)\s+)?weeks?\s+({N})\s*(?:through|thru|to|-|\u2013|until|and)\s*"
                    rf"(?:week\s+)?({N})\b"):
        if re.search(r"\band\b", m[0]) and not re.search(r"\bbetween\b", m[0], re.I):
            s.unresolved.append(m[0])
        found.append([number(m[1]), number(m[2])])
    for m in r.each(rf"\b(?:through|thru|as of|up to)\s+(?:the end of )?{week}"):
        found.append([1, number(m[1])])
    for m in r.each(rf"\b(?:before|prior to|entering|heading into)\s+{week}"):
        found.append([1, number(m[1]) - 1])
    for m in r.each(rf"\bafter\s+{week}"):
        found.append([number(m[1]) + 1, None])
    for m in r.each(rf"\b(?:since|starting (?:in|with)|beginning (?:in|with))\s+{week}{end}?"):
        found.append([number(m[1]), None])
    for m in r.each(rf"\b(?:from\s+)?{week}{end}"):
        found.append([number(m[1]), None])
    for m in r.each(rf"\bthrough\s+(?:the\s+)?(?:(?:season's|year's)\s+)?(?:first\s+|opening\s+)?({N})\s+weeks\b"):
        found.append([1, number(m[1])])
    for m in r.each(rf"\b(?:(?:in|over|during|across)\s+)?(?:the\s+|his\s+|their\s+)?(first|opening|last|final|past|previous|closing)"
                    rf"\s+({N})\s+weeks\b"):
        found.append([1, number(m[2])] if m[1].lower() in ("first", "opening") else [-number(m[2]), None])
    for m in r.each(rf"\b({N})\s+weeks\s+into\b"):
        found.append([1, number(m[1])])
    singles = [number(m[1]) for m in r.each(rf"\b(?:(?:in|during|of)\s+)?{week}(?:\s+game)?")]
    if len(set(singles)) == 1 and not found:
        s.week = singles[0]
    elif singles:
        s.unresolved.append("several weeks")
    if len({tuple(f) for f in found}) > 1:
        s.unresolved.append("several windows")
    elif found:
        s.weeks = found[0]


def _games(r):
    s, found = r.scope, []
    lead = r"\b(?:(?:in|over|during|through|across|for|of)\s+)?(?:his|their|the|its|her)?\s*"
    noun = r"(?:regular[- ]season\s+)?(?:games|contests|outings|matchups)\b"
    for m in r.each(rf"{lead}\b(first|opening|last|final|previous|past|closing)\s+({N})\s+{noun}"):
        found.append(["first" if m[1].lower() in ("first", "opening") else "last", number(m[2])])
    for m in r.each(rf"\b(?:through|after)\s+(?:just\s+|only\s+)?({N})\s+{noun}"):
        found.append(["first", number(m[1])])
    for m in r.each(rf"\b({N})\s+games\s+into\b"):
        found.append(["first", number(m[1])])
    start = r.first(rf"\b(?:start(?:ed|ing)?|open(?:ed|ing)?|began|beginning)\s+(?:the\s+)?(?:{YEAR}\s+)?(?:season\s+)?(?:at\s+|with an?\s+)?"
                    r"(\d{1,2})-(\d{1,2})(?:-(\d))?\b")
    if start:
        # the record is the claim itself, so only its length is a limit
        found.append(["first", sum(int(g or 0) for g in start.groups())])
    close = r.first(rf"\b(?:clos(?:ed|ing)(?: out)?|end(?:ed|ing))\s+(?:the\s+)?(?:{YEAR}\s+)?(?:season\s+)?(?:on an?|with an?)\s+"
                    r"(\d{1,2})-(\d{1,2})(?:-(\d))?\s+(?:run|stretch|tear)\b")
    if close:
        found.append(["last", sum(int(g or 0) for g in close.groups())])
    if len({tuple(f) for f in found}) > 1:
        s.unresolved.append("several game ranges")
    elif found:
        s.games = found[0]
    counted = r.first(rf"\b(?:in|across|over|through)\s+(?:just\s+|only\s+|all\s+)?(?:his\s+|the\s+|their\s+)?({N})\s+"
                      r"(?:regular[- ]season\s+)?(?:games|starts)\b")
    if counted:
        s.game_count = number(counted[1])


def _pins(r):
    s, pin = r.scope, r.scope.pin
    date = r.first(rf"\b(?:on\s+)?(?:\w+day,?\s+)?{_DATE}")
    if date:
        month = next(i for name, i in MONTHS.items() if name.startswith(date[1].lower()[:3]))
        pin["date"] = (month, int(date[2]), int(date[3]) if date[3] else None)
    if r.first(r"\b(?:on\s+)?thanksgiving(?:\s+(?:day|night))?\b"):
        pin["holiday"] = "thanksgiving"
    if r.first(r"\b(?:on\s+)?black friday\b"):
        pin["holiday"] = "black friday"
    if r.first(r"\b(?:on\s+)?christmas(?:\s+day)?\b(?! eve)"):
        pin["holiday"] = "christmas"
    day = r.first(r"\b(?:on\s+)?(?:an?\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)(\s+night)?(?:\s+football)?\b(?!s)")
    if day:
        pin["weekday"] = day[1].capitalize()
        if day[2]:
            pin["night"] = True
    if r.first(rf"\b(?:in\s+)?(?:the\s+|his\s+|their\s+)?(?:{YEAR}\s+)?(?:season[- ]opener|(?<!home )opener|opening (?:day|night|week|game)|season-opening \w+)\b"
               r"(?:\s+of\s+the)?"):
        pin["edge"] = "first"
    elif r.first(rf"\b(?:in\s+)?(?:the\s+|his\s+|their\s+)?(?:{YEAR}\s+)?(?:regular[- ])?(?:season\s+)?finale\b"):
        pin["edge"] = "last"
    result = r.first(r"\bin\s+(?:an?|the|their|his|\w+'s)\s+(?:[\w\u2013-]+\s+){0,4}?(win|victory|triumph|rout|loss|defeat)\b(?=\s+(?:over|against|to|at|vs)|[.,]|\s+(?:in|on)\b|$)")
    if result:
        pin["result"] = "loss" if result[1].lower() in ("loss", "defeat") else "win"


def _team_mentions(r, teams):
    """teams: [(name, codes, is city)]. Longest names first, so "New York Jets" is one mention."""
    found = []
    for name, codes, city in teams:
        if name in r.left:
            for m in r.each(rf"\b{re.escape(name)}\b", 0):
                found.append(Mention(frozenset(codes), "plain", m.start(), m.end(), city))
    found.sort(key=lambda m: m.start)
    for i, m in enumerate(found):
        before, after = r.text[:m.start], r.text[m.end:]
        joined = i and re.fullmatch(r"(?:['\u2019]s?)?,?\s*(?:and|or|to|,)\s*(?:the\s+)?", r.text[found[i - 1].end:m.start])
        if re.match(r"(?:['\u2019]s?)?\s+(?:career|tenure|uniform)\b", after):
            m.cue = "own"
        elif APPOSITION.match(after) or re.match(rf"(?:['\u2019]s?)?\s+{NAME_MASK}", r.left[m.end:]):
            m.cue = "apposition" if not AGAINST.search(before) else "opponent"
        elif joined and found[i - 1].cue != "plain":
            m.cue = found[i - 1].cue
        elif LED.search(before):
            # "led the Eagles to 14 wins" ranks nobody
            m.cue = "own" if re.match(r"\s+(?:to|past|over|back)\b", after) else "led"
        elif OWN.search(before) and not re.search(r"\b(?:lost|fell|losing|falling)\s+\S*\s*to\s+(?:the\s+)?$", before, re.I):
            m.cue = "own"
        elif re.search(r"\bfrom\s+(?:the\s+)?$", before, re.I) and re.match(r"\s+to\s+", after):
            m.cue = "own"
        elif AGAINST.search(before):
            m.cue = "opponent"
        elif AT.search(before):
            m.cue = "at"
        elif m.city and IN.search(before):
            m.cue = "in"
    r.scope.mentions = found


def _pools(r):
    s = r.scope
    for position, pattern in POSITIONS.items():
        if r.first(_POOL + rf"(?:{pattern})\b"):
            if s.position:
                s.unresolved.append("several positions")
            s.position = position
    other = re.search(_POOL + rf"(?:{OTHER_POSITIONS})\b", r.left, re.I)
    if other:
        s.unresolved.append(other[0])


def _places(r, stadiums):
    s = r.scope
    for name in stadiums:
        if name in r.left and r.first(rf"\b(?:(?:in|at)\s+)?{re.escape(name)}(?!\w)", 0):
            s.pin["stadium"] = name
            break
    record = r"(?:\d{1,2}-\d{1,2}(?:-\d)?|undefeated|unbeaten|winless|perfect|records?|games|wins|losses)"
    for name in ("division", "divisional", *DIVISIONS):
        # winning the division, or ranking in it, does not limit the number
        if (r.first(rf"\b{record}\s+(?:mark\s+)?(?:in|within|against)\s+(?:the\s+|their\s+)?(?:own\s+)?{name}(?:\s+(?:games|opponents|foes|rivals|play))?\b")
                or r.first(rf"\bin\s+{name}\s+(?:games|play)\b")
                or r.first(rf"\b{name}\s+(?:record|games|wins|losses|opponents|foes|rivals|play)\b")
                or r.first(rf"\bagainst\s+(?:the\s+|their\s+)?{name}(?:\s+(?:opponents|foes|rivals))?\b")):
            s.division = name if name in DIVISIONS else "any"
            break
    if r.first(r"\b(?:at home|home (?:record|games|wins|losses))\b"):
        s.venue = "home"
    if r.first(r"\bon the road\b|\baway from home\b|\b(?:road|away) (?:record|games|wins|losses)\b"):
        if s.venue:
            s.unresolved.append("both venues")
        s.venue = "away"


def _seasons(r):
    """Which seasons the wording names: a list, a range, an open range, or a place in a career."""
    s = r.scope
    s.years = list(dict.fromkeys(years(r.text)))
    # "the 2024-25 season" is one season
    for _ in r.each(rf"\b{YEAR}-\d\d\b(?=\s+(?:NFL\s+)?(?:regular\s+)?(?:season|campaign))"):
        pass
    listed = r.first(rf"\b(?:(?:in|over|across|during|for)\s+)?(?:both\s+)?(?:the\s+)?({YEAR})((?:,\s*{YEAR})*),?\s+(?:and|&)\s+(?:the\s+|in\s+)?({YEAR})\b"
                     r"(?:\s+(?:NFL\s+)?(?:regular\s+)?seasons?)?")
    if listed:
        s.together = sorted(int(y) for y in re.findall(YEAR, listed[0]))
    span = r.first(rf"\b(?:(?:from|between|over|across|during)\s+)?(?:the\s+)?({YEAR})(?:\s*[-\u2013]\s*|\s+(?:to|through|until|and)\s+)({YEAR})\b"
                   r"(?:\s+(?:NFL\s+)?(?:regular\s+)?seasons?)?")
    if span and int(span[1]) < int(span[2]):
        s.together = list(range(int(span[1]), int(span[2]) + 1))
    through = r.first(rf"\bthrough\s+(?:the\s+)?(?:end of\s+)?(?:the\s+)?({YEAR})(?:\s+(?:NFL\s+)?(?:regular\s+)?season)?\b")
    entering = r.first(rf"\b(?:entering|heading into)\s+(?:the\s+)?({YEAR})(?:\s+(?:NFL\s+)?(?:regular\s+)?season)?\b")
    if through:
        s.until_year = int(through[1])
    elif entering:
        s.until_year = int(entering[1]) - 1
    if r.first(rf"\b(?:since|before|after|until|prior to|by|starting in|beginning in)\s+(?:the\s+)?(?:start of\s+|end of\s+)?(?:the\s+)?{YEAR}\b"
               rf"|\b{YEAR}s\b"):
        s.open_years = True
    for _ in r.each(rf"\b(?:in|during|of|for|over|throughout|across)?\s*(?:the\s+|his\s+|their\s+)?{YEAR}\b(?:\s+(?:NFL\s+)?(?:regular\s+)?(?:season|campaign|year))?"):
        pass
    counted = r.first(rf"\b(?:(?:in|over|across|through|during)\s+)?(?:(?:his|her|their|its|the)\s+)?(first|last|final|past|previous|opening)?\s*\b({N})\s+"
                      r"(?:NFL\s+|pro\s+|full\s+)?(?:seasons|years|campaigns)\b")
    if counted:
        s.n_seasons = number(counted[2])
        if counted[1]:
            s.unresolved.append(counted[0].strip())
    tail = (r"(?:\s+(?:as (?:a|an|the)\s+(?:\w+[- ])?(?:starter|pro|quarterback|head coach|play[- ]caller)|in the (?:league|NFL)|"
            r"under (?:center|head coach)\b))?")
    nth = r.first(r"\b(?:(?:in|during|as)\s+)?(?:his|her|their|its)\s+(" + "|".join(ORDINALS) + r"|final|last|\d+(?:st|nd|rd|th))"
                  r"(?:[- ](?:NFL|full|pro|professional|career))?\s+(?:season|year|campaign)\b" + tail)
    rookie = r.first(r"\bas an?\s+(?:\w+\s+)?rookie\b(?!\s+(?:quarterback|receiver|running|tight|corner|safety|edge|line))|\brookie (?:season|year|campaign)\b")
    if nth:
        word = nth[1].lower()
        s.nth = "last" if word in ("final", "last") else ORDINALS.get(word) or int(re.match(r"\d+", word)[0])
        s.nth_with_team = bool(re.match(r"\s+(?:with|in|for|as an?)\b", r.text[nth.end():]))
    elif rookie:
        s.nth = 1
    if r.first(r"(?<!his )(?<!her )(?<!their )(?<!its )\blast (?:season|year)\b"):
        s.relative = -1
    elif r.first(r"\bthis (?:season|year)\b"):
        s.relative = 0


def _leftovers(r, vocabulary):
    """Scoping phrases with a word nothing above consumed and no stat uses."""
    for match in SCOPING.finditer(r.left):
        rest = r.left[match.end():]
        stop = _STOP.search(rest)
        phrase = rest[:stop.start() if stop else None]
        plain = re.findall(r"[A-Za-z][\w'\u2019-]*", phrase)[:7]
        if any(not _known(w, vocabulary) for w in plain):
            r.scope.unresolved.append(f"{match[0]} {' '.join(plain)}")


def _known(word, vocabulary):
    word = re.sub(r"['\u2019]s?$", "", word.lower())
    return word in HARMLESS or word in vocabulary or word in NUMBER_WORDS or not re.search(r"[a-z]", word)


@functools.lru_cache(maxsize=4096)
def read(claim, names=(), teams=(), stadiums=(), vocabulary=frozenset()):
    """The Scope of a claim. names are the people in it, whose names can hold a team's or a city's."""
    r = _Reader(claim)
    s = r.scope
    s.career = bool(CAREER.search(claim))
    sized = POOL_SIZE.search(claim)
    s.pool_size = int(sized[1]) if sized else None
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        for _ in r.each(rf"\b{re.escape(name)}(?!\w)", mask=NAME_MASK):
            pass
    for _ in r.each(PLAYOFF_RESULT.pattern):
        pass
    for _ in r.each(r"\b(?:on|for) the (?:season|year)\b|\bas well as\b|\bin addition(?: to)?\b|\bin (?:NFL|league|franchise|team|club) history\b|"
                    r"\bso far\b|\bto date\b|\bin total\b|\bin all\b|\bas of (?:now|today)\b|\bat (?:quarterback|running back)\b|"
                    r"\bthrough the air\b|\bon the ground\b|\bfrom scrimmage\b|\bafter (?:the )?(?:catch|contact)\b|"
                    r"\bover (?:the )?expect(?:ed|ation)\b|\bover (?:a|the course of the|the full) (?:full )?season\b"):
        pass
    s.after_trade = bool(r.first(r"\b(?:after|following|since)\s+(?:the|a|his|being|getting)\s+(?:mid-?season\s+)?trade(?:d)?\b"))
    _places(r, stadiums)
    found = UNSUPPORTED.search(re.sub(rf"\b{_DATE}", " ", r.left, flags=re.I))
    if found:
        s.unresolved.append(found[0])
    _windows(r)
    _games(r)
    _pins(r)
    _team_mentions(r, teams)
    _pools(r)
    _seasons(r)
    s.splits = [m[0].lower().replace("-", " ") for m in SPLITS.finditer(r.left)]
    s.lengths = [m[1] or m[2] for m in LENGTHS.finditer(r.left)]
    _leftovers(r, vocabulary)
    return s


def uncovered(limits, scope, vocabulary):
    """The router's limit phrases that hold a word neither the scope, a stat nor a plain filler accounts for."""
    out = []
    for phrase in limits or ():
        odd = [w for w in words(str(phrase)) if w not in scope.covered and not _known(w, vocabulary)
               and not SCOPING.fullmatch(w)]
        if odd:
            out.append(str(phrase))
    return out


# --- the clause and the numbers of a claim ---

STRONG_BREAK = re.compile(r"\s*(?:;|,?\s+\b(?:but|while|whereas|although|though|even though|despite|yet)\b)\s*", re.I)
WEAK_BREAK = re.compile(r"\s*(?:,(?!\d)|\band\b)\s*", re.I)
FIGURE = re.compile(r"(?<![\w.,-])-?\d[\d,]*(?:\.\d+)?|(?<![\w])-?\.\d+")
_ORDINAL = re.compile(r"(?:st|nd|rd|th)\b", re.I)


def figures(claim):
    """[(start, end, text)] of the numbers that can be a stat's value: not years, weeks, game counts, records,
    ranks or cutoffs."""
    out = []
    for m in FIGURE.finditer(claim):
        text = m[0].rstrip(",")
        start, end = m.start(), m.start() + len(text)
        before, after = claim[:start], claim[end:]
        if re.fullmatch(YEAR, text) and years(claim[max(0, start - 1):end + 12]) or _ORDINAL.match(after):
            continue
        if re.search(r"\b(?:weeks?|no\.|number|top|ranked|rank|at least|minimum(?: of)?|min\.?|super bowl|age|#)[\s-]*$", before, re.I):
            continue
        if re.search(r"\bweeks?\s+\w+\s*(?:through|to|-|\u2013|and)\s*(?:week\s+)?$", before, re.I):
            continue
        if re.match(r"(?:\s+or more\b|\+|\s+(?:regular[- ]season\s+)?(?:games?|starts?|weeks?|seasons?|years?)\b|[-\u2013]\d|-(?:yard|game|week)\b)", after, re.I):
            continue
        if re.search(r"\d[-\u2013]$", before) or re.search(rf"\b(?:{_MONTH})\.?\s+$", before):
            continue
        # "ranked 29th of 32 teams"
        if re.search(r"\b(?:\d+(?:st|nd|rd|th)|first|last)\s+(?:of|out of|among)\s+(?:the\s+)?$", before, re.I):
            continue
        out.append((start, end, text))
    return out


def _amount(text):
    return Decimal(str(text).replace(",", ""))


def located(claim, value=None):
    """The (start, end, text) of the claim's number that equals value, else its only number, else None."""
    spots = figures(claim)
    if value is not None:
        try:
            wanted = abs(_amount(str(value).strip().rstrip("%")))
        except ArithmeticError:
            wanted = None
        same = [f for f in spots if wanted is not None and abs(_amount(f[2])) == wanted]
        if same:
            return same[0]
    return spots[0] if len(spots) == 1 else None


def clause(claim, value=None, stat=""):
    """The part of the claim that holds the number, or the whole claim when the number is not pinned down.

    stat is the words the request uses for the statistic; they pick the part when the value does not."""
    spot = located(claim, value)
    parts = _segments(claim)
    if spot is None:
        wanted = words(stat)
        fitting = [p for p in parts if wanted and wanted <= words(claim[p[0]:p[1]])]
        return claim[slice(*fitting[0])] if len(fitting) == 1 else claim
    return claim[slice(*next(p for p in parts if p[0] <= spot[0] < p[1]))]


def _segments(claim):
    """[(start, end)] spans of the claim, cut at a contrast word and between numbers joined by "and" or a comma."""
    spots = figures(claim)
    cuts = [(0, 0)] + [m.span() for m in STRONG_BREAK.finditer(claim)] + [(len(claim), len(claim))]
    out = []
    for (_, start), (end, _) in zip(cuts, cuts[1:]):
        inside = [f for f in spots if start <= f[0] < end]
        for m in WEAK_BREAK.finditer(claim, start, end):
            before = [f for f in inside if start <= f[0] and f[1] <= m.start()]
            if before and any(f[0] >= m.end() for f in inside):
                out.append((start, m.start()))
                start = m.end()
        out.append((start, end))
    return [p for p in out if p[1] > p[0]] or [(0, len(claim))]


HEDGE = re.compile(r"\b(?:about|around|roughly|approximately|nearly|almost|over|under|more than|less than|fewer than|at least|"
                   r"at most|just over|just under|close to|some|better than|north of|upwards? of|below|above|as many as|"
                   r"up to)\s+(?:a\s+|an\s+)?$|~$", re.I)
DIGITS = {0: "a whole number", 1: "one decimal", 2: "two decimals", 3: "three decimals", 4: "four decimals"}


def rounded(value, digits):
    """value to that many decimals, half away from zero. The nine-digit step only removes float noise."""
    exact = Decimal(repr(value)).quantize(Decimal(1).scaleb(-9), ROUND_HALF_UP)
    return exact.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)


def note(value, figure):
    """The value at the figure's own precision, such as "63.6 to one decimal". Never says whether it matches."""
    digits = len(figure.partition(".")[2])
    if digits not in DIGITS:
        return None
    shown = rounded(value, digits)
    return f"{abs(shown) if shown == 0 else shown:,} to {DIGITS[digits]}"


def hedged(claim, figure):
    return bool(HEDGE.search(claim[:figure[0]]))
