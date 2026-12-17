"""Name matcher v2: the page ids a claim's wording points at, from the claim text alone.

Exact title aliases come first (longest phrase first, words are used once), then fuzzy full names, then a last
name alone. A last name alone is only taken when it is unambiguous after every cue in the claim (team, position,
season) has been applied: a wrong-page boost is worse than none. Pages that share a name (two Justin Jeffersons)
are resolved to one page by context, then fame, then the v1 library, or to none. The thresholds are fixed, not
tuned on any eval.
"""

import functools
import re

from rapidfuzz import fuzz, process

from src.corpus import wikipedia
from src.corpus.manifest import SUFFIXES
from src.rag import bm25

MATCHER_VERSION = "3"  # bump when the matching rules or thresholds change
ARM_TAG = "b"  # leaderboard arm suffix that separates this matcher from the version 2 one on the same corpus

FUZZY_MIN_SCORE = 86
FUZZY_MIN_LENGTH = 8
FUZZY_MARGIN = 6
FUZZY_CANDIDATE_FLOOR = FUZZY_MIN_SCORE - FUZZY_MARGIN  # a rival closer than the margin must score above this
FUZZY_WINDOWS = (3, 2)

RULE_ORDER = ("full_title", "no_disambiguator", "suffix_variant", "initials", "season_alias", "nickname")
LEAGUES = (("nfl",), ("afl",))  # "<year> NFL" would match nearly every claim, so it is not an alias
TOKEN = re.compile(r"[^\s()\[\]/\u2013\u2014]+")
NON_WORD = re.compile(r"[^\w\s]")
PARENTHETICAL = re.compile(r"\([^)]*\)")
QUOTED = re.compile(r"[“\"]([^”\"]{2,40})[”\"]")
NICKNAME_LINE = re.compile(r"^Nicknames?(?:\(s\))?:\s*(.*)$", re.I)
PROSE = re.compile(r"\b(?:is|was) (?:an?|the|one)\b")
POSITION_ABBREVIATIONS = re.compile(
    r"\b(QB|RB|HB|FB|WR|TE|OT|OG|OL|DE|DT|NT|DL|LB|ILB|OLB|MLB|CB|FS|SS|DB)\b")
YEAR = re.compile(r"\d{4}")

# Words that are ordinary English or a bare title word, so a capitalized one is not evidence of a player.
COMMON_WORDS = frozenset("""
    the this that there then they their with from after before while during when where which what who
    white black brown green blue gray grey young old king prince duke earl love good best big little long
    rocket tank bear hammer hawk eagle tiger lion wolf fox bull ram bomb king hero legend general major
    captain sir doctor mister school state college team game season week league super bowl pro all
    national american football player players coach coaches quarterback receiver running back
""".split())

# A bare last name that is also a football or English word names a player far less often than it names the word
# ("Pro Football Hall of Fame" is not John Hall). The words above are already excluded; these are the rest.
LAST_NAME_STOP = COMMON_WORDS | frozenset("""
    hall fame field fields house rice strong draft combine conference division free short long sharp
""".split())
FAME_RANK = {"high": 3, "mid": 2, "low": 1}

CUES = ("team", "pos", "season")


def check_text(text):
    if not isinstance(text, str):
        raise TypeError(f"name matching takes the claim text only, got {type(text).__name__}")


# --- Text and titles --------------------------------------------------------

def tokenize(text):
    """[(normalized word, capitalized, start, end)] in the same normal form as the aliases."""
    out = []
    for found in TOKEN.finditer(text):
        raw = found.group()
        word = NON_WORD.sub("", bm25.fold(raw))
        if not word:
            continue
        first = next((c for c in raw if c.isalpha()), "")
        out.append((word, first.isupper() or raw[0].isdigit(), found.start(), found.end()))
    return out


def words_of(text):
    return [t[0] for t in tokenize(text)]


def _join_initials(words):
    """["j", "p", "losman"] -> ["jp", "losman"], which is how "J.P. Losman" normalizes."""
    out, run = [], ""
    for word in [*words, ""]:
        if len(word) == 1 and word.isalpha():
            run += word
            continue
        if run:
            out.append(run)
            run = ""
        if word:
            out.append(word)
    return out


def _drop_middle_initial(words):
    return [w for i, w in enumerate(words)
            if not (0 < i < len(words) - 1 and len(w) == 1 and w.isalpha() and len(words[i - 1]) > 1)]


def is_player(page):
    return page.get("article_type") == "player"


def name_words(title):
    """The title's words without the disambiguator, suffix kept: "Marvin Harrison Jr." -> [marvin, harrison, jr]."""
    return words_of(PARENTHETICAL.sub(" ", title))


def without_suffix(words):
    return [w for w in words if w not in SUFFIXES]


def alias_table(page):
    """{words tuple: rule} for one page, the first rule that produces a phrase wins."""
    title = page["title"]
    out = {}

    def add(words, rule):
        if len(words) >= 2:
            out.setdefault(tuple(words), rule)

    base = name_words(title)
    if PARENTHETICAL.search(title):
        add(words_of(title), "full_title")
        add(base, "no_disambiguator")
    else:
        add(base, "full_title")
    forms = [base]
    if is_player(page):
        stripped = without_suffix(base)
        if stripped != base:
            add(stripped, "suffix_variant")
            forms.append(stripped)
    for words in forms:
        add(_join_initials(words), "initials")
        add(_drop_middle_initial(words), "initials")
    full = words_of(title)
    if len(full) > 2 and full[-1] == "season" and YEAR.fullmatch(full[0]) and tuple(full[1:-1]) not in LEAGUES:
        add(full[:-1], "season_alias")
    return out


def last_name(page):
    words = without_suffix(name_words(page["title"]))
    return words[-1] if len(words) >= 2 else None


# --- Nicknames --------------------------------------------------------------

def _infobox_and_first_line(text):
    """(infobox lines, first prose line). The infobox is everything before the first "X is a ..." sentence."""
    lines = text.split("\n")[:90]
    for i, line in enumerate(lines):
        if len(line) > 40 and PROSE.search(line[:300]):
            return lines[:i], line
    return lines, ""


def _clean_nickname(raw):
    nick = re.sub(r"^the\s+", "", raw.strip().strip(",.;"), flags=re.I)
    words = words_of(nick)
    if not words or len(words) > 4 or not any(c.isalpha() for c in nick) or any(len(w) == 1 for w in words):
        return None
    return nick


def nicknames(text):
    """Nicknames from the infobox "Nickname(s)" line and the quoted names in the first sentence."""
    info, first = _infobox_and_first_line(text)
    raw = []
    for line in info:
        found = NICKNAME_LINE.match(line)
        if found:
            value = found.group(1)
            raw += QUOTED.findall(value) or re.split(r"[,;]", value)
    raw += QUOTED.findall(first[:300])
    return list(dict.fromkeys(n for n in map(_clean_nickname, raw) if n))


# --- Profiles ---------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def franchises():
    """[(franchise page title, [names])] from configs/corpus.yaml, and the last season."""
    config = wikipedia.load_config()
    return [(f["page"], list(f["names"])) for f in config["franchises"]], int(config["season_end"])


def franchise_years(info):
    """{franchise page: set of seasons} for every franchise named in the infobox lines.

    A franchise named without a parseable range gets an empty set: the team is known, the years are not.
    """
    pairs, last_season = franchises()
    joined = "\n".join(info)
    found = {}
    for page, names in pairs:
        if any(name in joined for name in names):
            found[page] = wikipedia.career_years(info, names, last_season)
    return found


def build_profiles(pages):
    """{page_id: {"last", "pos", "teams": {franchise: years}, "years"}} for the player pages."""
    profiles = {}
    for page in pages:
        if not is_player(page):
            continue
        info, _ = _infobox_and_first_line(page.get("text", ""))
        teams = franchise_years(info)
        position = page.get("position")
        if position in (None, "other"):
            line = next((l for l in info if l.startswith("Position:")), "")
            group = wikipedia.pos_group(line.partition(":")[2]) if line else "other"
            position = group if group != "other" else None
        profiles[int(page["page_id"])] = {
            "last": last_name(page), "pos": position, "teams": teams,
            "years": set().union(*teams.values()) if teams else set()}
    return profiles


# --- The matcher ------------------------------------------------------------

class NameMatcher:
    """Find the pages a claim names, by exact alias, fuzzy full name, or an unambiguous last name."""

    def __init__(self, pages, active_ids=(), profiles=None, v1_ids=()):
        pages = list(pages)
        self.active = {int(p) for p in active_ids}
        self.v1_ids = {int(p) for p in v1_ids}
        self.player_ids = {int(p["page_id"]) for p in pages if is_player(p)}
        self.fame = {int(p["page_id"]): FAME_RANK.get(p.get("fame_tier"), 0) for p in pages if is_player(p)}
        self.profiles = build_profiles(pages) if profiles is None else {int(k): v for k, v in profiles.items()}
        self.exact = {}  # words tuple -> {page id: rule}
        self.by_last = {}
        self.fuzzy_choices = {}  # first letter -> [normalized full names]
        self.fuzzy_pages = {}  # normalized full name -> page ids
        single_words, last_names, nick_owners, first_names = set(), set(), {}, set()
        for page in pages:
            pid = int(page["page_id"])
            for words, rule in alias_table(page).items():
                self._add(words, pid, rule)
            if len(words_of(page["title"])) == 1:
                single_words.add(words_of(page["title"])[0])
            if not is_player(page):
                continue
            profile = self.profiles.get(pid) or {"last": last_name(page)}
            last = profile.get("last")
            if last:
                self.by_last.setdefault(last, []).append(pid)
                last_names.add(last)
            base = name_words(page["title"])
            first_names.add(base[0])
            for words in (base, without_suffix(base)):
                full = " ".join(words)
                if len(words) >= 2 and len(full) >= FUZZY_MIN_LENGTH:
                    self.fuzzy_pages.setdefault(full, set()).add(pid)
            for nick in nicknames(page.get("text", "")):
                nick_words = words_of(nick)
                if len(nick_words) >= 2:
                    self._add(tuple(nick_words), pid, "nickname")
                else:
                    nick_owners.setdefault(nick_words[0], set()).add(pid)
                if last:
                    self._add((*nick_words, last), pid, "nickname")
        for full in self.fuzzy_pages:
            self.fuzzy_choices.setdefault(full[0], []).append(full)
        franchise_words = {w for _, names in franchises()[0] for name in names for w in words_of(name)}
        self.nick1 = {w: next(iter(owners)) for w, owners in nick_owners.items()
                      if len(owners) == 1 and len(w) >= 3 and w not in COMMON_WORDS and w not in last_names
                      and w not in single_words and w not in franchise_words and not w.isdigit()
                      and w not in first_names}  # a quoted given name like "Randy" would match every Randy
        self.longest = max(map(len, self.exact), default=0)
        self.sizes = sorted({len(k) for k in self.exact}, reverse=True)
        self.team_words = self._team_words()

    def _add(self, words, pid, rule):
        slot = self.exact.setdefault(tuple(words), {})
        if pid not in slot or RULE_ORDER.index(rule) < RULE_ORDER.index(slot[pid]):
            slot[pid] = rule

    @staticmethod
    def _team_words():
        """{words tuple: franchise page} for full names, nickname words and unambiguous cities."""
        pairs, _ = franchises()
        found, ambiguous = {}, set()

        def put(words, page):
            if found.setdefault(words, page) != page:
                ambiguous.add(words)

        for page, names in pairs:
            for name in names:
                words = tuple(words_of(name))
                put(words, page)
                if len(words) >= 2 and "-" not in name and words[-1] != "team":
                    put(words[-1:], page)
                    put(words[:-1], page)
        return {k: v for k, v in found.items() if k not in ambiguous}

    # --- cues in a claim ---

    def _claim_cues(self, toks, text):
        words = [t[0] for t in toks]
        teams = set()
        longest = max(map(len, self.team_words), default=1)
        for size in range(1, longest + 1):
            for i in range(len(words) - size + 1):
                team = self.team_words.get(tuple(words[i:i + size]))
                if team and all(toks[j][1] for j in range(i, i + size)):
                    teams.add(team)
        first, last = wikipedia.load_config()["season_start"], franchises()[1]
        years = {int(w) for w in words if YEAR.fullmatch(w) and first <= int(w) <= last}
        lowered = text.lower()
        positions = {group for group, pattern in wikipedia.POSITION_PATTERNS if re.search(pattern, lowered, re.I)}
        positions |= {wikipedia.ABBREVIATIONS[a] for a in POSITION_ABBREVIATIONS.findall(text)}
        return {"team": teams, "pos": positions, "season": years}

    def _fails(self, pid, cue, values):
        """True when the claim's cue contradicts what the player's profile holds. Missing data never fails."""
        profile = self.profiles.get(pid) or {}
        if cue == "team":
            held = profile.get("teams")
            return bool(held) and not values & set(held)
        if cue == "pos":
            held = profile.get("pos")
            return bool(held) and held not in values
        held = profile.get("years")
        return bool(held) and not values & held

    def _last_name_page(self, word, cues):
        candidates = self.by_last[word]
        active = [p for p in candidates if p in self.active]
        if len(active) == 1 and not any(cues[c] and self._fails(active[0], c, cues[c]) for c in ("team", "season")):
            return active[0], "last_name_unique_active"
        present = [c for c in CUES if cues[c]]
        if not present:
            return None, None
        left = [p for p in candidates if not any(self._fails(p, c, cues[c]) for c in present)]
        if len(left) == 1:
            return left[0], "last_name_narrowed:" + "+".join(present)
        return None, None

    # --- matching ---

    def _fuzzy(self, toks, used):
        """[(score, window size, start, page ids, name)] best first. Pages that share a name are one candidate."""
        found = []
        for size in FUZZY_WINDOWS:
            for i in range(len(toks) - size + 1):
                if not toks[i][1] or any(used[i:i + size]) or len(toks[i][0]) < 2:
                    continue  # a one-letter first word is an initial, which fuzzy matching cannot tell apart
                query = " ".join(t[0] for t in toks[i:i + size])
                bucket = self.fuzzy_choices.get(query[:1])
                if len(query) < FUZZY_MIN_LENGTH or not bucket:
                    continue
                groups = {}
                for choice, score, _ in process.extract(query, bucket, scorer=fuzz.ratio,
                                                        score_cutoff=FUZZY_CANDIDATE_FLOOR, limit=12):
                    key = " ".join(without_suffix(choice.split()))
                    best, pids, name = groups.get(key, (0, set(), choice))
                    groups[key] = (max(best, score), pids | self.fuzzy_pages[choice],
                                   choice if score > best else name)
                ranked = sorted(groups.values(), key=lambda g: (-g[0], min(g[1])))
                if not ranked or ranked[0][0] < FUZZY_MIN_SCORE:
                    continue
                if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < FUZZY_MARGIN:
                    continue
                found.append((ranked[0][0], size, i, tuple(sorted(ranked[0][1])), ranked[0][2]))
        found.sort(key=lambda f: (-f[0], -f[1], f[2]))
        return found

    def _fits(self, pid, cue, values):
        """True when the player's profile positively holds one of the claim's cue values."""
        profile = self.profiles.get(pid) or {}
        if cue == "team":
            return bool(values & set(profile.get("teams") or ()))
        if cue == "pos":
            return profile.get("pos") in values
        return bool(values & (profile.get("years") or set()))

    def resolve_homonyms(self, pids, cues):
        """One page id for pages that share a name, or None. Context first, then fame tier, then the v1 library."""
        pids = sorted(pids)
        present = [c for c in CUES if cues[c]]
        pool = [p for p in pids if not any(self._fails(p, c, cues[c]) for c in present)] or pids
        fits = {p: sum(self._fits(p, c, cues[c]) for c in present) for p in pool}
        pool = [p for p in pool if fits[p] == max(fits.values())]
        for keep in (lambda p: self.fame.get(p, 0) == max(self.fame.get(q, 0) for q in pool),
                     lambda p: p in self.v1_ids):
            if len(pool) == 1:
                break
            narrowed = [p for p in pool if keep(p)]
            pool = narrowed or pool
        return pool[0] if len(pool) == 1 else None

    def explain(self, text):
        """[{"page_id", "rule", "alias", "span"}] in the order matched; span is the claim's character range."""
        check_text(text)
        toks = tokenize(text)
        words = [t[0] for t in toks]
        used, out = [False] * len(toks), []

        def emit(pid, rule, alias, start, size):
            used[start:start + size] = [True] * size
            out.append({"page_id": pid, "rule": rule, "alias": alias,
                        "span": (toks[start][2], toks[start + size - 1][3])})

        cue_cache = []

        def claim_cues():
            if not cue_cache:
                cue_cache.append(self._claim_cues(toks, text))
            return cue_cache[0]

        def one_player(pids):
            """The pids with a group of same-name players cut to the one the claim's context points at."""
            players = [p for p in pids if p in self.player_ids]
            if len(players) < 2:
                return list(pids)
            chosen = self.resolve_homonyms(players, claim_cues())
            return [p for p in pids if p not in self.player_ids] + ([] if chosen is None else [chosen])

        for size in self.sizes:
            for start in range(len(words) - size + 1):
                hit = self.exact.get(tuple(words[start:start + size]))
                if hit and not any(used[start:start + size]):
                    alias = " ".join(words[start:start + size])
                    used[start:start + size] = [True] * size
                    out.extend({"page_id": pid, "rule": hit[pid], "alias": alias,
                                "span": (toks[start][2], toks[start + size - 1][3])} for pid in sorted(one_player(hit)))
        for i, (word, cap, _, _) in enumerate(toks):
            if cap and not used[i] and word in self.nick1:
                emit(self.nick1[word], "nickname", word, i, 1)
        for score, size, start, pids, choice in self._fuzzy(toks, used):
            if any(used[start:start + size]):
                continue
            chosen = one_player(pids)
            if chosen:
                emit(chosen[0], f"fuzzy:{int(score)}", choice, start, size)
        for i, (word, cap, _, _) in enumerate(toks):
            if not cap or used[i] or word in LAST_NAME_STOP or word not in self.by_last:
                continue
            cues = claim_cues()
            pid, rule = self._last_name_page(word, cues)
            if pid is not None:
                emit(pid, rule, word, i, 1)
        return out

    def match(self, text):
        """Sorted page ids."""
        return sorted({entry["page_id"] for entry in self.explain(text)})
