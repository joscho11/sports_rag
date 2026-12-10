"""Claims from article sentences.

A model writes a claim from a sentence, code changes one detail for the contradicted half, a
second model call rewords it without knowing the label, and a third checks it blind. Claims that
fail any check are dropped.
"""

import json
import random
import re
from collections import Counter

from src import llm
from src.corpus.manifest import normalize_title
from src.evals.core import SEED, display_name, has_value, interleave, last_name, sha, shares_run, split_sentences

BATCH = 10
CARDINALS = "one two three four five six seven eight nine ten eleven twelve".split()
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
FACT = re.compile(r"draft|overall|\bround\b|Pro Bowl|All-Pro|All-Decade|MVP|Most Valuable|of the Year|"
                  r"\bfirst\b|\btraded\b|\brecord\b|Super Bowl|Hall of Fame|champion|\bled the\b", re.I)
CHECKABLE = re.compile(r"\d|\b(" + "|".join(CARDINALS + ORDINALS) + r")\b", re.I)
TOPICS = ("pro bowl", "all-pro", "all-decade", "super bowl", "most valuable", "mvp", "of the year", "draft",
          "round", "overall", "trade", "sign", "release", "waive", "record", "hall of fame", "rookie",
          "champion", "touchdown", "yard", "sack", "intercept", "reception", "retire", "captain", "led")

WRITE_PROMPT = """You write short claims for a football fact-checking test.
For each item, write one claim: a single standalone sentence stating one checkable fact from the
sentence about the subject. Name the subject with the full name exactly as given. Add no fact that
is not in the sentence or its section heading, and include the season or event when needed so the
claim makes sense on its own.
Only the subject's NFL (or 1960s AFL) career counts: the NFL draft, games, awards, records,
trades and NFL coaching. Use null for claim if the fact is about college, high school, early or
personal life, another sport or another football league.
"value" is the one detail of your claim that could be wrong: a number, a year, a draft round, an NFL
team or another person's name. Copy it character for character from the sentence into the claim.
"kind" is one of: number, year, round, team, name.
Check who "he" and "his" stand for. The fact must be about the subject: if the pronoun points to
someone else, or you cannot tell, use null for claim.
If the sentence has no checkable fact about the subject, use null for claim.
Reply with only a JSON list: [{"id": 1, "claim": "...", "value": "...", "kind": "..."}]
Items:
"""
REWORD_PROMPT = """Rewrite each claim in different words and with a different sentence structure.
Keep every name, number, year and team exactly as written. Add no fact and remove no fact.
Reorder each sentence so that no more than five words in a row stay as they were.
Keep who did what: never leave a "he" or "his" that could point to a different person.
Reply with only a JSON list: [{"id": 1, "claim": "..."}]
Claims:
"""
AGAIN_PROMPT = """These claims still read too much like their source. Rewrite each one so that no more than
four words in a row stay the same: break up long phrases and move the year, round or award to another
part of the sentence. Keep who did what. Keep every name, number, year and team exactly as written. Add no fact.
Reply with only a JSON list: [{"id": 1, "claim": "..."}]
Claims:
"""
CHECK_PROMPT = """For each item, judge the claim using only the sentence (taken from an article about
the subject, under the given section heading).
"supported": the sentence states what the claim says. "contradicted": the sentence says otherwise.
"neither": the sentence does not settle it.
"not_nfl": the claim is not about the subject's NFL (or 1960s AFL) career, for example college,
high school, personal life, another sport or another football league. This overrides the others.
Check who did what. If the claim credits an action, a first or an award to someone other than the
person the sentence credits, or a "he"/"his" in the claim points to the wrong person, say "neither".
Reply with only a JSON list: [{"id": 1, "verdict": "supported"}]
Items:
"""


# Only NFL career text is used. Anything matching these is left out, even if it also mentions the NFL.
OUTSIDE_SECTION = re.compile(
    r"college|high school|early (life|years)|youth|amateur|personal|legal|later life|death|after football|"
    r"post-?playing|other (sport|work|venture)|baseball|basketball|soccer|track|wrestl|boxing|rugby|olympic|"
    r"canadian|\bCFL\b|USFL|XFL|UFL|arena|europe|world league", re.I)
OUTSIDE = re.compile(
    r"college|collegiate|universit|high school|\bprep\b|NCAA|All-American|All-State|All-Conference|All-Big|"
    r"All-SEC|All-Pac|Heisman|freshman|sophomore|redshirt|walk-on|\b(junior|senior) (season|year)|"
    r"(Senior|Rose|Sugar|Orange|Cotton|Hula|Gator|Fiesta|East[–-]West) Bowl|bowl game|Gray Classic|All-Stars?\b|"
    r"\bCFL\b|Canadian|Grey Cup|BC Lions|Roughriders|Argonauts|Alouettes|Stampeders|Eskimos|Blue Bombers|"
    r"Tiger-Cats|USFL|\bXFL\b|\bUFL\b|Arena|NFL Europe|World League|Michigan Panthers|Stallions|Maulers|Brahmas|"
    r"Renegades|Battlehawks|baseball|basketball|soccer|(?<!field )(?<!field-)\bgoals\b|\btrack\b|wrestl|olympic|"
    r"\bgolf\b|boxing|rugby|lacrosse|\bborn\b|married|\bwife\b|children|\bsons?\b|daughter|arrested|"
    r"charged with|\bdied\b", re.I)
NFL_WORDS = r"NFL|National Football League|American Football League|\bAFL\b|Super Bowl|Pro Bowl|All-Pro|Pro Football"


def nfl_scope(data, section, sentence):
    """True if the sentence is about NFL play or coaching: nothing outside it, and something that says NFL."""
    if OUTSIDE_SECTION.search(section) or OUTSIDE.search(sentence):
        return False
    nicknames = "|".join(sorted({name.split()[-1] for name in data.team_names}))
    teams = "|".join(sorted(map(re.escape, data.team_names)))
    return bool(re.search(NFL_WORDS, f"{section} {sentence}") or re.search(teams, f"{section} {sentence}")
                or re.search(rf"\b[Tt]he ({nicknames})\b", sentence) or re.search(rf"\b({nicknames})\b", section))


def season_names(data, words, season):
    """Swap a franchise's current name for the one it used that season (no 2013 "Commanders")."""
    if not season:
        return words
    valid = {name for name in data.team_names if f"{season} {name} season" in data.titles}
    nicknames = {name.split()[-1] for name in valid}
    for franchise in data.config["franchises"]:
        now, then = franchise["page"], next((n for n in franchise["names"] if n in valid), None)
        if not then or then == now:
            continue
        if now not in valid:
            words = words.replace(now, then)
        nick = now.split()[-1]
        if nick not in nicknames:
            old = "Football Team" if then == "Washington Football Team" else then.split()[-1]
            words = re.sub(rf"\b([Tt]he) {nick}\b", rf"\1 {old}", words)
    return words


def claim_year(words, row):
    """The season a claim is about: its first year, else the year of its source."""
    years = re.findall(r"\b(?:19|20)\d\d\b", words) or re.findall(
        r"\b(?:19|20)\d\d\b", f"{row['section']} {row['sentence' if 'sentence' in row else 'text']}")
    return int(years[0]) if years else None


def renamed_on_page(data, page_id, before, after):
    """True if renaming brought in a team nickname the subject's page also mentions."""
    new = set(re.findall(r"[A-Za-z0-9]+", after)) - set(re.findall(r"[A-Za-z0-9]+", before))
    nicknames = {name.split()[-1] for name in data.team_names} - {"Team"}
    return any(word.lower() in data.pages[page_id]["text"].lower() for word in new & nicknames)


def too_early_for_sacks(words, season):
    return bool(season and season < 1982 and re.search(r"\bsacks?\b", words, re.I))


def ask_gemini(prompt):
    return llm.complete_cached(prompt, "gemini", json_mode=True)["text"]


def parse_list(reply):
    """{id: item} from a model's JSON reply. A reply that cannot be read gives nothing."""
    try:
        data = json.loads(re.sub(r"^```\w*|```$", "", reply.strip(), flags=re.M))
    except ValueError:
        return {}
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return {int(row["id"]): row for row in data
            if isinstance(row, dict) and str(row.get("id", "")).isdigit()}


def in_batches(data, ask, prompt, items):
    out = {}
    for start in range(0, len(items), BATCH):
        data.calls += 1
        out.update(parse_list(ask(prompt + json.dumps(items[start:start + BATCH], ensure_ascii=False))))
    return out


def candidates(data, split):
    """One sentence with a checkable fact per player page, taken from each fame x era cell in turn."""
    rng = random.Random(f"{SEED}-text-{split}")
    cells = {}
    for page_id in data.players(split):
        name = last_name(data.pages[page_id]["title"])
        found = [(section, s) for section, s in data.sentences(page_id)
                 if 8 <= len(s.split()) <= 50 and FACT.search(s) and CHECKABLE.search(s)
                 and (name in s or re.search(r"\b[Hh](e|is)\b", s)) and nfl_scope(data, section, s)]
        if found:
            section, sentence = rng.choice(found)
            cells.setdefault(data.cell(page_id), []).append(
                {"page_id": page_id, "section": section, "sentence": sentence, "cell": data.cell(page_id)})
    for offset, cell in enumerate(sorted(cells)):
        rng.shuffle(cells[cell])
        for i, item in enumerate(cells[cell]):  # both labels in every cell
            item["want"] = ("supported", "contradicted")[(i + offset) % 2]
    queue = interleave(cells)
    for number, item in enumerate(queue, 1):
        item["id"] = number
    return queue


def numbers_in(lines):
    """Every number these lines mention, with ranges such as 2004–2006 filled in."""
    text = " ".join(lines).lower().replace(",", "")
    numbers = {int(n) for n in re.findall(r"\d+", text)}
    for first, last in re.findall(r"((?:19|20)\d\d)\s*[–-]\s*((?:19|20)?\d\d)", text):
        first, last = int(first), int(last)
        numbers.update(range(first, (last if last > 99 else first // 100 * 100 + last) + 1))
    for words in (CARDINALS, ORDINALS):
        numbers.update(i for i, word in enumerate(words, 1) if re.search(rf"\b{word}\b", text))
    return numbers


def ordinal_suffix(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def same_case(model, word):
    return word.capitalize() if model[:1].isupper() else word


def replace_value(claim, value, new):
    return re.sub(rf"(?<![\w.,]){re.escape(value)}(?!\w|[.,]\d)", lambda _: new, claim, flags=re.I)


def number_swaps(value, kind):
    """Possible replacements for a number, year or round, each with the number it stands for."""
    if kind == "year" and not re.fullmatch(r"(19|20)\d\d", value):
        part = re.search(r"\b(19|20)\d\d\b", value)  # a date: change its year
        return [(value[:part.start()] + new + value[part.end():], n)
                for new, n in number_swaps(part[0], kind)] if part else []
    part = re.fullmatch(r"(\w[\w,]*)(-[A-Za-z].*| [A-Za-z].*)", value)
    if kind == "number" and part:  # "three-time", "75-yard": change the number, keep the rest
        return [(new + part[2], n) for new, n in number_swaps(part[1], kind)]
    if kind == "year":
        return [(str(y), y) for y in range(int(value) - 8, int(value) + 9) if y != int(value) and 1920 <= y <= 2026]
    if kind == "round":
        match = re.search(r"\b(" + "|".join(ORDINALS[:7]) + r"|[1-7](?:st|nd|rd|th))\b", value, re.I)
        if not match:
            return []
        old = match[1].lower()
        spelled = old in ORDINALS
        now = ORDINALS.index(old) + 1 if spelled else int(old[0])
        return [(value[:match.start()] + (same_case(match[1], ORDINALS[n - 1]) if spelled else ordinal_suffix(n))
                 + value[match.end():], n) for n in range(1, 8) if n != now]
    for words in (CARDINALS, ORDINALS):
        if value.lower() in words:
            now = words.index(value.lower())
            return [(same_case(value, words[i]), i + 1) for i in range(len(words)) if 0 < abs(i - now) <= 4]
    if re.fullmatch(r"\d+(st|nd|rd|th)", value):
        now = int(value[:-2])
        return [(ordinal_suffix(n), n) for n in range(max(1, now - 6), now + 7) if n != now]
    if re.fullmatch(r"\d{1,3}(,\d{3})*|\d+", value):
        now = int(value.replace(",", ""))
        steps = ([max(1, round(now * share)) for share in (0.05, 0.08, 0.11, 0.14, 0.18, 0.23)] if now >= 30
                 else range(1, 7))
        return [(f"{n:,}" if "," in value else str(n), n)
                for n in (now + sign * step for step in steps for sign in (-1, 1)) if n > 0]
    return []


def team_swaps(data, claim, value):
    """Other NFL teams, written the same way: a full name, or a nickname that follows "the"."""
    franchises = data.config["franchises"]
    for franchise in franchises:
        others = [f["page"] for f in franchises if f is not franchise]
        if value in franchise["names"]:
            return [(page, page.split()[-1]) for page in others]
        if value in {name.split()[-1] for name in franchise["names"]} and re.search(rf"\bthe {value}\b", claim, re.I):
            return [(page.split()[-1], page.split()[-1]) for page in others]
    return []


def player_swaps(data, page_id, split, value):
    """Players of the same split, position and era to put in place of another player's name."""
    others = [i for i in data.names.get(normalize_title(value), []) if i != page_id]
    if not others:
        return []
    like = data.pages[others[0]]
    return [(display_name(data.pages[i]["title"]), last_name(data.pages[i]["title"])) for i in data.players(split)
            if i not in (page_id, others[0]) and data.pages[i]["position"] == like["position"]
            and data.pages[i]["era"] == like["era"]]


def mutate(data, item, split, claim, value, kind, rng):
    """(new value, mutation type) that nothing on the subject's page supports, or None."""
    text = data.pages[item["page_id"]]["text"]
    if re.fullmatch(r"(19|20)\d\d", value):
        kind = "year"  # a year tagged "number" would otherwise move by hundreds
    if kind in ("team", "name"):
        options = (team_swaps(data, claim, value) if kind == "team"
                   else player_swaps(data, item["page_id"], split, value))
        rng.shuffle(options)
        new = next((new for new, key in options if key.lower() not in text.lower()), None)
        return (new, "team" if kind == "team" else "player") if new else None
    options = number_swaps(value, kind)
    rng.shuffle(options)
    if kind == "year" and options:  # near years first: harder to guess
        old = int(re.search(r"\b(19|20)\d\d\b", value)[0])
        options.sort(key=lambda option: abs(option[1] - old) > 3)
    sentences = [s for line in text.split("\n") for s in split_sentences(line)]
    words = set(re.findall(r"[a-z]{6,}", claim.lower())) - set(data.pages[item["page_id"]]["title"].lower().split())
    topics = words | {t for t in TOPICS if t in claim.lower()}
    related = [s for s in sentences if any(t in s.lower() for t in topics)] or sentences
    taken = numbers_in(related)
    new = next((new for new, number in options if number not in taken), None)
    return (new, kind) if new else None


def process(data, split, items, ask=ask_gemini):
    """Run candidates through write, mutate, reword and check. Returns (claims, rejects)."""
    rng = random.Random(f"{SEED}-mutate-{split}-{items[0]['id']}")
    claims, rejects = [], []

    def reject(item, reason, claim=None, **detail):
        rejects.append({**item, "reason": reason, "claim": claim, **detail})

    def copies(item, claim):
        """The original value is put back before comparing, so both labels face the same check."""
        return any(shares_run(c, item["sentence"]) or c.lower().rstrip(".") in item["sentence"].lower()
                   for c in (claim, replace_value(claim, item["value"], item["original"])))

    def subject(item):
        return display_name(data.pages[item["page_id"]]["title"])

    written = in_batches(data, ask, WRITE_PROMPT, [
        {"id": i["id"], "subject": subject(i), "section": i["section"], "sentence": i["sentence"]} for i in items])
    kept = []
    for item in items:
        row = written.get(item["id"]) or {}
        claim, value, kind = (str(row.get(k) or "").strip() for k in ("claim", "value", "kind"))
        if not claim:
            reject(item, "no claim")
        elif not (value and has_value(item["sentence"], value) and has_value(claim, value)
                  and subject(item).lower() in claim.lower()):
            reject(item, "value or subject missing", claim)
        else:
            # Mutate every candidate, so that being mutable says nothing about the label.
            swap = mutate(data, item, split, claim, value, kind.lower(), rng)
            if not swap:
                reject(item, "no safe mutation", claim, value=value, kind=kind)
                continue
            mutation, final = "none", value
            if item["want"] == "contradicted":
                final, mutation = swap
                claim = replace_value(claim, value, final)
            kept.append({**item, "draft": claim, "value": final, "original": value, "mutation": mutation})

    def reword(prompt, drafts):
        replies = in_batches(data, ask, prompt, [{"id": i, "claim": c} for i, c in drafts])
        return {i: str(row.get("claim") or "").strip() for i, row in replies.items()}

    reworded = reword(REWORD_PROMPT, [(i["id"], i["draft"]) for i in kept])
    again = [(i["id"], reworded[i["id"]]) for i in kept if reworded.get(i["id"]) and copies(i, reworded[i["id"]])]
    reworded.update(reword(AGAIN_PROMPT, again))  # one more try, still without seeing the label
    checked = []
    for item in kept:
        written_claim = reworded.get(item["id"], "")
        year = claim_year(written_claim, item)
        claim = season_names(data, written_claim, year)
        item = {**item, "value": season_names(data, item["value"], year),
                "original": season_names(data, item["original"], year)}
        named = data.named_players(claim)
        if too_early_for_sacks(claim, year):
            reject(item, "sacks before 1982", claim)
        elif item["mutation"] == "team" and renamed_on_page(data, item["page_id"], written_claim, claim):
            reject(item, "no safe mutation", claim)
        elif not (claim and has_value(claim, item["value"]) and subject(item).lower() in claim.lower()):
            reject(item, "reword lost the value or subject", claim)
        elif copies(item, claim):
            reject(item, "reword copies the sentence", claim)
        elif any(data.splits[i] != split for i in named):
            reject(item, "names a player from another split", claim)
        else:
            checked.append({**item, "final": claim, "named": named})

    verdicts = in_batches(data, ask, CHECK_PROMPT, [
        {"id": i["id"], "subject": subject(i), "section": i["section"], "sentence": i["sentence"],
         "claim": i["final"]} for i in checked])
    for item in checked:
        verdict = str((verdicts.get(item["id"]) or {}).get("verdict") or "").lower()
        if verdict != item["want"]:
            reject(item, f"checker said {verdict or 'nothing'}", item["final"])
            continue
        page_ids = [item["page_id"], *sorted(item["named"] - {item["page_id"]})]
        years = re.findall(r"\b(?:19|20)\d\d\b", item["final"])
        claim = data.claim(item["final"], item["want"], "text", split, item["mutation"],
                           [data.sentence_ref(item["page_id"], item["section"], item["sentence"])], page_ids,
                           int(years[0]) if years else None)
        data.notes[claim["claim_id"]] = {"value": item["value"], "original": item["original"],
                                         "draft": item["draft"]}
        claims.append(claim)
    return claims, rejects


def audit(data, claims):
    """Already checked claims that still pass the code rules, with team names fixed to their season."""
    kept = []
    for claim in claims:
        row = data.evidence[claim["gold_evidence"][0]["sha256"]]
        year = claim["claim_season"] or claim_year(claim["text"], row)
        words = season_names(data, claim["text"], year)
        if (not nfl_scope(data, row["section"], row["text"]) or OUTSIDE.search(words)
                or too_early_for_sacks(words, year)):
            continue
        if words != claim["text"]:
            if shares_run(words, row["text"]) or (
                    claim["mutation_type"] == "team"
                    and renamed_on_page(data, claim["page_ids"][0], claim["text"], words)):
                continue
            claim = {**claim, "claim_id": "c" + sha(f"text|{words}")[:12], "text": words}
        kept.append(claim)
    print(f"kept {len(kept)} of {len(claims)} text claims, "
          f"{len({c['claim_id'] for c in kept} - {c['claim_id'] for c in claims})} renamed", flush=True)
    return kept


def build(data, split, count, keep=(), ask=ask_gemini, block=50):
    """Up to count text claims for one split, half supported. Kept claims stay; only the gap is filled."""
    half, kept = count // 2, audit(data, list(keep)) if keep else []
    used = {c["page_ids"][0] for c in kept}
    queue = [item for item in candidates(data, split) if item["page_id"] not in used]
    have, pool, start = Counter(c["label"] for c in kept), [], 0
    while start < len(queue):
        made = have + Counter(c["label"] for c in pool)
        short = [label for label in ("supported", "contradicted") if made[label] < half]
        if not short:
            break
        part = queue[start:start + min(block, max(10, 2 * sum(half - made[label] for label in short)))]
        start += len(part)
        for number, item in enumerate(part):
            item["want"] = short[number % len(short)]
        claims, rejects = process(data, split, part, ask)
        pool += claims
        reasons = {r["id"]: r["reason"] for r in rejects}
        data.text_log += [(i["want"], reasons.get(i["id"])) for i in part]
        print(f"text {split}: {start} tried, {dict(have + Counter(c['label'] for c in pool))}, "
              f"{data.calls} calls", flush=True)
    out = list(kept)
    for label in ("supported", "contradicted"):
        cells = {}
        for claim in pool:
            if claim["label"] == label:
                cells.setdefault((claim["fame_tier"], claim["era"]), []).append(claim)
        out += interleave(cells)[:half - have[label]]
    return out
