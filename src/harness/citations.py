"""Citation metrics: did the model cite chunks it was shown, and did those chunks hold the evidence?

Plain functions on ids and small dicts, so they can be tested by hand. "Gold" is the list of
(page_id, text) pairs from rag.metrics.gold_texts; a chunk contains the gold when metrics.is_hit says so.
Claims with no gold text (not_found, or nflverse-only stat claims) are not eligible for the gold-based numbers.
"""

import re

from src.harness import evidence
from src.rag import metrics

ANSWERS = ("supported", "contradicted")  # verdicts that should come with a citation
STOPWORDS = {"none", "and", "or"}


def parse_cites_tolerant(reply):
    """Chunk ids on the CITES line, in order, split on commas, semicolons and spaces.

    pipeline.parse_cites splits on commas only, so a reply like "[a] [b]" comes back as one bad id.
    Duplicates are dropped; "none" or a missing line gives [].
    """
    match = re.search(r"^\W*CITES\W*:(.*)$", reply, re.I | re.M)
    if not match:
        return []
    parts = (part.strip(" \t[]()\"'`*.") for part in re.split(r"[,;\s]+", match[1]))
    return list(dict.fromkeys(i for i in parts if i and i.lower() not in STOPWORDS))


def is_stat_id(cite):
    return cite.startswith("stat:")


def matches_gold(row, ref):
    """True when a stat row is the value a gold reference of type "stat" points at, over the same span of games.

    Tables: schedules (a game_id), player_stats_reg (a player season), player_stats_week (a player's week, or
    opponent for the games against one team), connection (passer_id and player_id, season or seasons) and
    team_record (a team season, with through_week when it is partial).
    """
    if ref["type"] != "stat" or row.get("column") != ref["column"]:
        return False
    table = ref["table"]
    if table == "schedules":
        return row.get("game_id") == ref["game_id"]
    if row.get("passer_id") != ref.get("passer_id"):
        return False
    if table == "team_record":
        wanted = (ref["team"], ref["season"], ref.get("through_week"))
        return (row.get("entity_id"), row.get("season"), row.get("through_week")) == wanted
    if row.get("entity_id") != ref["player_id"]:
        return False
    if ref.get("seasons"):
        return row.get("seasons") == ref["seasons"]
    if row.get("season") != ref["season"]:
        return False
    if table == "player_stats_week":
        if ref.get("week"):
            return row.get("week") == ref["week"]
        # one row for the games against a team: a single meeting, or their sum
        single_or_sum = row.get("week") is None or row.get("meetings") == 1
        return row.get("opponent") is not None and row.get("opponent") == ref.get("opponent") and single_or_sum
    whole = row.get("week") is None and row.get("opponent") is None
    return table in ("player_stats_reg", "connection") and whole


def score_stat(rows, cited, refs):
    """Per-claim stat citation fields. rows are the stat rows shown, in passage order; refs the gold evidence."""
    shown = {f"stat:{number}": row for number, row in enumerate(rows, start=1)}
    mine = [i for i in cited if is_stat_id(i)]
    matching = {i for i, row in shown.items() if any(matches_gold(row, ref) for ref in refs)}
    return {"n_stat_shown": len(shown), "n_stat_cites": len(mine),
            "n_invalid_stat_cites": sum(i not in shown for i in mine),
            "n_match_stat_cites": sum(i in matching for i in mine),
            "stat_gold": any(ref["type"] == "stat" for ref in refs), "stat_match_shown": bool(matching)}


def score_claim(shown_ids, cited, verdict, label, gold, lookup, facts=None):
    """Per-claim facts that the summary counts. shown_ids are the chunks in the prompt, cited the ids named.

    With facts (evidence.build_facts) the rule-v2 fields are added beside the gold-text ones: a cited chunk
    "supports" when it states the claim's fact in any wording.
    """
    shown = set(shown_ids)
    uncited = verdict in ANSWERS and not cited  # taken before stat ids are dropped: citing a stat row is citing
    n_all = len(cited)
    cited = [i for i in cited if not is_stat_id(i)]
    valid = [i for i in cited if i in shown]
    eligible = bool(gold)
    hits = [i for i in valid if i in lookup and metrics.is_hit(lookup[i], gold)] if eligible else []
    found = {
        "n_cites": len(cited), "n_valid_cites": len(valid), "cites_valid": len(valid) == len(cited),
        "eligible": eligible, "n_hit_cites": len(hits), "cites_gold": bool(hits),
        "gold_shown": eligible and any(i in lookup and metrics.is_hit(lookup[i], gold) for i in shown_ids),
        "correct": verdict == label,
        "uncited_verdict": uncited,
    }
    if n_all and not cited:
        found["stat_only"] = True
    if facts is not None and eligible:
        support = evidence.supporting_ids(facts, [i for i in valid if i in lookup], lookup)
        shown_support = evidence.supporting_ids(facts, [i for i in shown_ids if i in lookup], lookup)
        found |= {"n_support_cites": len(support), "cites_support": bool(support),
                  "support_shown": bool(shown_support)}
    return found


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def summarize(records):
    """The citation numbers for a list of per-claim records (score_claim output plus n_cites_strict).

    precision is micro over cited chunks of eligible claims, and an invalid cited id counts as a miss.
    recall is over eligible claims whose gold was shown. right_for_right_reason is a correct verdict
    that also cites a gold chunk, over eligible claims, next to plain accuracy on the same claims.
    The *_v2 numbers count a cited chunk when it states the fact under evidence rule v2, so they are never
    below the gold-text numbers.
    """
    eligible = [r for r in records if r["eligible"]]
    shown_gold = [r for r in eligible if r["gold_shown"]]
    citing = [r for r in records if r["n_cites"]]
    cites = sum(r["n_cites"] for r in records)
    cited_by_eligible = sum(r["n_cites"] for r in eligible)
    uncited = sum(r["uncited_verdict"] for r in records)
    found = {
        "n_claims": len(records),
        "n_cites": cites,
        "n_cites_strict": sum(r.get("n_cites_strict", 0) for r in records),
        "claims_citing": len(citing),
        "claims_citing_strict": sum(bool(r.get("n_cites_strict")) for r in records),
        "validity_claim": _share(sum(r["cites_valid"] for r in records), len(records)),
        "validity_claim_citing": _share(sum(r["cites_valid"] for r in citing), len(citing)),
        "validity_cite": _share(sum(r["n_valid_cites"] for r in records), cites),
        "n_eligible": len(eligible),
        "n_cites_eligible": cited_by_eligible,
        "precision": _share(sum(r["n_hit_cites"] for r in eligible), cited_by_eligible),
        "n_gold_shown": len(shown_gold),
        "recall": _share(sum(r["cites_gold"] for r in shown_gold), len(shown_gold)),
        "right_for_right_reason": _share(sum(r["correct"] and r["cites_gold"] for r in eligible), len(eligible)),
        "accuracy_eligible": _share(sum(r["correct"] for r in eligible), len(eligible)),
        "accuracy_all": _share(sum(r["correct"] for r in records), len(records)),
        "uncited_verdicts": uncited,
        "uncited_verdict_share": _share(uncited, len(records)),
        "cited_nothing_share": _share(sum(not r["n_cites"] and not r.get("stat_only") for r in records), len(records)),
    }
    if eligible and "n_support_cites" in eligible[0]:
        shown_support = [r for r in eligible if r["support_shown"]]
        found |= {
            "precision_v2": _share(sum(r["n_support_cites"] for r in eligible), cited_by_eligible),
            "n_support_shown": len(shown_support),
            "recall_v2": _share(sum(r["cites_support"] for r in shown_support), len(shown_support)),
            "right_for_right_reason_v2": _share(sum(r["correct"] and r["cites_support"] for r in eligible),
                                                len(eligible)),
        }
    return found


def summarize_groups(records):
    """{"overall": summary, "source_type:<name>": summary, ...}."""
    out = {"overall": summarize(records)}
    for source in sorted({r["source_type"] for r in records}):
        out[f"source_type:{source}"] = summarize([r for r in records if r["source_type"] == source])
    return out
