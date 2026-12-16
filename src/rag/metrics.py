"""Retrieval scoring: did the search bring back the evidence sentence a claim was built from?

A claim's "gold" is the article text it was made from: one sentence (type "sentence") or one
season row of a stat table (type "page_row"). A retrieved chunk is a hit when it comes from the
gold page and contains that text exactly. Claims with no such text (not_found claims, or claims
backed only by the nflverse / schedule tables) cannot be scored for retrieval and are left out.

Plain functions only, so a notebook can import this without loading any model.
"""

import hashlib

TOP = 20  # retrieval is judged on the top 20 chunks per claim


def _sha(text):
    """Same fingerprint as src.evals.core.sha, kept here so this file needs no heavy imports."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def gold_kind(claim):
    """Which kind of evidence a claim has: sentence, compound, page_row, stat_only (nflverse tables) or none.

    A compound claim has a sentence and a stat reference, so a retrieval hit covers only its sentence part.
    """
    kinds = {ref["type"] for ref in claim["gold_evidence"]}
    if {"sentence", "stat"} <= kinds:
        return "compound"
    if "sentence" in kinds:
        return "sentence"
    if "page_row" in kinds:
        return "page_row"
    return "stat_only" if kinds else "none"


def gold_texts(claim, sidecar, pages):
    """Return (gold, missing): the evidence texts to look for, and how many could not be found.

    gold is a list of (page_id, text). sidecar is {sha256: row} from evidence_text.jsonl and
    pages is {page_id: page record}. A "stat" reference (nflverse or schedules) has no article text.
    A sentence or table row whose text cannot be found is skipped and counted in missing.
    """
    gold, missing = [], 0
    for ref in claim["gold_evidence"]:
        if ref["type"] == "sentence":
            row = sidecar.get(ref["sha256"])
            text = row["text"] if row else None
        elif ref["type"] == "page_row":
            page = pages.get(ref["page_id"])
            lines = page["text"].split("\n") if page else []
            text = next((line for line in lines if _sha(line) == ref["sha256"]), None)
        else:
            continue
        if text is None:
            missing += 1
        else:
            gold.append((ref["page_id"], text))
    return gold, missing


def eligible(claim, gold):
    """True if retrieval can be scored for this claim: it has at least one gold text."""
    return bool(gold)


def is_hit(chunk, gold):
    """True if the chunk is from a gold page and contains that page's gold text exactly."""
    return any(chunk["metadata"]["page_id"] == page_id and text in chunk["text"] for page_id, text in gold)


def first_hit_rank(chunks, gold):
    """1-based position of the first hit among the top 20 ranked chunks, or None if there is none."""
    for rank, chunk in enumerate(chunks[:TOP], start=1):
        if is_hit(chunk, gold):
            return rank
    return None


def recall_at_k(ranks, k):
    """Share of claims whose first hit is within the top k. ranks holds one rank (or None) per claim."""
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks):
    """Mean reciprocal rank: 1 for a hit at rank 1, 1/2 at rank 2, and so on, 0 for no hit."""
    return sum(1 / rank if rank else 0.0 for rank in ranks) / len(ranks) if ranks else 0.0


def summary(ranks):
    """The headline retrieval numbers for a group of eligible claims."""
    return {"n_eligible": len(ranks), "recall_1": recall_at_k(ranks, 1), "recall_5": recall_at_k(ranks, 5),
            "recall_20": recall_at_k(ranks, 20), "mrr": mrr(ranks)}


def reachable(chunk_texts, gold_text):
    """True if any chunk of the gold page contains the gold text. Without it, no search could succeed.

    chunk_texts is the texts of every chunk cut from that page.
    """
    return any(gold_text in text for text in chunk_texts)
