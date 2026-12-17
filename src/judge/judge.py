"""Fill the judge prompt, read its reply and run it over a set of items, counting every fresh call."""

import re
from functools import cache

from src import llm
from src.harness import runner
from src.harness.cacheonly import CacheMiss, CacheOnly
from src.judge import calibration
from src.rag import pipeline

ROOT = calibration.ROOT
PROMPT = ROOT / "configs" / "prompts" / "judge_v1.txt"
REASON_CAP = 240
JUDGMENT = re.compile(r"JUDG(?:E)?MENT\W*:?\s*\W*(not[\s_-]*justified|unjustified|justified|unclear)", re.I)
REASON = re.compile(r"^\W*REASON\W*:\s*(.*)$", re.I | re.M)
PLACEHOLDERS = re.compile(r"\{(?:passages|claim|verdict|cites|reason)\}")


def parse_judgment(text):
    """justified, not_justified, unclear, or None when no judgment line can be read.

    Tolerates case, markdown asterisks, hyphens or spaces in not_justified, and the first match wins.
    """
    match = JUDGMENT.search(text or "")
    if not match:
        # llama3.2:3b drops the "JUDGMENT:" prefix and opens with the bare label
        first = ((text or "").strip().splitlines() or [""])[0]
        bare = re.fullmatch(r"\W*(not[\s_-]*justified|unjustified|justified|unclear)\W*", first, re.I)
        if not bare:
            return None
        word = re.sub(r"[\s-]+", "_", bare[1].lower())
        return "not_justified" if word in ("not_justified", "unjustified") else word
    if re.match(r"[ \t]*\|", text[match.end():]):  # the prompt's own "a | b | c" line echoed back
        return None
    word = re.sub(r"[\s-]+", "_", match[1].lower())
    return "not_justified" if word in ("not_justified", "unjustified") else word


def judge_reason(text):
    """The judge's REASON line, capped for review files. Empty when there is none."""
    match = REASON.search(text or "")
    return match[1].strip()[:REASON_CAP] if match else ""


def reply_reason(text):
    """The fact-checker's reason from its saved reply, in full, or a placeholder when the line is missing."""
    match = REASON.search(text or "")
    return match[1].strip() if match and match[1].strip() else "(no reason given)"


@cache
def _template(path):
    return path.read_text(encoding="utf-8")


def build_prompt(item, lookup, reason, prompt_file=PROMPT, claim_text=""):
    """The judge prompt: the five shown chunks, the claim, the verdict, the cited ids and the reason.

    Placeholders are filled in one pass so braces inside article text stay as written. The claim text
    is not stored in an item, so the caller passes it.
    """
    passages = "\n\n".join(f"[{i}] {lookup[i]['text']}" for i in item["shown_ids"])
    values = {"{passages}": passages, "{claim}": claim_text, "{verdict}": item["verdict"],
              "{cites}": ", ".join(item["cited_ids"]) or "none", "{reason}": reason}
    return PLACEHOLDERS.sub(lambda m: values[m[0]], _template(prompt_file))


def load_context(items):
    """(claims, lookup, reasons) for these items: claim text by id, chunk text by id, fact-checker reason by item.

    Chunk text is built only for the ids the items need. Reasons come from the answer cache, rebuilt from
    the original five shown chunks, and no model is called.
    """
    claims, lookup, reasons = {}, {}, {}
    for split in sorted({i["split"] for i in items}):
        for claim in runner.load_claims(split):
            claims[(split, claim["claim_id"])] = claim
    ids = {c for i in items for c in (*i["shown_ids"], *i["reply_shown_ids"])}
    lookup.update(runner.chunk_lookup_for(ids))
    with CacheOnly():
        for item in items:
            claim = claims[(item["split"], item["claim_id"])]
            shown = [lookup[c] for c in item["reply_shown_ids"]]
            try:
                reply = llm.complete_cached(pipeline.build_prompt(claim["text"], shown), item["provider"],
                                            model=item["model"])
            except CacheMiss as error:
                raise SystemExit(f"saved answer missing for {item['item_id']}: {error}") from error
            reasons[item["item_id"]] = reply_reason(reply["text"])
    return claims, lookup, reasons


def judge_items(items, provider, model, prompt_file=PROMPT, cache_only=False, context=None, on_result=None):
    """Judge every item. Returns {"results": [...], "fresh_calls": n, "fresh_tokens": n, "cached": n, "missing": n}.

    cache_only counts what is already saved and makes no call; an item with no saved judgment gets
    judgment None and is counted in missing. A DailyQuotaError propagates after on_result has seen
    every finished item, so the caller can save progress and resume by running again.
    """
    claims, lookup, reasons = context or load_context(items)
    out = {"results": [], "fresh_calls": 0, "fresh_tokens": 0, "cached": 0, "missing": 0}
    guard = CacheOnly() if cache_only else None
    for item in items:
        text = claims[(item["split"], item["claim_id"])]["text"]
        prompt = build_prompt(item, lookup, reasons[item["item_id"]], prompt_file, text)
        row = {"item_id": item["item_id"], "judgment": None, "judge_reason": "", "tokens": 0, "cached": None}
        try:
            if guard:
                with guard:
                    reply = llm.complete_cached(prompt, provider, model=model)
            else:
                reply = llm.complete_cached(prompt, provider, model=model)
        except CacheMiss:
            out["missing"] += 1
        else:
            row |= {"judgment": parse_judgment(reply["text"]), "judge_reason": judge_reason(reply["text"]),
                    "tokens": (reply["input_tokens"] or 0) + (reply["output_tokens"] or 0), "cached": reply["cached"]}
            if reply["cached"]:
                out["cached"] += 1
            else:
                out["fresh_calls"] += 1
                out["fresh_tokens"] += row["tokens"]
        out["results"].append(row)
        if on_result:
            on_result(row)
    return out
