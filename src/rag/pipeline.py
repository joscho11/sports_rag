"""Baseline RAG: find chunks for a claim, show the best few to a model, read its verdict and citations.

retrieve() searches the vector store for many claims at once. answer_claim() builds the prompt
from the top PROMPT_K chunks, asks the model (cached, so a rerun costs nothing) and parses the reply.
"""

import re
from functools import cache

from src import llm
from src.evals import run as closed_book

RETRIEVE_K = 20  # chunks fetched per claim (retrieval is scored on all of them)
PROMPT_K = 5  # chunks the model actually sees
PROMPT_VERSION = "rag_v1"
PROMPT = llm.ROOT / "configs" / "prompts" / f"{PROMPT_VERSION}.txt"
STAT_PROMPT = llm.ROOT / "configs" / "prompts" / "rag_v2.txt"  # only for claims with stat rows
PARSER_VERSION = closed_book.PARSER_VERSION  # the verdict is read exactly as in the closed-book baseline


def retrieve(claims, model, collection, k=RETRIEVE_K):
    """Top k chunks for every claim, nearest first: a list (one per claim) of chunk dicts.

    All claims are embedded in one batch. Each chunk is {chunk_id, text, metadata, distance}.
    """
    from src.rag import embed, store  # imported here: they load heavy libraries

    vectors = embed.embed_queries(model, [claim["text"] for claim in claims])
    return store.query(collection, vectors, k)


@cache
def _template(path):
    return path.read_text(encoding="utf-8")


def build_prompt(claim_text, chunks, stat_passages=()):
    """The prompt text: the instructions, each chunk as "[chunk_id] text", then the claim.

    The two placeholders are filled in a single pass, so braces inside article text stay as they are.
    Stat passages go ahead of the chunks and switch to the prompt that ranks them above Wikipedia.
    """
    shown = "\n\n".join(f"[{chunk['chunk_id']}] {chunk['text']}" for chunk in [*stat_passages, *chunks])
    values = {"{chunks}": shown, "{claim}": claim_text}
    return re.sub(r"\{chunks\}|\{claim\}", lambda match: values[match[0]],
                  _template(STAT_PROMPT if stat_passages else PROMPT))


def parse_cites(reply):
    """Chunk ids on the CITES line, in order. An empty list for "none" or a missing line."""
    match = re.search(r"^\W*CITES\W*:(.*)$", reply, re.I | re.M)
    if not match:
        return []
    ids = (part.strip(" \t[]()\"'`*") for part in re.split(r"[,;]", match[1]))
    return list(dict.fromkeys(i for i in ids if i and i.lower() != "none"))


def answer_claim(claim, retrieved, provider, model=None, k=PROMPT_K, stat_passages=()):
    """Ask the model about one claim, showing it the top k retrieved chunks.

    Returns predicted (the verdict, or "unreadable"), cites (ids the model named), cites_valid
    (True when every cited id was among the chunks it was shown; also True when it cited nothing),
    plus the reply text, model name, latency and token counts.
    """
    shown = retrieved[:k]
    reply = llm.complete_cached(build_prompt(claim["text"], shown, stat_passages), provider, model=model)
    cites = parse_cites(reply["text"])
    shown_ids = {chunk["chunk_id"] for chunk in [*stat_passages, *shown]}
    return {"predicted": closed_book.parse_verdict(reply["text"]) or "unreadable",
            "cites": cites, "cites_valid": all(i in shown_ids for i in cites),
            "reply": reply["text"], "model": reply["model"], "latency_s": reply["latency_s"],
            "input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"], "cached": reply["cached"]}
