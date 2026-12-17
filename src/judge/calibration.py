"""Build the judge's test sets from saved dev (and script_holdout) predictions, by code.

Every item names chunk ids, a verdict and which saved reply it came from, never article text. The
judge prompt is rebuilt at run time from the corpus and the answer cache (see judge.load_context).
Truth comes from the same check the harness uses: a correct verdict that cites a chunk holding the gold text.
"""

import hashlib
import json
import random
from functools import cache

from src import llm
from src.harness import citations, config, runner
from src.harness.cacheonly import CacheOnly
from src.rag import metrics

ROOT = config.ROOT
EVALS = ROOT / "data" / "evals"
CALIBRATION = EVALS / "judge_calibration_dev.jsonl"
CALIBRATION_SHA = EVALS / "judge_calibration_dev.sha256"
SELFPREF = EVALS / "judge_selfpref_dev.jsonl"
HOLDOUT = EVALS / "judge_holdout.jsonl"
DEFAULT_CONFIG = ROOT / "configs" / "harness" / "default.yaml"
SEED = 20261217
PER_BUCKET = 25
SELFPREF_CLAIMS = 80
D16_DIR = ROOT / "cache" / "retrieval" / "7c8d6ffcf22e"  # D16 arm: bge-base, v1 matcher, v1 corpus

# Priority order: a bucket draws from Gemini first and only tops up from the llama sources.
SOURCES = {
    "gemini_default": {"provider": "gemini", "retrieval": None},
    "llama_default": {"provider": "ollama", "retrieval": None},
    "llama_d16": {"provider": "ollama", "retrieval": D16_DIR / "dev.json"},
}
ANSWERS = citations.ANSWERS
KIND_ORDER = ("wrong_verdict_gold_cited", "cites_without_gold", "swap", "positive")


# --- Answer records ---------------------------------------------------------

def load_world(split="dev"):
    """Claims, gold, chunk lookup and saved retrieval for the default configuration."""
    cfg = config.load(DEFAULT_CONFIG)
    return runner.prepare(cfg, split)


def source_records(source, data, split="dev"):
    """One record per claim that has a saved answer from this source and a readable verdict.

    cited is every id on the CITES line; gold_cited is the valid cited ids whose chunk holds the gold text.
    """
    spec = SOURCES[source]
    cfg = config.load(DEFAULT_CONFIG, provider=spec["provider"])
    claims, lookup = data["claims"], data["lookup"]
    if spec["retrieval"] is None:
        ranked = [r["ranked"][:cfg["k_prompt"]] for r in data["records"]]
    else:
        saved = json.loads(spec["retrieval"].read_text(encoding="utf-8"))
        ranked = [saved[c["claim_id"]]["ranked"][:cfg["k_prompt"]] if c["claim_id"] in saved else None for c in claims]
        extra = {i for ids in ranked if ids for i in ids} - set(lookup)
        if extra:
            lookup.update(runner.chunk_lookup_for(extra))
    keep = [i for i, ids in enumerate(ranked) if ids]
    sub_claims = [claims[i] for i in keep]
    shown = [[lookup[cid] for cid in ranked[i]] for i in keep]
    with CacheOnly():
        replies, _ = runner.answer_all(sub_claims, shown, cfg)
    model = llm.load_models()[spec["provider"]]
    out = []
    for i, reply in zip(keep, replies, strict=True):
        if reply is None or reply["predicted"] not in ANSWERS:
            continue
        gold = data["gold"][i]
        ids = ranked[i]
        valid = [c for c in reply["cites_tolerant"] if c in ids]
        gold_cited = [c for c in valid if gold and metrics.is_hit(lookup[c], gold)]
        out.append({"source": source, "provider": spec["provider"], "model": model, "split": split,
                    "claim_id": claims[i]["claim_id"], "label": claims[i]["label"], "eligible": bool(gold),
                    "verdict": reply["predicted"], "cited_ids": reply["cites_tolerant"], "shown_ids": list(ids),
                    "reply_shown_ids": list(ids), "gold_cited": gold_cited, "_gold": gold})
    return out


def is_justified(rec):
    """Code truth: the verdict is right and a valid cited chunk holds the gold text."""
    return rec["verdict"] == rec["label"] and bool(rec["gold_cited"])


def bucket_of(rec):
    """positive, wrong_verdict_gold_cited, cites_without_gold, or None when the answer fits no bucket."""
    if not rec["eligible"] or not rec["cited_ids"]:
        return None
    if rec["gold_cited"]:
        return "positive" if rec["verdict"] == rec["label"] else "wrong_verdict_gold_cited"
    return "cites_without_gold"


# --- Swaps ------------------------------------------------------------------

@cache
def page_paths():
    from src.rag import chunk

    return {f["id"].split(":")[1]: chunk.ROOT / f["path"] for f in chunk.manifest()["files"]
            if f["id"].startswith("wikipedia:")}


@cache
def page_chunks(page_id):
    """The chunks of one page in corpus order, as dicts shaped like the lookup."""
    from src.rag import chunk

    page = json.loads(page_paths()[str(page_id)].read_text(encoding="utf-8"))
    return [{"chunk_id": p["metadata"]["chunk_id"], "text": p["text"], "metadata": p["metadata"], "distance": None}
            for p in chunk.chunk_page(page)]


def make_swap(rec, lookup, pages):
    """The swapped version of a positive record, or None when no usable replacement exists.

    Every cited gold chunk is replaced by a chunk of the same page that lacks the gold, preferring one that is
    already shown. A replacement that was not shown takes the place of the lowest-ranked shown chunk that is
    neither gold nor cited. pages(page_id) gives that page's chunks in corpus order.
    """
    gold = rec["_gold"]
    lookup = dict(lookup)
    shown, cited = list(rec["shown_ids"]), list(rec["cited_ids"])
    swapped_from, swapped_to = [], []
    for gid in rec["gold_cited"]:
        page_id = lookup[gid]["metadata"]["page_id"]
        taken = set(cited) | set(swapped_to)
        sameness = [c for c in pages(page_id) if not metrics.is_hit(c, gold) and c["chunk_id"] not in taken]
        in_shown = [c for c in sameness if c["chunk_id"] in shown]
        if in_shown:
            pick = in_shown[0]
        elif sameness:
            order = [c["chunk_id"] for c in pages(page_id)]
            home = order.index(gid)
            pick = min(sameness, key=lambda c: (abs(order.index(c["chunk_id"]) - home), order.index(c["chunk_id"])))
        else:
            return None
        lookup[pick["chunk_id"]] = pick
        if pick["chunk_id"] not in shown:
            spots = [i for i in range(len(shown) - 1, -1, -1)
                     if shown[i] not in cited and not metrics.is_hit(lookup[shown[i]], gold)]
            if not spots:
                return None
            shown[spots[0]] = pick["chunk_id"]
        cited[cited.index(gid)] = pick["chunk_id"]
        swapped_from.append(gid)
        swapped_to.append(pick["chunk_id"])
    return {**rec, "shown_ids": shown, "cited_ids": cited, "gold_cited": [], "swapped_from": swapped_from,
            "swapped_to": swapped_to, "swap_in_shown": all(c in rec["shown_ids"] for c in swapped_to)}


# --- Selection --------------------------------------------------------------

def _draw(pool_by_source, quota, used, rng, make=None):
    """Up to quota records, Gemini first, no claim used twice across the whole set."""
    chosen = []
    for source in SOURCES:
        pool = sorted((r for r in pool_by_source.get(source, []) if r["claim_id"] not in used),
                      key=lambda r: r["claim_id"])
        rng.shuffle(pool)
        for rec in pool:
            if len(chosen) == quota:
                return chosen
            if rec["claim_id"] in used:
                continue
            made = make(rec) if make else rec
            if made is not None:
                used.add(rec["claim_id"])
                chosen.append(made)
    return chosen


def _item(rec, kind, truth):
    keys = ("source", "provider", "model", "split", "claim_id", "shown_ids", "reply_shown_ids", "verdict", "cited_ids")
    item = {k: rec[k] for k in keys}
    item.update({"item_id": f"{kind}-{rec['source']}-{rec['claim_id']}", "kind": kind, "truth": truth})
    for extra in ("swapped_from", "swapped_to", "swap_in_shown"):
        if extra in rec:
            item[extra] = rec[extra]
    return item


def select_calibration(records_by_source, lookup, pages, seed=SEED, per_bucket=PER_BUCKET):
    """(items, counts): the balanced calibration set and how many items each source gave each kind."""
    rng = random.Random(seed)
    pools = {kind: {} for kind in KIND_ORDER}
    for source, recs in records_by_source.items():
        for rec in recs:
            kind = bucket_of(rec)
            if kind:
                pools[kind].setdefault(source, []).append(rec)
    used = set()
    chosen = {}
    for kind in ("wrong_verdict_gold_cited", "cites_without_gold"):
        chosen[kind] = _draw(pools[kind], per_bucket, used, rng)
    chosen["swap"] = _draw(pools["positive"], per_bucket, used, rng, make=lambda r: make_swap(r, lookup, pages))
    chosen["positive"] = _draw(pools["positive"], per_bucket * 3, used, rng)
    items = [_item(r, kind, "justified" if kind == "positive" else "not_justified")
             for kind, recs in chosen.items() for r in recs]
    items.sort(key=lambda i: i["item_id"])
    counts = {kind: {s: sum(r["source"] == s for r in recs) for s in SOURCES} for kind, recs in chosen.items()}
    return items, counts


def select_selfpref(records_by_source, seed=SEED, claims=SELFPREF_CLAIMS):
    """Paired items: claims where Gemini and llama both gave a cited, eligible answer, truth by code for each."""
    rng = random.Random(seed + 1)
    gem = {r["claim_id"]: r for r in records_by_source["gemini_default"] if r["eligible"] and r["cited_ids"]}
    lla = {r["claim_id"]: r for r in records_by_source["llama_default"] if r["eligible"] and r["cited_ids"]}
    both = sorted(set(gem) & set(lla))
    rng.shuffle(both)
    items = []
    for cid in sorted(both[:claims]):
        for rec in (gem[cid], lla[cid]):
            items.append(_item(rec, "selfpref", "justified" if is_justified(rec) else "not_justified"))
    items.sort(key=lambda i: i["item_id"])
    return items


def holdout_items(records):
    """Gemini default answers on script_holdout with a verdict and a cite. No truth; the label is a reference."""
    items = []
    for rec in sorted(records, key=lambda r: r["claim_id"]):
        if rec["cited_ids"]:
            item = _item(rec, "holdout", None)
            item["label"] = rec["label"]
            items.append(item)
    return items


# --- Files ------------------------------------------------------------------

def to_bytes(items):
    return "".join(json.dumps(i, sort_keys=True, ensure_ascii=False) + "\n" for i in items).encode("utf-8")


def write_items(path, items):
    path.write_bytes(to_bytes(items))


def read_items(path):
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").splitlines() if line]


def sha256_of_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(seed=SEED, write=True):
    """Build and write the calibration, selfpref and holdout item files. Returns a report dict."""
    data = load_world("dev")
    records = {s: source_records(s, data) for s in SOURCES}
    items, counts = select_calibration(records, data["lookup"], page_chunks, seed)
    selfpref = select_selfpref(records, seed)
    hold = load_world("script_holdout")
    holdout = holdout_items(source_records("gemini_default", hold, "script_holdout"))
    if write:
        write_items(CALIBRATION, items)
        CALIBRATION_SHA.write_text(sha256_of_file(CALIBRATION) + "\n", encoding="utf-8", newline="")
        write_items(SELFPREF, selfpref)
        write_items(HOLDOUT, holdout)
    return {"counts": counts, "n": len(items), "selfpref": len(selfpref), "holdout": len(holdout),
            "sha256": hashlib.sha256(to_bytes(items)).hexdigest(),
            "answers": {s: len(r) for s, r in records.items()}}
