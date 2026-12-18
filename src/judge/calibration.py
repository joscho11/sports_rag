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
from src.harness import citations, config, evidence, runner
from src.harness.cacheonly import CacheOnly
from src.rag import metrics

ROOT = config.ROOT
EVALS = ROOT / "data" / "evals"
CALIBRATION = EVALS / "judge_calibration_dev.jsonl"
CALIBRATION_SHA = EVALS / "judge_calibration_dev.sha256"
SELFPREF = EVALS / "judge_selfpref_dev.jsonl"
HOLDOUT = EVALS / "judge_holdout.jsonl"
DEFAULT_CONFIG = ROOT / "configs" / "harness" / "hybrid_page_5b.yaml"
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


def page_chunks(page_id):
    """The chunks of one page in corpus order, as dicts shaped like the lookup."""
    return evidence.page_chunks(page_id)


def make_swap(rec, lookup, pages, holds=None, replace=None):
    """The swapped version of a positive record, or None when no usable replacement exists.

    Every cited gold chunk is replaced by a chunk of the same page that lacks the gold, preferring one that is
    already shown. A replacement that was not shown takes the place of the lowest-ranked shown chunk that is
    neither gold nor cited. pages(page_id) gives that page's chunks in corpus order.

    holds(chunk) says whether a chunk carries the evidence (default: contains the gold text) and replace lists
    the cited chunks to swap out (default: the cited gold chunks). Rule v2 passes its own pair.
    """
    gold = rec["_gold"]
    holds = holds or (lambda chunk: metrics.is_hit(chunk, gold))
    replace = rec["gold_cited"] if replace is None else replace
    lookup = dict(lookup)
    shown, cited = list(rec["shown_ids"]), list(rec["cited_ids"])
    swapped_from, swapped_to = [], []
    for gid in replace:
        page_id = lookup[gid]["metadata"]["page_id"]
        taken = set(cited) | set(swapped_to)
        sameness = [c for c in pages(page_id) if not holds(c) and c["chunk_id"] not in taken]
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
                     if shown[i] not in cited and not holds(lookup[shown[i]])]
            if not spots:
                return None
            shown[spots[0]] = pick["chunk_id"]
        cited[cited.index(gid)] = pick["chunk_id"]
        swapped_from.append(gid)
        swapped_to.append(pick["chunk_id"])
    return {**rec, "shown_ids": shown, "cited_ids": cited, "gold_cited": [], "supporting": [],
            "swapped_from": swapped_from,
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


# --- Calibration v2: labels from evidence rule v2 and balanced answer sources -------------------------

CALIBRATION_V2 = EVALS / "judge_calibration_dev_v2.jsonl"
CALIBRATION_V2_SHA = EVALS / "judge_calibration_dev_v2.sha256"
SELFPREF_V2 = EVALS / "judge_selfpref_dev_v2.jsonl"
SEED_V2 = 20261218
# (positives, wrong verdicts, cites that lack the fact, swaps) wanted from each answer source group
GROUP_PLAN = {"gemini": (38, 2, 0, 35), "ollama": (37, 12, 20, 6)}
NATURAL_CAPS = {"wrong_verdict": 12, "cites_lack_fact": 20}
KIND_ORDER_V2 = ("wrong_verdict", "cites_lack_fact", "swap", "positive")


def _holds_fn(facts, rec_lookup):
    def holds(chunk):
        prev, nxt = evidence.neighbors(chunk, page_chunks)
        return evidence.supports(chunk, facts, prev, nxt)[0]
    return holds


def records_v2(source, data):
    """source_records plus the rule-v2 view: which valid cited chunks state the fact, and the v2 truth."""
    claims = {c["claim_id"]: (c, g) for c, g in zip(data["claims"], data["gold"])}
    out = []
    for rec in source_records(source, data):
        claim, gold = claims[rec["claim_id"]]
        rec["_facts"] = evidence.build_facts(claim, gold) if gold else None
        rec["supporting"] = []
        if rec["_facts"] and rec["eligible"]:
            holds = _holds_fn(rec["_facts"], data["lookup"])
            valid = [c for c in rec["cited_ids"] if c in rec["shown_ids"]]
            rec["supporting"] = [c for c in valid if holds(data["lookup"][c])]
        out.append(rec)
    return out


def is_justified_v2(rec):
    return rec["verdict"] == rec["label"] and bool(rec["supporting"])


def bucket_v2(rec):
    """positive, wrong_verdict, cites_lack_fact, or None when the answer cannot be scored."""
    if not rec["eligible"] or not rec["cited_ids"]:
        return None
    if rec["verdict"] != rec["label"]:
        return "wrong_verdict"
    return "positive" if rec["supporting"] else "cites_lack_fact"


def swap_v2(rec, lookup, pages):
    holds = _holds_fn(rec["_facts"], lookup)
    swapped = make_swap(rec, lookup, pages, holds=holds, replace=rec["supporting"])
    if swapped is None:
        return None
    # after the swap nothing cited may state the fact under rule v2
    if any(holds(lookup[c]) for c in swapped["cited_ids"] if c in lookup):
        return None
    return swapped


def select_calibration_v2(records_by_source, lookup, pages, seed=SEED_V2, plan=GROUP_PLAN):
    """(items, counts): the v2 set. Each answer source group gives its planned number of items per kind.

    A claim is used at most once per source group, so the same claim can appear once with a Gemini answer
    and once with a llama answer but never twice with the same one. Natural negatives come first, then swaps
    of positives fill the group's remaining quota, then positives.
    """
    rng = random.Random(seed)
    pools = {}
    for source, recs in records_by_source.items():
        for rec in recs:
            kind = bucket_v2(rec)
            if kind:
                pools.setdefault((rec["provider"], kind), []).append(rec)
    chosen = {}
    for provider, (n_pos, n_wrong, n_lack, n_swap) in plan.items():
        used = set()
        for kind, want in (("wrong_verdict", n_wrong), ("cites_lack_fact", n_lack)):
            pool = sorted(pools.get((provider, kind), []), key=lambda r: (r["source"], r["claim_id"]))
            rng.shuffle(pool)
            picked = []
            for rec in pool:
                if len(picked) == want:
                    break
                if rec["claim_id"] not in used:
                    used.add(rec["claim_id"])
                    picked.append(rec)
            chosen.setdefault(kind, []).extend(picked)
            # a short pool is topped up with swaps so the group's negative count stays on plan
            n_swap += want - len(picked)
        pool = sorted(pools.get((provider, "positive"), []), key=lambda r: (r["source"], r["claim_id"]))
        rng.shuffle(pool)
        swaps = []
        for rec in pool:
            if len(swaps) == n_swap:
                break
            if rec["claim_id"] in used:
                continue
            made = swap_v2(rec, lookup, pages)
            if made is not None:
                used.add(rec["claim_id"])
                swaps.append(made)
        chosen.setdefault("swap", []).extend(swaps)
        positives = []
        for rec in pool:
            if len(positives) == n_pos:
                break
            if rec["claim_id"] not in used:
                used.add(rec["claim_id"])
                positives.append(rec)
        chosen.setdefault("positive", []).extend(positives)
    items = [_item(r, kind, "justified" if kind == "positive" else "not_justified")
             for kind, recs in chosen.items() for r in recs]
    items.sort(key=lambda i: i["item_id"])
    counts = {kind: {p: sum(r["provider"] == p for r in recs) for p in plan} for kind, recs in chosen.items()}
    return items, counts


def selfpref_v2(records_by_source, claim_ids):
    """The same paired claims as the v1 self-preference file, truth from rule v2."""
    gem = {r["claim_id"]: r for r in records_by_source["gemini_default"]}
    lla = {r["claim_id"]: r for r in records_by_source["llama_default"]}
    items = []
    for cid in sorted(claim_ids):
        for rec in (gem[cid], lla[cid]):
            items.append(_item(rec, "selfpref", "justified" if is_justified_v2(rec) else "not_justified"))
    items.sort(key=lambda i: i["item_id"])
    return items


def rule_effect(records_by_source):
    """How many cited-without-gold answers (and cites) rule v2 now counts as supporting, per source."""
    out = {}
    for source, recs in records_by_source.items():
        rows = [r for r in recs if bucket_of(r) == "cites_without_gold"]
        out[source] = {"answers": len(rows), "answers_supported": sum(bool(r["supporting"]) for r in rows),
                       "cites": sum(len(r["cited_ids"]) for r in rows),
                       "cites_supported": sum(len(r["supporting"]) for r in rows)}
    return out


def build_v2(seed=SEED_V2, write=True):
    """Build the v2 calibration and self-preference files. Returns a report dict."""
    data = load_world("dev")
    records = {s: records_v2(s, data) for s in SOURCES}
    items, counts = select_calibration_v2(records, data["lookup"], page_chunks, seed)
    v1_pairs = sorted({i["claim_id"] for i in read_items(SELFPREF)})
    selfpref = selfpref_v2(records, v1_pairs)
    if write:
        write_items(CALIBRATION_V2, items)
        CALIBRATION_V2_SHA.write_text(sha256_of_file(CALIBRATION_V2) + "\n", encoding="utf-8", newline="")
        write_items(SELFPREF_V2, selfpref)
    by_provider = {p: {t: sum(i["provider"] == p and i["truth"] == t for i in items)
                       for t in ("justified", "not_justified")} for p in ("gemini", "ollama")}
    return {"counts": counts, "n": len(items), "by_provider": by_provider, "selfpref": len(selfpref),
            "sha256": hashlib.sha256(to_bytes(items)).hexdigest(), "rule_effect": rule_effect(records),
            "selfpref_truth": {p: sum(i["provider"] == p and i["truth"] == "justified" for i in selfpref)
                               for p in ("gemini", "ollama")}}
