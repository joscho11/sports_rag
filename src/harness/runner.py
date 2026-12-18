"""Run one frozen configuration on one split and write its metrics, per-claim records and scorecard.

Everything is a wrapper over the Stage 4 and 5 code: saved retrieval records, pipeline.answer_claim,
evals.run.metric_rows and rag.metrics. Heavy libraries are imported inside the functions that need them.
"""

import json
import sys
import time

from src import llm, runs
from src.evals import core, run as closed_book
from src.evals.core import EVALS, LABELS, PRIVATE
from src.harness import citations, config, evidence, scorecard, statarm
from src.harness.cacheonly import CacheMiss, CacheOnly

CLASSIFICATION_KEYS = ["provider", "group", "value", "n", "accuracy", "macro_f1",
                       *(f"recall_{label}" for label in LABELS), *(f"precision_{label}" for label in LABELS)]


class Aborted(SystemExit):
    """The run stopped before writing anything."""


# --- Loading a split --------------------------------------------------------

def load_claims(split):
    """The labelled claims of a split. Variant claims are keyed by their variant_id."""
    config.check_split(split)
    claims = core.read_jsonl(EVALS / f"{split}.jsonl")
    if split in config.VARIANT_SPLITS:
        return [{**c, "claim_id": c["variant_id"]} for c in claims if c["label"] in LABELS]
    return [c for c in claims if c["label"] in LABELS]


def arm_settings(cfg):
    """hybrid.arm_config for this config: the settings whose hash names the saved retrieval folder."""
    from src.rag import hybrid

    return hybrid.arm_config(cfg["retriever"], cfg["embed_model"], matcher=cfg["matcher"])


def saved_path(cfg, split):
    return core.ROOT / "cache" / "retrieval" / runs.config_hash(**arm_settings(cfg)) / f"{split}.json"


def get_records(cfg, split, claims):
    """(records, source): one retrieval record per claim, from the saved file when it covers every claim."""
    path = saved_path(cfg, split)
    if cfg["retrieval_source"] == "saved" and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if all(c["claim_id"] in saved for c in claims):
            return [saved[c["claim_id"]] for c in claims], "saved"
    from src.rag import hybrid, run as rag_run

    retriever = hybrid.load_retriever(cfg["embed_model"], matcher=cfg["matcher"])
    return rag_run.search(retriever, cfg["retriever"], claims, None), "live"


def chunk_lookup_for(chunk_ids):
    """{chunk_id: chunk} for just these ids, chunking only the pages they come from.

    The page id is the part of a chunk id before the first "-".
    """
    from src.rag import chunk

    paths = {f["id"].split(":")[1]: f["path"] for f in chunk.manifest()["files"] if f["id"].startswith("wikipedia:")}
    wanted = {cid for cid in chunk_ids if not citations.is_stat_id(cid)}  # stat rows are not corpus chunks
    found = {}
    for page_id in sorted({cid.split("-", 1)[0] for cid in wanted}, key=int):
        page = json.loads((chunk.ROOT / paths[page_id]).read_text(encoding="utf-8"))
        for piece in chunk.chunk_page(page):
            cid = piece["metadata"]["chunk_id"]
            if cid in wanted:
                found[cid] = {"chunk_id": cid, "text": piece["text"], "metadata": piece["metadata"], "distance": None}
    missing = wanted - set(found)
    if missing:
        raise KeyError(f"{len(missing)} saved chunk ids are not in the live corpus, for example {sorted(missing)[0]}")
    return found


def prepare(cfg, split, claims=None):
    """Everything a scorer needs for a split: claims, retrieval records, ranked chunks, gold and the chunk lookup.

    retrieved[i] is the top k_retrieve chunks for claims[i]; the first k_prompt of them are what the model sees.
    claims limits the work to a subset of the split's claims (the regression gate uses this).
    """
    from src.rag import metrics, run as rag_run

    claims = load_claims(split) if claims is None else claims
    if not claims:
        raise SystemExit(f"No labelled claims in {split}.")
    records, source = get_records(cfg, split, claims)
    ranked = [r["ranked"][:cfg["k_retrieve"]] for r in records]
    lookup = chunk_lookup_for({cid for ids in ranked for cid in ids})
    retrieved = [[lookup[cid] for cid in ids] for ids in ranked]
    sidecar = {r["sha256"]: r for r in core.read_jsonl(PRIVATE / "evidence_text.jsonl")}
    pages = rag_run.load_pages(claims)
    gold = [metrics.gold_texts(c, sidecar, pages)[0] for c in claims]
    return {"claims": claims, "records": records, "retrieved": retrieved, "lookup": lookup, "gold": gold,
            "sidecar": sidecar, "pages": pages, "source": source}


# --- Answers ----------------------------------------------------------------

def answer(claim, retrieved, cfg, store=None):
    """pipeline.answer_claim, plus the strict cite count. A configured model or k_prompt is passed through.

    With the stat tool on, the reply also carries "stat": the routing, the tool result and its passages.
    """
    from src.rag import pipeline

    stat = statarm.lookup(claim, cfg, store or statarm.open_store()) if statarm.enabled(cfg) else None
    found = pipeline.answer_claim(claim, retrieved, cfg["provider"], model=cfg["model"], k=cfg["k_prompt"],
                                  stat_passages=stat["passages"] if stat else ())
    if stat:
        found["stat"] = stat
    return {**found, "cites_tolerant": citations.parse_cites_tolerant(found["reply"])}


def answer_all(claims, retrieved, cfg, store=None):
    """(replies, number of claims with no saved answer). A missing reply is None."""
    if statarm.enabled(cfg):
        store = store or statarm.open_store()
    replies = []
    for claim, chunks in zip(claims, retrieved, strict=True):
        try:
            replies.append(answer(claim, chunks, cfg, store))
        except CacheMiss:
            replies.append(None)
    return replies, sum(r is None for r in replies)


# --- Scoring ----------------------------------------------------------------

def claim_records(data, replies, cfg):
    """Per-claim facts for claims.jsonl and the citation summary. Ids and labels only, no reply text."""
    from src.rag import metrics, run as rag_run

    rows, _ = rag_run.retrieval_rows(data["claims"], data["retrieved"], data["sidecar"], data["pages"])
    out = []
    facts = [evidence.build_facts(c, g) if g else None for c, g in zip(data["claims"], data["gold"], strict=True)]
    for i, (claim, row) in enumerate(zip(data["claims"], rows, strict=True)):
        top5 = [c["chunk_id"] for c in data["retrieved"][i][:cfg["k_prompt"]]]
        found = {"claim_id": claim["claim_id"], "label": claim["label"], "source_type": claim["source_type"],
                 "rank_of_first_hit": row["rank"], "top5": top5, "eligible": bool(data["gold"][i])}
        if replies:
            reply = replies[i]
            cited = reply["cites_tolerant"]
            found |= {"predicted": reply["predicted"], "cited": cited,
                      "n_cites_strict": sum(not citations.is_stat_id(c) for c in reply["cites"]),
                      **citations.score_claim(top5, cited, reply["predicted"], claim["label"], data["gold"][i],
                                              data["lookup"], facts[i])}
            if "stat" in reply:
                found |= citations.score_stat(reply["stat"]["rows"], cited, claim["gold_evidence"])
        out.append(found)
    return out, rows


def classification(provider, claims, replies):
    rows = [{**c, "gold": c["label"], "predicted": r["predicted"]} for c, r in zip(claims, replies, strict=True)]
    found = closed_book.metric_rows(provider, rows)
    return found, rows


def leaderboard_row(cfg, split, found, replies, rows, hash_):
    """The Stage 5 row for this configuration, restaged as 06_harness with a hash that cannot match Stage 5's."""
    from src.rag import run as rag_run

    row = rag_run.leaderboard_row(cfg["provider"], replies[0]["model"], found[0], replies, rows, arm_settings(cfg),
                                  cfg["embed_model"], split, cfg["matcher"])
    return {**row, "stage": config.STAGE, "config_hash": hash_}


# --- Output -----------------------------------------------------------------

def run_dir(out_root, split, hash_):
    return out_root / f"{split}-{hash_}"


def write_outputs(directory, result, records):
    """metrics.json, claims.jsonl and scorecard.md. Overwrites the same run's earlier files."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    (directory / "claims.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    (directory / "scorecard.md").write_text(scorecard.render(result), encoding="utf-8")


def execute(cfg, split, allow_fresh=False, log=True, out_root=None, leaderboard=None):
    """Score one split. Returns the result dict that was written to metrics.json."""
    from src.rag import run as rag_run

    config.check_split(split)
    if cfg["corpus"] != rag_run.corpus_name():
        raise SystemExit(f"config corpus {cfg['corpus']!r} is not the live corpus {rag_run.corpus_name()!r}")
    from src.rag import pipeline

    if (core.ROOT / cfg["prompt"]) != pipeline.PROMPT:
        raise SystemExit(f"prompt {cfg['prompt']} is not the pipeline prompt {pipeline.PROMPT}")
    started = time.perf_counter()
    out_root = out_root or config.OUT
    variant = split in config.VARIANT_SPLITS
    store, stat_parts = None, {}
    if statarm.enabled(cfg) and not variant:
        if not statarm.DB_PATH.exists():
            raise Aborted(f"Aborted: the stat tool is on and {statarm.DB_PATH} does not exist. Nothing written.")
        store = statarm.open_store()
        stat_parts = statarm.hash_parts(cfg, store)
    data = prepare(cfg, split)
    claims = data["claims"]
    guard = CacheOnly(allow_fresh)
    replies, missing = None, 0
    if not variant:
        try:
            with guard:
                replies, missing = answer_all(claims, data["retrieved"], cfg, store)
        except llm.DailyQuotaError as error:
            raise Aborted(f"{error} Finished answers are cached: run again to resume.") from error
        if missing:
            print(f"fresh model calls: {guard.fresh_calls}")
            raise Aborted(f"Aborted: {missing} of {len(claims)} prompts have no saved answer for "
                          f"{cfg['provider']} / {cfg['model'] or 'default model'}. Nothing written. "
                          "Run again with --allow-fresh to make the missing calls.")
    records, retrieval_rows = claim_records(data, replies, cfg)
    result = {"split": split, "n": len(claims), "config": cfg, "arm": None, "provider": cfg["provider"],
              "model": replies[0]["model"] if replies else None, "retrieval_source": data["source"],
              "fresh_calls": guard.fresh_calls, "fresh_tokens": guard.fresh_tokens}
    settings = arm_settings(cfg)
    result["arm"] = settings["arm"]
    row = None
    if replies:
        found, rows = classification(cfg["provider"], claims, replies)
        row_hash = rag_run.leaderboard_row(cfg["provider"], result["model"], found[0], replies, rows, settings,
                                           cfg["embed_model"], split, cfg["matcher"])["config_hash"]
        result["config_hash"] = config.run_hash(cfg, split, stage5=row_hash, **stat_parts)
        row = leaderboard_row(cfg, split, found, replies, rows, result["config_hash"])
        if stat_parts:
            result["stat"] = statarm.summarize(records, replies) | {"as_of": stat_parts["stats_as_of"]}
            row["arm"] = statarm.ARM
            row["tokens_total"] += result["stat"]["router_tokens"]
            log_dir = (out_root.parent if out_root == config.OUT else out_root) / "stat"
            statarm.write_log(log_dir, split, cfg["provider"], claims, replies)
        result["arm"] = row["arm"]
        result["tokens_total"] = row["tokens_total"]
        result["latency_s_mean"] = row["latency_s_mean"]
        if "classification" in cfg["metrics"]:
            table = [dict(zip(CLASSIFICATION_KEYS, line)) for line in found]
            result["classification"] = {"overall": table[0], "rows": table}
        if "citations" in cfg["metrics"]:
            result["citations"] = citations.summarize_groups(records)
    else:
        result["config_hash"] = config.run_hash(
            cfg, split, retrieval_only=True, arm=runs.config_hash(**settings),
            split_file_hash=closed_book.file_hash(EVALS / f"{split}.jsonl"))
    if "retrieval" in cfg["metrics"]:
        result["retrieval"] = [list(line) for line in rag_run.retrieval_metric_rows(retrieval_rows)]
    directory = run_dir(out_root, split, result["config_hash"])
    write_outputs(directory, result, records)
    if row and log:
        runs.log_run(row, path=leaderboard or runs.LEADERBOARD)
    print_summary(result, directory, time.perf_counter() - started)
    return result


def print_summary(result, directory, seconds):
    parts = [f"split {result['split']}  n={result['n']}  arm {result['arm']}  hash {result['config_hash']}"]
    if "classification" in result:
        top = result["classification"]["overall"]
        parts.append(f"macro_f1 {top['macro_f1']:.4f}  accuracy {top['accuracy']:.4f}")
    if "retrieval" in result:
        overall = next(r for r in result["retrieval"] if r[0] == "overall")
        parts.append(f"recall@1 {overall[3]:.4f}  recall@5 {overall[4]:.4f}  recall@20 {overall[5]:.4f}  "
                     f"mrr {overall[6]:.4f}  (eligible {overall[2]})")
    if "citations" in result:
        c = result["citations"]["overall"]
        parts.append(f"citations: valid {c['validity_claim']}  precision {c['precision']}  recall {c['recall']}  "
                     f"right_for_right_reason {c['right_for_right_reason']}  uncited {c['uncited_verdicts']}")
        if "precision_v2" in c:
            parts.append(f"citations v2: precision {c['precision_v2']}  recall {c['recall_v2']}  "
                         f"right_for_right_reason {c['right_for_right_reason_v2']}")
    parts.append(f"fresh model calls: {result['fresh_calls']}  fresh tokens: {result['fresh_tokens']}")
    parts.append(f"wrote {directory}  ({seconds:.1f}s)")
    print("\n".join(parts))
    sys.stdout.flush()


# --- Command line -----------------------------------------------------------

def add_arguments(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True, choices=config.SPLITS)  # no test choice: that split cannot be asked for
    parser.add_argument("--allow-fresh", action="store_true", help="let missing prompts reach the model")
    parser.add_argument("--no-log", action="store_true", help="do not write a leaderboard row")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--out-root", help="write run folders here (and the leaderboard beside them)")


def main(args):
    cfg = config.load(args.config, provider=args.provider, model=args.model)
    out_root = None
    leaderboard = None
    if args.out_root:
        from pathlib import Path

        out_root = Path(args.out_root)
        leaderboard = out_root / "leaderboard.csv"
    execute(cfg, args.split, args.allow_fresh, not args.no_log, out_root, leaderboard)
