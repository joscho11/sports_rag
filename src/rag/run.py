"""Command line for the retrieval arms and the RAG run on top of them, on the dev claims only.

    python -m src.rag.run --split dev --retriever <arm> --retrieval-only
    python -m src.rag.run --split dev --retriever <arm> --provider <gemini|ollama>
    python -m src.rag.run --split script_holdout --retriever hybrid_page --matcher names --retrieval-only

Needs the embeddings built first (scripts/embed_corpus.py); the default model also needs its Chroma store.
Model answers and reranker scores are cached, so an interrupted run resumes. Files go to
runs/05_retrieval/artifacts/ and a run with a provider adds one leaderboard row. A non-default
--embed-model, the names matcher, a v2 corpus and a split other than dev each add a suffix to the file
names, so no run overwrites another. The test split cannot be asked for.
"""

import argparse
import json

from src import llm, runs
from src.evals import core, run as closed_book
from src.evals.core import EVALS, LABELS, PRIVATE, ROOT
from src.rag import metrics, pipeline

SPLITS = ["dev", "script_holdout", "script_holdout_v2"]  # test is not an option, so no run can touch it
MATCHERS = ["names", "v1"]

ARTIFACTS = ROOT / "runs" / "04_baseline_rag" / "artifacts"  # notebooks 00 and 04 read Stage 4 results here
OUT = ROOT / "runs" / "05_retrieval" / "artifacts"
STAGE = "05_retrieval"
PAGES = ROOT / "data" / "raw" / "wikipedia" / "pages"
CACHE = ROOT / "cache" / "retrieval"
RETRIEVERS = ["dense", "bm25", "hybrid", "hybrid_page", "hybrid_rerank"]
BASE_CANDIDATES = ["bm25", "hybrid", "hybrid_page"]
PAGE_EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # D16: the default pipeline; its vectors are searched from the shards
MATCHER_ARMS = ("hybrid_page", "hybrid_rerank")  # the only arms whose ranking depends on the page-name matcher
RETRIEVAL_COLUMNS = ["claim_id", "source_type", "gold_kind", "eligible", "rank_of_first_hit",
                     "hit_at_1", "hit_at_5", "hit_at_20", "top5_chunk_ids"]
RETRIEVAL_METRIC_COLUMNS = ["group", "value", "n_eligible", "recall_1", "recall_5", "recall_20", "mrr"]
ARM_METRIC_COLUMNS = ["arm", "embed_model", "base", *RETRIEVAL_METRIC_COLUMNS, "latency_s_mean"]
PREDICTION_COLUMNS = [*closed_book.PREDICTION_COLUMNS, "cites", "cites_valid", "input_tokens"]


# --- Retrieval scoring ------------------------------------------------------

def load_pages(claims):
    """{page_id: page record} for only the pages that table-row evidence points at."""
    ids = {ref["page_id"] for c in claims for ref in c["gold_evidence"] if ref["type"] == "page_row"}
    return {i: json.loads((PAGES / f"{i}.json").read_text(encoding="utf-8")) for i in sorted(ids)}


def retrieval_rows(claims, retrieved, sidecar, pages):
    """Score retrieval for every claim. Returns (rows, number of gold texts that could not be found).

    retrieved[i] is the ranked chunk list for claims[i]. Each row carries the CSV columns plus
    the claim fields used for grouping (label, fame_tier, era) and the claim's rank (None = no hit).
    """
    rows, missing = [], 0
    for claim, chunks in zip(claims, retrieved):
        gold, lost = metrics.gold_texts(claim, sidecar, pages)
        missing += lost
        ok = metrics.eligible(claim, gold)
        rank = metrics.first_hit_rank(chunks, gold) if ok else None
        hits = {f"hit_at_{k}": int(rank is not None and rank <= k) if ok else "" for k in (1, 5, 20)}
        rows.append({"claim_id": claim["claim_id"], "source_type": claim["source_type"],
                     "gold_kind": metrics.gold_kind(claim), "eligible": ok,
                     "rank_of_first_hit": rank if rank else "", **hits,
                     "top5_chunk_ids": ";".join(c["chunk_id"] for c in chunks[:5]),
                     "label": claim["label"], "fame_tier": claim["fame_tier"], "era": claim["era"],
                     "rank": rank})
    return rows, missing


def retrieval_metric_rows(rows):
    """One line per group (overall, source_type, gold_kind, fame_x_era, label), eligible claims only."""
    groups = {"overall": lambda r: "all", "source_type": lambda r: r["source_type"],
              "gold_kind": lambda r: r["gold_kind"], "fame_x_era": lambda r: f"{r['fame_tier']} / {r['era']}",
              "label": lambda r: r["label"]}
    mine = [r for r in rows if r["eligible"]]
    out = []
    for title, key in groups.items():
        for value in sorted({key(r) for r in mine}):
            found = metrics.summary([r["rank"] for r in mine if key(r) == value])
            out.append((title, value, found["n_eligible"], *(round(found[c], 4) for c in RETRIEVAL_METRIC_COLUMNS[3:])))
    return out


def print_retrieval(rows, missing):
    """Counts of what could and could not be scored, then recall and MRR."""
    kinds = [r["gold_kind"] for r in rows]
    unresolved = sum(r["gold_kind"] in ("sentence", "compound", "page_row") and not r["eligible"] for r in rows)
    print(f"retrieval: {len(rows)} claims, {sum(r['eligible'] for r in rows)} eligible; excluded: "
          f"{kinds.count('none')} not_found (no evidence), {kinds.count('stat_only')} stat_only "
          f"(nflverse or schedules only), {unresolved} with gold text missing; "
          f"{missing} gold texts could not be found")
    for title, key in (("overall", None), ("sentence gold", "sentence"), ("compound gold", "compound"),
                       ("page_row gold", "page_row")):
        ranks = [r["rank"] for r in rows if r["eligible"] and key in (None, r["gold_kind"])]
        found = metrics.summary(ranks)
        print(f"  {title}: n={found['n_eligible']} recall@1={found['recall_1']:.3f} "
              f"recall@5={found['recall_5']:.3f} recall@20={found['recall_20']:.3f} mrr={found['mrr']:.3f}")


def corpus_name():
    """"v1" for the first corpus, otherwise the manifest's corpus_name (for example "v2")."""
    from src.rag import chunk

    found = getattr(chunk, "corpus_name", None)
    found = found() if callable(found) else found
    return found or chunk.manifest().get("corpus_name") or "v1"


def corpus_suffix(corpus):
    return "" if corpus in (None, "", "v1") else f"_{corpus}"


def variant_suffix(matcher, corpus):
    """What separates a run's files from the v1-matcher, v1-corpus run: "_names" and "_<corpus>"."""
    return ("_names" if matcher != "v1" else "") + corpus_suffix(corpus)


def file_name(stem, embed_model, split="dev", variant=""):
    from src.rag import embed

    extra = "" if embed_model == embed.MODEL_NAME else f"_{embed.model_slug(embed_model)}"
    return f"{stem}{extra}{variant}{'' if split == 'dev' else '_' + split}.csv"


def save_retrieval_metrics(arm, embed_model, base, rows, latency, split="dev"):
    """Put this arm's groups into the combined metrics file, replacing its earlier lines."""
    path = OUT / ("retrieval_metrics.csv" if split == "dev" else f"retrieval_metrics_{split}.csv")
    kept = [[r[c] for c in ARM_METRIC_COLUMNS] for r in (core.read_csv(path) if path.exists() else [])
            if (r["arm"], r["embed_model"]) != (arm, embed_model)]
    mine = [(arm, embed_model, base, *row, round(latency, 4)) for row in retrieval_metric_rows(rows)]
    core.write_csv(path, ARM_METRIC_COLUMNS, kept + mine)


def pick_base(embed_model, split="dev", matcher="v1", corpus="v1"):
    """The candidate arm with the best saved recall@5, ties broken by MRR."""
    from src.rag import embed

    path = OUT / ("retrieval_metrics.csv" if split == "dev" else f"retrieval_metrics_{split}.csv")
    saved = {(r["arm"], r["embed_model"]): (float(r["recall_5"]), float(r["mrr"]))
             for r in (core.read_csv(path) if path.exists() else []) if r["group"] == "overall"}
    keys = {arm: (arm + variant_suffix(matcher if uses_matcher(arm) else "v1", corpus),
                  embed.MODEL_NAME if arm == "bm25" else embed_model) for arm in BASE_CANDIDATES}
    missing = [arm for arm, key in keys.items() if key not in saved]
    if missing:
        raise SystemExit(f"--rerank-base auto needs saved metrics for {', '.join(missing)}. Run them with "
                         f"--retrieval-only --embed-model {embed_model} first, or name a --rerank-base.")
    return max(keys, key=lambda arm: saved[keys[arm]])


def page_diagnostics(claims, records):
    """How often the title matcher found a page, and how often one of its pages holds the gold evidence.

    Gold pages are only known for claims with sentence or table row evidence.
    """
    found = [set(r["matched_page_ids"]) for r in records]
    gold = [{ref["page_id"] for ref in c["gold_evidence"] if ref["type"] in ("sentence", "page_row")}
            for c in claims]
    scored = [(pages, wanted) for pages, wanted in zip(found, gold) if wanted]
    detected = [(pages, wanted) for pages, wanted in scored if pages]
    hits = sum(bool(pages & wanted) for pages, wanted in detected)
    return {"claims": len(claims), "detected": sum(map(bool, found)),
            "detection_rate": round(sum(map(bool, found)) / len(claims), 4),
            "multi_page": sum(len(pages) > 1 for pages in found), "evidence_claims": len(scored),
            "evidence_detected": len(detected), "gold_page_detected": hits,
            "gold_page_share": round(hits / len(detected), 4) if detected else ""}


def search(retriever, arm, claims, base):
    """One record per claim, from the claim text alone. Prints progress because reranking takes a while."""
    options = {"base": base} if base else {}
    records = []
    for number, claim in enumerate(claims, start=1):
        records += retriever.run(arm, [claim["text"]], **options)
        if arm == "hybrid_rerank" and (number % 20 == 0 or number == len(claims)):
            print(f"reranked {number}/{len(claims)} claims", flush=True)
    return records


# --- Answering --------------------------------------------------------------

def leaderboard_row(provider, model, overall, replies, rows, arm_config, embed_model, split="dev", matcher="v1"):
    """The one leaderboard row for a finished run. overall is the first line of metric_rows()."""
    config = llm.load_models()
    params = {"temperature": config["temperature"], "seed": config["seed"], "json_mode": False}
    if provider == "ollama":
        params["num_ctx"] = config.get("ollama_num_ctx")

    from src.rag import embed, names

    arm = arm_config["arm"]
    if arm != "bm25" and embed_model != embed.MODEL_NAME:
        arm += "_" + embed_model.split("/")[-1].removesuffix("-en-v1.5")  # keeps bge-small and bge-base rows apart
    corpus = corpus_name()
    arm += corpus_suffix(corpus)
    if matcher != "v1":
        arm += names.ARM_TAG  # the earlier names-matcher rows on this corpus have no tag
    # the matcher joins the hash only when it is not the original one, so every earlier row keeps its hash
    matcher_part = {"matcher": matcher, "corpus": corpus} if matcher != "v1" or corpus != "v1" else {}

    return {
        "stage": STAGE, "arm": arm, "provider": provider, "model": model, "split": split, "n": len(rows),
        "config_hash": runs.config_hash(
            stage=STAGE, retrieval=arm_config, embed_model=embed_model,
            chunk_cfg_hash=arm_config["chunk_cfg_hash"], k_retrieve=pipeline.RETRIEVE_K,
            k_prompt=pipeline.PROMPT_K, prompt_version=pipeline.PROMPT_VERSION,
            prompt_hash=closed_book.file_hash(pipeline.PROMPT), provider=provider, model=model, params=params,
            split=split, split_file_hash=closed_book.file_hash(EVALS / f"{split}.jsonl"),
            parser_version=pipeline.PARSER_VERSION, **matcher_part),
        **closed_book.leaderboard_scores(overall),
        "latency_s_mean": round(sum(r["latency_s"] for r in replies) / len(replies), 3),
        "tokens_total": sum((r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in replies),
    }


def answer_all(claims, retrieved, provider):
    """Ask the model every claim. Returns the replies, or None if the daily quota ran out first."""
    replies = []
    try:
        for claim, chunks in zip(claims, retrieved):
            replies.append(pipeline.answer_claim(claim, chunks, provider))
    except llm.DailyQuotaError as error:
        print(f"{provider}: {error} {len(claims) - len(replies)} of {len(claims)} claims remain. "
              "No leaderboard row for a partial run. Finished answers are cached: run again to resume.")
        return None
    finally:
        print(f"{provider}: {sum(not r['cached'] for r in replies)} fresh model calls (not from cache)")
    return replies


def report(provider, claims, replies, arm_config, embed_model, split="dev", matcher="v1"):
    """Write the prediction and metric files, log the leaderboard row and print the headline numbers."""
    rows = [{**c, "gold": c["label"], "predicted": r["predicted"]} for c, r in zip(claims, replies)]
    model = replies[0]["model"]
    name = f"{arm_config['arm']}_{provider}"
    variant = variant_suffix(matcher if uses_matcher(arm_config["arm"], arm_config) else "v1", corpus_name())
    core.write_csv(OUT / file_name(f"predictions_{name}", embed_model, split, variant), PREDICTION_COLUMNS,
                   [(provider, model, r["claim_id"], r["gold"], r["predicted"], r["source_type"], r["mutation_type"],
                     r["fame_tier"], r["era"], r["claim_season"], a["reply"], ";".join(a["cites"]),
                     a["cites_valid"], a["input_tokens"]) for r, a in zip(rows, replies)])
    found = closed_book.metric_rows(provider, rows)
    core.write_csv(OUT / file_name(f"metrics_{name}", embed_model, split, variant), closed_book.METRIC_COLUMNS, found)
    overall = found[0]
    runs.log_run(leaderboard_row(provider, model, overall, replies, rows, arm_config, embed_model, split, matcher))
    prompt_tokens = [a["input_tokens"] for a in replies if a["input_tokens"] is not None]
    print(f"rag {arm_config['arm']} {provider}: n={len(rows)} macro_f1={overall[5]:.3f} accuracy={overall[4]:.3f} "
          f"recall={dict(zip(LABELS, overall[6:9]))} precision={dict(zip(LABELS, overall[9:]))}")
    print(f"  unreadable={sum(r['predicted'] == 'unreadable' for r in rows)} "
          f"invalid_cites={sum(not a['cites_valid'] for a in replies)} "
          f"no_cites={sum(not a['cites'] for a in replies)} "
          f"max_prompt_tokens={max(prompt_tokens) if prompt_tokens else 'n/a'}")


def save_records(config, claim_ids, records, split):
    """hybrid.save for dev; other splits get their own <split>.json beside it so dev's file is never replaced."""
    if split == "dev":
        from src.rag import hybrid

        return hybrid.save(config, claim_ids, records)
    directory = CACHE / runs.config_hash(**config)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    path = directory / f"{split}.json"
    path.write_text(json.dumps(dict(zip(claim_ids, records, strict=True))), encoding="utf-8")
    return path


def uses_matcher(arm, config=None, base=None):
    """True if the arm's ranking depends on the page-name matcher."""
    if arm == "hybrid_rerank":
        base = base or ((config or {}).get("base") or {}).get("arm", "hybrid_page")
        return base == "hybrid_page"
    return arm == "hybrid_page"


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAG fact-checking and retrieval arms on the dev claims.")
    parser.add_argument("--split", choices=SPLITS, required=True)  # no test choice: that split cannot be asked for
    parser.add_argument("--provider", choices=["gemini", "ollama"])
    parser.add_argument("--retriever", choices=RETRIEVERS, default="hybrid_page")
    parser.add_argument("--retrieval-only", action="store_true", help="score retrieval and ask no model")
    parser.add_argument("--embed-model",
                        help=f"embedding model, default {PAGE_EMBED_MODEL} for hybrid_page "
                             "and the one in src/rag/embed.py otherwise")
    parser.add_argument("--rerank-base", choices=["auto", "dense", *BASE_CANDIDATES], default="auto")
    parser.add_argument("--matcher", choices=MATCHERS, default="v1",
                        help="page-name matcher for hybrid_page; v1 reproduces the earlier dev results")
    args = parser.parse_args(argv)
    if not (args.provider or args.retrieval_only):
        parser.error("--provider is required unless --retrieval-only is given")

    arm, split = args.retriever, args.split
    from src.rag import chunk, embed, hybrid, store  # imported here: these load heavy libraries

    # BM25 uses no embeddings, so it has one set of results whatever --embed-model says.
    chosen = PAGE_EMBED_MODEL if arm == "hybrid_page" else embed.MODEL_NAME
    embed_model = embed.MODEL_NAME if arm == "bm25" else args.embed_model or chosen
    if arm != "bm25" and embed_model == embed.MODEL_NAME:  # only the default model's vectors live in Chroma
        directory = store.vector_dir()
        if not directory.exists():
            raise SystemExit(f"The vector store {directory} does not exist yet. Run scripts/embed_corpus.py first.")
        if store.open_collection(directory).count() == 0:
            raise SystemExit("The vector store is empty. Run scripts/embed_corpus.py first.")
    claims = [c for c in core.read_jsonl(EVALS / f"{split}.jsonl") if c["label"] in LABELS]
    if not claims:
        raise SystemExit(f"No {split} claims found. Build the claim set first.")

    base = None
    matcher = args.matcher
    corpus = corpus_name()
    if arm == "hybrid_rerank":
        base = pick_base(embed_model, split, matcher, corpus) if args.rerank_base == "auto" else args.rerank_base
        print(f"rerank base: {base}")
    if not uses_matcher(arm, base=base):
        matcher = "v1"  # the other arms ignore the matcher, so their files carry no matcher suffix
    variant = variant_suffix(matcher, corpus)
    config = hybrid.arm_config(arm, embed_model, **({"base": base} if base else {}))

    retriever = hybrid.load_retriever(embed_model, matcher=matcher)
    records = search(retriever, arm, claims, base)
    ids = [c["claim_id"] for c in claims]
    save_records(config, ids, records, split)
    lookup = chunk.chunk_lookup(chunk.load_pages())
    retrieved = [[lookup[cid] for cid in r["ranked"][:pipeline.RETRIEVE_K]] for r in records]
    sidecar = {r["sha256"]: r for r in core.read_jsonl(PRIVATE / "evidence_text.jsonl")}
    rows, missing = retrieval_rows(claims, retrieved, sidecar, load_pages(claims))
    print(f"retriever {arm}, embed model {embed_model}, matcher {matcher}, corpus {corpus}, split {split}")
    print_retrieval(rows, missing)
    latency = sum(r["seconds"] for r in records) / len(records)
    print(f"  mean retrieval seconds per claim: {latency:.3f}")
    core.write_csv(OUT / file_name(f"retrieval_{arm}", embed_model, split, variant), RETRIEVAL_COLUMNS,
                   [[r[c] for c in RETRIEVAL_COLUMNS] for r in rows])
    save_retrieval_metrics(arm + variant, embed_model, base or "", rows, latency, split)
    if arm == "hybrid_page":
        found = page_diagnostics(claims, records)
        core.write_csv(OUT / file_name("hybrid_page_diagnostics", embed_model, split, variant), list(found),
                       [list(found.values())])
        print(f"  title matcher: {found}")
    if args.retrieval_only:
        return

    replies = answer_all(claims, retrieved, args.provider)
    if replies:
        report(args.provider, claims, replies, config, embed_model, split, matcher)


if __name__ == "__main__":
    main()
