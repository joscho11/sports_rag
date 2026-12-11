"""Command line for the Stage 4 baseline RAG run, on the dev claims only.

    python -m src.rag.run --split dev --provider <gemini|ollama>

Needs the vector store built first (scripts/embed_corpus.py). Model answers are cached, so an
interrupted run resumes. Files go to runs/04_baseline_rag/artifacts/ and one row per provider
goes to the leaderboard.
"""

import argparse
import json

from src import llm, runs
from src.evals import core, run as closed_book
from src.evals.core import EVALS, LABELS, PRIVATE, ROOT
from src.rag import metrics, pipeline

ARTIFACTS = ROOT / "runs" / "04_baseline_rag" / "artifacts"
STAGE = "04_baseline_rag"
PAGES = ROOT / "data" / "raw" / "wikipedia" / "pages"
RETRIEVAL_COLUMNS = ["claim_id", "source_type", "gold_kind", "eligible", "rank_of_first_hit",
                     "hit_at_1", "hit_at_5", "hit_at_20", "top5_chunk_ids"]
RETRIEVAL_METRIC_COLUMNS = ["group", "value", "n_eligible", "recall_1", "recall_5", "recall_20", "mrr"]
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
    unresolved = sum(r["gold_kind"] in ("sentence", "page_row") and not r["eligible"] for r in rows)
    print(f"retrieval: {len(rows)} claims, {sum(r['eligible'] for r in rows)} eligible; excluded: "
          f"{kinds.count('none')} not_found (no evidence), {kinds.count('stat_only')} stat_only "
          f"(nflverse or schedules only), {unresolved} with gold text missing; "
          f"{missing} gold texts could not be found")
    for title, key in (("overall", None), ("sentence gold", "sentence"), ("page_row gold", "page_row")):
        ranks = [r["rank"] for r in rows if r["eligible"] and key in (None, r["gold_kind"])]
        found = metrics.summary(ranks)
        print(f"  {title}: n={found['n_eligible']} recall@1={found['recall_1']:.3f} "
              f"recall@5={found['recall_5']:.3f} recall@20={found['recall_20']:.3f} mrr={found['mrr']:.3f}")


# --- Answering --------------------------------------------------------------

def leaderboard_row(provider, model, overall, replies, rows):
    """The one leaderboard row for a finished run. overall is the first line of metric_rows()."""
    config = llm.load_models()
    params = {"temperature": config["temperature"], "seed": config["seed"], "json_mode": False}
    if provider == "ollama":
        params["num_ctx"] = config.get("ollama_num_ctx")
    from src.rag import chunk, embed  # imported here: embed loads heavy libraries

    return {
        "stage": STAGE, "provider": provider, "model": model, "split": "dev", "n": len(rows),
        "config_hash": runs.config_hash(
            stage=STAGE, chunk_cfg_hash=chunk.chunk_cfg_hash(), embed_model=embed.MODEL_NAME,
            k_retrieve=pipeline.RETRIEVE_K, k_prompt=pipeline.PROMPT_K, prompt_version=pipeline.PROMPT_VERSION,
            prompt_hash=closed_book.file_hash(pipeline.PROMPT), provider=provider, model=model, params=params,
            split="dev", split_file_hash=closed_book.file_hash(EVALS / "dev.jsonl"),
            parser_version=pipeline.PARSER_VERSION),
        "accuracy": round(overall[4], 4), "macro_f1": round(overall[5], 4),
        **{f"recall_{label}": ("" if value == "" else round(value, 4)) for label, value in zip(LABELS, overall[6:])},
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
    return replies


def report(provider, claims, replies):
    """Write the prediction and metric files, log the leaderboard row and print the headline numbers."""
    rows = [{**c, "gold": c["label"], "predicted": r["predicted"]} for c, r in zip(claims, replies)]
    model = replies[0]["model"]
    core.write_csv(ARTIFACTS / f"predictions_{provider}.csv", PREDICTION_COLUMNS,
                   [(provider, model, r["claim_id"], r["gold"], r["predicted"], r["source_type"], r["mutation_type"],
                     r["fame_tier"], r["era"], r["claim_season"], a["reply"], ";".join(a["cites"]),
                     a["cites_valid"], a["input_tokens"]) for r, a in zip(rows, replies)])
    found = closed_book.metric_rows(provider, rows)
    core.write_csv(ARTIFACTS / f"metrics_{provider}.csv", closed_book.METRIC_COLUMNS, found)
    overall = found[0]
    runs.log_run(leaderboard_row(provider, model, overall, replies, rows))
    prompt_tokens = [a["input_tokens"] for a in replies if a["input_tokens"] is not None]
    print(f"rag {provider}: n={len(rows)} macro_f1={overall[5]:.3f} accuracy={overall[4]:.3f} "
          f"recall={dict(zip(LABELS, overall[6:]))}")
    print(f"  unreadable={sum(r['predicted'] == 'unreadable' for r in rows)} "
          f"invalid_cites={sum(not a['cites_valid'] for a in replies)} "
          f"no_cites={sum(not a['cites'] for a in replies)} "
          f"max_prompt_tokens={max(prompt_tokens) if prompt_tokens else 'n/a'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Baseline RAG fact-checking on the dev claims.")
    parser.add_argument("--split", choices=["dev"], required=True)  # dev only: no other split can be asked for
    parser.add_argument("--provider", choices=["gemini", "ollama"], required=True)
    args = parser.parse_args(argv)

    from src.rag import embed, store  # imported here: they load heavy libraries

    directory = store.vector_dir()
    if not directory.exists():
        raise SystemExit(f"The vector store {directory} does not exist yet. Run scripts/embed_corpus.py first.")
    collection = store.open_collection(directory)
    if collection.count() == 0:
        raise SystemExit("The vector store is empty. Run scripts/embed_corpus.py first.")
    claims = [c for c in core.read_jsonl(EVALS / f"{args.split}.jsonl") if c["label"] in LABELS]
    if not claims:
        raise SystemExit("No dev claims found. Build the claim set first.")

    retrieved = pipeline.retrieve(claims, embed.load_model(), collection)
    if len(retrieved) != len(claims):
        raise SystemExit(f"The store returned results for {len(retrieved)} of {len(claims)} claims.")
    sidecar = {r["sha256"]: r for r in core.read_jsonl(PRIVATE / "evidence_text.jsonl")}
    rows, missing = retrieval_rows(claims, retrieved, sidecar, load_pages(claims))
    print_retrieval(rows, missing)
    core.write_csv(ARTIFACTS / "retrieval.csv", RETRIEVAL_COLUMNS, [[r[c] for c in RETRIEVAL_COLUMNS] for r in rows])
    core.write_csv(ARTIFACTS / "retrieval_metrics.csv", RETRIEVAL_METRIC_COLUMNS, retrieval_metric_rows(rows))

    replies = answer_all(claims, retrieved, args.provider)
    if replies:
        report(args.provider, claims, replies)


if __name__ == "__main__":
    main()
