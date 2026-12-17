"""Chunk the corpus, embed every chunk with the real model, and load the vectors into Chroma.

    .venv/Scripts/python scripts/embed_corpus.py                 # the real run (hours on a CPU, resumable)
    .venv/Scripts/python scripts/embed_corpus.py --limit-pages 20  # small test run, never touches the real cache
    .venv/Scripts/python scripts/embed_corpus.py --model BAAI/bge-base-en-v1.5 --no-store  # shards only

    .venv/Scripts/python scripts/embed_corpus.py --import-shards cache/embeddings/<old folder> --import-only

Vectors are kept by chunk text in cache/embeddings/by_hash, so a changed corpus only embeds new or edited
chunks; --import-shards seeds that cache from finished shards of the first corpus (run with
SPORTS_RAG_CORPUS=v1 so the chunks match them). If the run stops, start it again: finished shards are skipped. A --limit-pages run writes only to
%TEMP%/cowork_OS/sports_rag/embed_smoke, and clears it first.
"""

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import chunk, embed, store  # noqa: E402

log = partial(print, flush=True)


def megabytes(path):
    """Total size of the files under path, in MB."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit-pages", type=int, help="use only the first N pages (test run, separate cache)")
    parser.add_argument("--shard-size", type=int, default=2048, help="chunks per saved shard")
    parser.add_argument("--model", default=embed.MODEL_NAME, help="embedding model")
    parser.add_argument("--import-shards", metavar="DIR", help="first add the vectors in these shards to the cache")
    parser.add_argument("--import-only", action="store_true", help="stop after --import-shards")
    parser.add_argument("--no-store", action="store_true", help="save shards only, do not load them into Chroma")
    args = parser.parse_args()
    if args.model != embed.MODEL_NAME and not args.no_store:
        parser.error("the vector store belongs to the default model: pass --no-store with another --model")
    if args.limit_pages is not None and args.limit_pages < 1:
        parser.error("--limit-pages must be at least 1")
    if args.import_only and not args.import_shards:
        parser.error("--import-only needs --import-shards")
    if args.import_shards and args.limit_pages:
        parser.error("--import-shards needs the whole corpus, not --limit-pages")

    if args.limit_pages:
        smoke = Path(tempfile.gettempdir()) / "cowork_OS" / "sports_rag" / "embed_smoke"
        shutil.rmtree(smoke, ignore_errors=True)
        emb_dir, vec_dir = smoke / "embeddings", smoke / "vector"
        cache = embed.VectorCache(args.model, smoke / "by_hash")
    else:
        emb_dir, vec_dir = embed.embedding_dir(args.model), store.vector_dir()
        cache = embed.VectorCache(args.model)
    log(f"chunker {chunk.chunk_cfg_hash()}  embeddings {emb_dir}  vectors {'not built' if args.no_store else vec_dir}")

    t0 = time.perf_counter()
    pages = chunk.load_pages()[:args.limit_pages]
    chunks = list(chunk.iter_chunks(pages))
    words = [c["metadata"]["n_words"] for c in chunks]
    full = sum(n == chunk.WINDOW_WORDS for n in words)
    log(f"{len(pages)} pages -> {len(chunks)} chunks in {time.perf_counter() - t0:.0f}s; words per chunk: "
        f"mean {statistics.fmean(words):.0f}, median {statistics.median(words):.0f}, max {max(words)}, "
        f"{full / len(words):.0%} are full {chunk.WINDOW_WORDS}-word windows")

    if args.import_shards:
        t0 = time.perf_counter()
        added = embed.import_shards(cache, args.import_shards, chunks)
        log(f"imported {added} vectors from {args.import_shards} in {time.perf_counter() - t0:.0f}s; cache holds {len(cache)}")
        if args.import_only:
            return

    t0 = time.perf_counter()
    log("loading model ...")
    encoder = embed.Encoder(embed.load_model(args.model))
    log(f"model ready in {time.perf_counter() - t0:.0f}s")
    if args.import_shards:
        log(f"sample check: lowest cosine {embed.verify_sample(cache, encoder, chunks):.5f} over 20 re-encoded chunks")
    stats = embed.embed_corpus(chunks, encoder, shard_size=args.shard_size, log=log, directory=emb_dir,
                               model_name=args.model, cache=cache)
    if not args.no_store:
        store.build_store(chunks, embed.read_shards(emb_dir), directory=vec_dir, log=log)

    log("--- summary ---")
    log(f"chunks: {len(chunks)} from {len(pages)} pages")
    log(f"embedding: this run {stats['encode_seconds']}s ({stats['chunks_per_second']} chunks/s), "
        f"all runs {stats['encode_seconds_total']}s, truncated at {stats['max_seq_length']} tokens: "
        f"{stats['truncation_rate']}")
    saved = stats["reused_estimated_seconds_saved"]
    log(f"cache: {stats['chunks_reused']} chunks reused, {stats['chunks_encoded']} encoded, estimated "
        + (f"{saved / 3600:.2f} h saved" if saved is not None else "time saved unknown (no measured rate)"))
    log(f"cache sizes: vector cache {megabytes(cache.directory):.0f} MB, embeddings {megabytes(emb_dir):.0f} MB"
        + ("" if args.no_store else f", vector store {megabytes(vec_dir):.0f} MB"))
    log(json.dumps(stats))


if __name__ == "__main__":
    main()
