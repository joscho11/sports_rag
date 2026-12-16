"""The retrieval arms: dense, BM25, their fusion, fusion with a page boost, and reranking.

Every arm takes the claim text and nothing else, and returns a record:
{"ranked": top chunk ids, "dense": [...], "bm25": [...], "matched_page_ids": [...], "seconds": float}.
The dense and bm25 lists are empty when the arm did not run that search.
"""

import json
import re
import time

import numpy as np

from src import runs
from src.corpus.manifest import normalize_title
from src.rag import bm25, chunk, embed, rerank, store

DEPTH = 50  # candidates taken from each search, and chunks returned per claim
RRF_K = 60
BASE_ARMS = ("dense", "bm25", "hybrid", "hybrid_page")
ARMS = (*BASE_ARMS, "hybrid_rerank")
MATCHER_VERSION = "1"  # bump when the title matching rules change
BREAKS = re.compile(r"[()\[\]/–—]")  # must not glue or swallow the words of a claim
LEAGUES = (["nfl"], ["afl"])  # "<year> NFL" would match nearly every claim, so it is not an alias


def rrf(ranked_id_lists, k=RRF_K):
    """Reciprocal rank fusion: each id scores the sum of 1/(k + rank) over the lists it is in."""
    scores = {}
    for ids in ranked_id_lists:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


# --- Page titles ------------------------------------------------------------

def _join_initials(words):
    """["j", "p", "losman"] -> ["jp", "losman"], which is how "J.P. Losman" normalizes."""
    out, run = [], ""
    for word in [*words, ""]:
        if len(word) == 1 and word.isalpha():
            run += word
            continue
        if run:
            out.append(run)
            run = ""
        if word:
            out.append(word)
    return out


def _aliases(title):
    words = normalize_title(bm25.fold(title)).split()
    no_middle = [w for i, w in enumerate(words)
                 if not (0 < i < len(words) - 1 and len(w) == 1 and w.isalpha() and len(words[i - 1]) > 1)]
    out = [words, _join_initials(words), no_middle]
    if len(words) > 2 and words[-1] == "season" and re.fullmatch(r"\d{4}", words[0]) and words[1:-1] not in LEAGUES:
        out.append(words[:-1])
    return out


class TitleMatcher:
    """Find the pages whose title (or an alias of it) is written out in a claim."""

    def __init__(self, pages):
        self.pages = {}  # tuple of words -> page ids; an ambiguous name keeps all of them
        for page in pages:
            for words in _aliases(page["title"]):
                if len(words) >= 2:  # single words are too often ordinary English
                    self.pages.setdefault(tuple(words), set()).add(int(page["page_id"]))
        self.longest = max(map(len, self.pages), default=0)

    def match(self, text):
        """Sorted page ids. Longer names are taken first and their words are not matched again."""
        words = normalize_title(BREAKS.sub(" ", bm25.fold(text))).split()
        used, found = [False] * len(words), set()
        for size in range(min(self.longest, len(words)), 1, -1):
            for start in range(len(words) - size + 1):
                pages = self.pages.get(tuple(words[start:start + size]))
                if pages and not any(used[start:start + size]):
                    used[start:start + size] = [True] * size
                    found |= pages
        return sorted(found)


# --- Dense search -----------------------------------------------------------

class ChromaDense:
    """The default model's vectors, already in the Chroma store."""

    def __init__(self, model, collection):
        self.model, self.collection = model, collection

    def encode(self, text):
        return embed.embed_queries(self.model, [text])[0]

    def search(self, vector, k):
        return [found["chunk_id"] for found in store.query(self.collection, vector[None], k)[0]]

    def rank(self, vector, ids):
        """The given ids, nearest first."""
        found = self.collection.get(ids=ids, include=["embeddings"])
        scores = np.asarray(found["embeddings"], dtype=np.float32) @ vector
        return [cid for _, cid in sorted(zip(-scores, found["ids"]))]


class ShardDense(ChromaDense):
    """Brute-force cosine over the saved shards, for a model that has no Chroma store."""

    def __init__(self, model, directory):
        meta_path = directory / "meta.json"
        shards = list(embed.read_shards(directory)) if meta_path.exists() else []
        self.ids = [cid for keys, _ in shards for cid in keys]
        if not self.ids or len(self.ids) != json.loads(meta_path.read_text(encoding="utf-8"))["n_chunks"]:
            raise ValueError(f"{directory} is missing shards. Finish scripts/embed_corpus.py first.")
        self.model = model
        self.vectors = np.concatenate([vectors for _, vectors in shards])  # unit length, so dot = cosine
        self.position = {cid: i for i, cid in enumerate(self.ids)}

    def search(self, vector, k):
        scores = self.vectors @ vector
        k = min(k, len(scores))
        found = np.argpartition(-scores, k - 1)[:k]
        return [self.ids[i] for i in found[np.lexsort((found, -scores[found]))]]

    def rank(self, vector, ids):
        scores = self.vectors[[self.position[cid] for cid in ids]] @ vector
        return [cid for _, cid in sorted(zip(-scores, ids))]


# --- Arms -------------------------------------------------------------------

def _record(started, ranked, dense=(), keyword=(), pages=()):
    return {"ranked": ranked, "dense": list(dense), "bm25": list(keyword), "matched_page_ids": list(pages),
            "seconds": time.perf_counter() - started}


def _check_text(text):
    if not isinstance(text, str):
        raise TypeError(f"retrieval takes the claim text only, got {type(text).__name__}")


class Retriever:
    def __init__(self, vectors, index, matcher, reranker=None, depth=DEPTH, rrf_k=RRF_K):
        self.vectors, self.index, self.matcher, self.reranker = vectors, index, matcher, reranker
        self.depth, self.rrf_k = depth, rrf_k
        self.page_chunks = {}
        for cid in index.ids:
            self.page_chunks.setdefault(int(cid.split("-", 1)[0]), []).append(cid)

    def dense(self, text):
        _check_text(text)
        started = time.perf_counter()
        found = self.vectors.search(self.vectors.encode(text), self.depth)
        return _record(started, found, dense=found)

    def bm25(self, text):
        _check_text(text)
        started = time.perf_counter()
        found = self.index.search([text], self.depth)[0]
        return _record(started, found, keyword=found)

    def _both(self, text):
        """(claim vector, dense top ids, BM25 top ids, fused list)."""
        vector = self.vectors.encode(text)
        dense = self.vectors.search(vector, self.depth)
        keyword = self.index.search([text], self.depth)[0]
        return vector, dense, keyword, rrf([dense, keyword], self.rrf_k)[:self.depth]

    def hybrid(self, text):
        _check_text(text)
        started = time.perf_counter()
        _, dense, keyword, fused = self._both(text)
        return _record(started, fused, dense, keyword)

    def hybrid_page(self, text):
        """Chunks of the pages the claim names come first; with no name this is plain hybrid."""
        _check_text(text)
        started = time.perf_counter()
        vector, dense, keyword, fused = self._both(text)
        pages = self.matcher.match(text)
        pool = [cid for page in pages for cid in self.page_chunks.get(page, [])]
        if pool:
            scores = self.index.scores(text, pool)
            worded = [cid for score, cid in sorted(zip(-scores, pool)) if score < 0]
            first = rrf([self.vectors.rank(vector, pool), worded], self.rrf_k)
            fused = list(dict.fromkeys([*first, *fused]))[:self.depth]
        return _record(started, fused, dense, keyword, pages)

    def hybrid_rerank(self, text, base="hybrid_page"):
        """The base arm's chunks, re-ordered by the cross-encoder."""
        if base not in BASE_ARMS:
            raise ValueError(f"base must be one of {BASE_ARMS}, not {base!r}")
        record = getattr(self, base)(text)
        record["ranked"], seconds = self.reranker.rerank(text, record["ranked"])
        record["seconds"] += seconds
        return record

    def run(self, arm, texts, **options):
        """One record per claim text, in order. options: base= for hybrid_rerank."""
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
        search = getattr(self, arm)
        return [search(text, **options) for text in texts]


def load_retriever(model_name=embed.MODEL_NAME):
    """A Retriever over the real corpus. Builds the BM25 index if needed; the reranker model loads on first use."""
    pages = chunk.load_pages()
    model = embed.load_model(model_name)
    collection = store.open_collection()
    vectors = (ChromaDense(model, collection) if model_name == embed.MODEL_NAME
               else ShardDense(model, embed.embedding_dir(model_name)))
    reranker = rerank.Reranker(lambda ids: store.get_chunks(collection, ids))
    return Retriever(vectors, bm25.load_or_build(pages), TitleMatcher(pages), reranker)


# --- Saved results ----------------------------------------------------------

def arm_config(arm, embed_model=embed.MODEL_NAME, base="hybrid_page", depth=DEPTH, rrf_k=RRF_K):
    """Every setting that changes an arm's ranking. Its hash names the results folder."""
    config = {"arm": arm, "chunk_cfg_hash": chunk.chunk_cfg_hash(), "corpus_version": chunk.corpus_version(),
              "depth": depth}
    if arm == "hybrid_rerank":
        return {**config, "base": arm_config(base, embed_model, depth=depth, rrf_k=rrf_k),
                "reranker": rerank.MODEL_NAME, "max_length": rerank.MAX_LENGTH}
    if arm != "bm25":
        config["embed_model"] = embed_model
    if arm != "dense":
        config |= {"tokenizer_version": bm25.TOKENIZER_VERSION, **bm25.PARAMS}
    if arm.startswith("hybrid"):
        config["rrf_k"] = rrf_k
    if arm == "hybrid_page":
        config["matcher_version"] = MATCHER_VERSION
    return config


def save(config, claim_ids, records, root=None):
    """Write cache/retrieval/<arm_hash>/dev.json (claim_id -> record, ids only) and return its path."""
    directory = (root or chunk.ROOT / "cache" / "retrieval") / runs.config_hash(**config)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    path = directory / "dev.json"
    path.write_text(json.dumps(dict(zip(claim_ids, records, strict=True))), encoding="utf-8")
    return path
