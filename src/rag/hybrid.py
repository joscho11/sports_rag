"""The retrieval arms: dense, BM25, their fusion, fusion with a page boost, and reranking.

Every arm takes the claim text and nothing else, and returns a record:
{"ranked": top chunk ids, "dense": [...], "bm25": [...], "matched_page_ids": [...], "seconds": float}.
The dense and bm25 lists are empty when the arm did not run that search. hybrid_page adds "match_rules"
({page id: rule}) when its matcher can explain its matches.
"""

import csv
import json
import re
import time

import numpy as np

from src import runs
from src.corpus.manifest import normalize_title
from src.rag import bm25, chunk, embed, names, rerank, store

DEPTH = 50  # candidates taken from each search, and chunks returned per claim
RRF_K = 60
BASE_ARMS = ("dense", "bm25", "hybrid", "hybrid_page")
ARMS = (*BASE_ARMS, "hybrid_rerank")
MATCHER_VERSION = "1"  # the frozen v1 TitleMatcher; names.MATCHER_VERSION is the default matcher
BREAKS = re.compile(r"[()\[\]/\u2013\u2014]")  # must not glue or swallow the words of a claim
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

def _record(started, ranked, dense=(), keyword=(), pages=(), rules=None):
    record = {"ranked": ranked, "dense": list(dense), "bm25": list(keyword), "matched_page_ids": list(pages),
              "seconds": time.perf_counter() - started}
    if rules is not None:
        record["match_rules"] = rules
    return record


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
        """Chunks of the player pages the claim names come first; with no player named this is plain hybrid.

        A team or context page alone is not boosted: it would push team chunks ahead of a player the claim is about.
        The v1 title matcher knows no page types, so every page it finds is boosted as before.
        """
        _check_text(text)
        started = time.perf_counter()
        vector, dense, keyword, fused = self._both(text)
        rules = None
        if hasattr(self.matcher, "explain"):
            rules = {}
            for entry in self.matcher.explain(text):
                rules.setdefault(str(entry["page_id"]), entry["rule"])
            pages = sorted(int(page) for page in rules)
        else:
            pages = self.matcher.match(text)
        boosted = [p for p in pages if p in self.matcher.player_ids] if hasattr(self.matcher, "player_ids") else pages
        pool = [cid for page in boosted for cid in self.page_chunks.get(page, [])]
        if pool:
            scores = self.index.scores(text, pool)
            worded = [cid for score, cid in sorted(zip(-scores, pool)) if score < 0]
            first = rrf([self.vectors.rank(vector, pool), worded], self.rrf_k)
            fused = list(dict.fromkeys([*first, *fused]))[:self.depth]
        record = _record(started, fused, dense, keyword, pages, rules)
        if rules is not None:
            record["boosted_page_ids"] = boosted
        return record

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


def active_page_ids(pages, path=None):
    """Page ids of the players the resolution file marks resolved, limited to the loaded pages. Empty without the file."""
    path = path or chunk.ROOT / "data" / "corpus_v2_resolution.csv"
    if not path.exists():
        return set()
    loaded = {int(page["page_id"]) for page in pages}
    with open(path, encoding="utf-8", newline="") as file:
        found = {int(row["page_id"]) for row in csv.DictReader(file)
                 if row["status"] in ("resolved", "resolved_v1") and row["page_id"].strip()}
    return found & loaded


def v1_page_ids(path=None):
    """Page ids of the first corpus, from its saved manifest. Empty without the file."""
    path = path or chunk.ROOT / "data" / "manifest_v1.json"
    if not path.exists():
        return set()
    return {int(f["id"].split(":")[1]) for f in json.loads(path.read_text(encoding="utf-8"))["files"]
            if f["id"].startswith("wikipedia:")}


def build_matcher(kind, pages):
    if kind == "v1":
        return TitleMatcher(pages)
    if kind in ("names", "v2"):
        return names.NameMatcher(pages, active_ids=active_page_ids(pages), v1_ids=v1_page_ids())
    raise ValueError(f"matcher must be 'names' or 'v1', not {kind!r}")


def load_retriever(model_name=embed.MODEL_NAME, matcher="names", corpus=None):
    """A Retriever over the corpus (the loaded pages unless corpus is given). The reranker model loads on first use."""
    pages = chunk.load_pages() if corpus is None else corpus
    model = embed.load_model(model_name)
    if model_name == embed.MODEL_NAME:
        collection = store.open_collection()
        store.assert_matches_corpus(collection)
        vectors = ChromaDense(model, collection)
    else:
        vectors = ShardDense(model, embed.embedding_dir(model_name))
    lookup = chunk.chunk_lookup(pages)
    reranker = rerank.Reranker(lambda ids: [lookup[cid] for cid in ids])
    return Retriever(vectors, bm25.load_or_build(pages), build_matcher(matcher, pages), reranker)


# --- Saved results ----------------------------------------------------------

def arm_config(arm, embed_model=embed.MODEL_NAME, base="hybrid_page", depth=DEPTH, rrf_k=RRF_K, matcher="names"):
    """Every setting that changes an arm's ranking. Its hash names the results folder."""
    config = {"arm": arm, "chunk_cfg_hash": chunk.chunk_cfg_hash(), "corpus_version": chunk.corpus_version(),
              "depth": depth}
    if arm == "hybrid_rerank":
        return {**config, "base": arm_config(base, embed_model, depth=depth, rrf_k=rrf_k, matcher=matcher),
                "reranker": rerank.MODEL_NAME, "max_length": rerank.MAX_LENGTH}
    if arm != "bm25":
        config["embed_model"] = embed_model
    if arm != "dense":
        config |= {"tokenizer_version": bm25.TOKENIZER_VERSION, **bm25.PARAMS}
    if arm.startswith("hybrid"):
        config["rrf_k"] = rrf_k
    if arm == "hybrid_page":
        config["matcher_version"] = MATCHER_VERSION if matcher == "v1" else names.MATCHER_VERSION
    return config


def save(config, claim_ids, records, root=None):
    """Write cache/retrieval/<arm_hash>/dev.json (claim_id -> record, ids only) and return its path."""
    directory = (root or chunk.ROOT / "cache" / "retrieval") / runs.config_hash(**config)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    path = directory / "dev.json"
    path.write_text(json.dumps(dict(zip(claim_ids, records, strict=True))), encoding="utf-8")
    return path
