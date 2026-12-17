"""Tests for BM25, rank fusion, page matching, the arms, the reranker and the model cache paths. Made-up text."""

import json

import numpy as np
import pytest

from src.rag import bm25, chunk, embed, hybrid, rerank

DOCS = {
    "1-0-0": "Sam Example > 2007 season: Sam Example ran for 900 yards in 2007.",
    "2-0-0": "Pat O’Brien > 1999 season: O’Brien threw 3,167 yards in 1999.",
    "3-0-0": "José Sample > lead: José Sample was a kicker.",
    "4-0-0": "Sam Other > 2008 season: Sam Other ran for 12 yards in 2008.",
    "5-0-0": "Lee Person > lead: Lee Person coached a team.",
}


def toy_index():
    return bm25.build({"text": text, "metadata": {"chunk_id": cid}} for cid, text in DOCS.items())


class FakeDense:
    """Ranks the toy docs in a fixed order, so only the fusion and page logic is under test."""

    order = ["5-0-0", "4-0-0", "3-0-0", "2-0-0", "1-0-0"]

    def encode(self, text):
        return np.zeros(1)

    def search(self, vector, k):
        return self.order[:k]

    def rank(self, vector, ids):
        return [cid for cid in self.order if cid in ids]


def toy_retriever(**options):
    titles = ["Sam Example", "Pat O'Brien", "José Sample", "Sam Other", "Lee Person"]
    matcher = hybrid.TitleMatcher([{"page_id": i, "title": title} for i, title in enumerate(titles, start=1)])
    return hybrid.Retriever(FakeDense(), toy_index(), matcher, **options)


def chunks_named_by_page(ids):
    """Chunk text is just the page number, which the fake cross-encoder reads back as the score."""
    return [{"text": cid.split("-")[0]} for cid in ids]


class FakeCrossEncoder:
    def __init__(self):
        self.calls = 0

    def predict(self, pairs, **kwargs):
        self.calls += 1
        return np.array([float(text) for _, text in pairs])


def test_tokenize_keeps_numbers_and_in_name_apostrophes():
    assert bm25.tokenize("O’Brien's 3,167 yards, José 'quoted' 2007.") == [
        "o'brien", "3167", "yards", "jose", "quoted", "2007"]


def test_bm25_ranks_the_exact_name_and_year_first():
    index = toy_index()
    assert index.search(["Sam Example 2007", "o'brien 1999"], 3) == [["1-0-0", "4-0-0"], ["2-0-0"]]
    assert index.search(["zzz"], 3) == [[]]
    scores = index.scores("Sam Example 2007", ["4-0-0", "1-0-0", "5-0-0"])
    assert scores[1] > scores[0] > scores[2] == 0


def test_bm25_index_is_cached_and_reloaded(tmp_path, monkeypatch):
    page = {"page_id": 1, "title": "Sam Example", "revision_id": 1, "source_tier": 1,
            "text": "== Career ==\nSam Example ran in 2007."}
    built = bm25.load_or_build([page], directory=tmp_path)
    monkeypatch.setattr(bm25, "build", lambda chunks: pytest.fail("rebuilt a cached index"))
    loaded = bm25.load_or_build([page], directory=tmp_path)
    assert loaded.ids == built.ids == ["1-0-0"] and loaded.search(["example 2007"], 1) == [["1-0-0"]]


def test_rrf_order_and_ties():
    assert hybrid.rrf([["a", "b", "c"], ["b", "c", "d"]]) == ["b", "c", "a", "d"]
    assert hybrid.rrf([["z"], ["a"]]) == hybrid.rrf([["a"], ["z"]]) == ["a", "z"]
    assert hybrid.rrf([["a", "b"], ["c", "b"]], k=0) == ["a", "b", "c"]  # a, b and c all score 1


def test_title_matcher_handles_suffixes_initials_seasons_and_ambiguity():
    titles = ["John Smith (American football)", "John Smith Jr.", "J. P. Losman", "Robert R. Thomas",
              "2007 Dallas Cowboys season", "2007 NFL season", "Dallas Cowboys", "All-Pro", "José Cortez"]
    matcher = hybrid.TitleMatcher([{"page_id": i, "title": t} for i, t in enumerate(titles)])
    assert matcher.match("John Smith's catch") == [0, 1]
    assert matcher.match("J.P. Losman") == matcher.match("J. P. Losman") == [2]
    assert matcher.match("Robert Thomas and Jose Cortez") == [3, 8]
    assert matcher.match("The 2007 Dallas Cowboys won.") == [4]  # the longer name wins over "Dallas Cowboys"
    assert matcher.match("In 2007 NFL play he was All-Pro") == []
    assert matcher.match("Smith scored") == []


def test_hybrid_page_boosts_the_named_page_and_falls_back_without_a_name():
    retriever = toy_retriever()
    plain, boosted = retriever.hybrid("ran for yards"), retriever.hybrid_page("ran for yards")
    assert boosted["matched_page_ids"] == [] and boosted["ranked"] == plain["ranked"]
    named = retriever.hybrid_page("Sam Example ran for yards")
    assert named["matched_page_ids"] == [1] and named["ranked"][0] == "1-0-0"
    assert sorted(named["ranked"]) == sorted(DOCS)  # filled from the hybrid list without duplicates


@pytest.mark.parametrize("arm", hybrid.ARMS)
def test_arms_accept_claim_text_only(arm):
    with pytest.raises(TypeError):
        toy_retriever().run(arm, [{"text": "Sam Example", "gold_evidence": []}])


def test_reranker_orders_by_score_and_resumes_from_its_file(tmp_path):
    path, model = tmp_path / "scores.jsonl", FakeCrossEncoder()
    first = rerank.Reranker(chunks_named_by_page, model=model, path=path)
    order, seconds = first.rerank("claim", ["2-0-0", "9-0-0", "4-0-0"])
    assert order == ["9-0-0", "4-0-0", "2-0-0"] and seconds >= 0 and first.pairs_scored == 3

    with open(path, "a", encoding="utf-8") as file:
        file.write('["cut off')
    again = rerank.Reranker(chunks_named_by_page, model=model, path=path)
    assert again.rerank("claim", ["4-0-0", "2-0-0", "9-0-0"])[0] == order and model.calls == 1
    again.rerank("claim", ["7-0-0"])  # only the new pair is scored, on its own line after the cut one
    assert model.calls == 2 and again.pairs_scored == 1
    assert len(rerank.Reranker(chunks_named_by_page, path=path).cache) == 4
    assert again.mean_latency() >= 0


def test_hybrid_rerank_reorders_the_base_arm(tmp_path):
    reranker = rerank.Reranker(chunks_named_by_page, model=FakeCrossEncoder(), path=tmp_path / "scores.jsonl")
    record = toy_retriever(reranker=reranker).hybrid_rerank("Sam Example", base="hybrid")
    assert record["ranked"] == sorted(DOCS, reverse=True) and record["dense"] and record["bm25"]


@pytest.mark.slow
def test_real_reranker_prefers_the_relevant_chunk(tmp_path):
    texts = {"a": "Lee Person coached a college team.", "b": "Sam Example ran for 900 yards in the 2007 season."}
    reranker = rerank.Reranker(lambda ids: [{"text": texts[i]} for i in ids], path=tmp_path / "scores.jsonl")
    assert reranker.rerank("Sam Example rushed for 900 yards in 2007.", ["a", "b"])[0] == ["b", "a"]


def test_saved_results_hold_ids_only_and_hash_follows_the_settings(tmp_path):
    record = toy_retriever().hybrid("Sam Example")
    path = hybrid.save(hybrid.arm_config("hybrid"), ["c1"], [record], root=tmp_path)
    assert path.name == "dev.json" and json.loads(path.read_text(encoding="utf-8")) == {"c1": record}
    names = {hybrid.runs.config_hash(**config) for config in (
        hybrid.arm_config("hybrid"), hybrid.arm_config("hybrid", rrf_k=5), hybrid.arm_config("hybrid", depth=20),
        hybrid.arm_config("hybrid_rerank"), hybrid.arm_config("hybrid_rerank", base="hybrid"))}
    assert len(names) == 5


def test_embedding_cache_differs_per_model_and_default_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "ROOT", tmp_path)
    version = "ab" * 32
    assert embed.embedding_dir(corpus_version=version) == embed.embedding_dir(embed.MODEL_NAME, version)
    assert embed.embedding_dir(corpus_version=version).name == \
        f"BAAI__bge-small-en-v1.5__{chunk.chunk_cfg_hash()}__{version[:12]}"
    assert embed.embedding_dir("BAAI/bge-base-en-v1.5", version).name == \
        f"BAAI__bge-base-en-v1.5__{chunk.chunk_cfg_hash()}__{version[:12]}"


def test_shard_dense_searches_and_refuses_a_partial_run(tmp_path):
    chunks = [{"text": str(i), "metadata": {"chunk_id": f"1-0-{i}"}} for i in range(3)]
    basis = np.eye(3, dtype=np.float32)
    embed.embed_corpus(chunks, lambda texts: [basis[int(t)] for t in texts], shard_size=2, log=lambda *_: None,
                       directory=tmp_path, corpus_version="v1", model_name="x/other")
    dense = hybrid.ShardDense(None, tmp_path)
    vector = np.array([0.1, 0.9, 0.4], dtype=np.float32)
    assert dense.search(vector, 2) == ["1-0-1", "1-0-2"]
    assert dense.rank(vector, ["1-0-0", "1-0-2"]) == ["1-0-2", "1-0-0"]
    (tmp_path / "shard_00001.keys.json").unlink()
    with pytest.raises(ValueError, match="missing shards"):
        hybrid.ShardDense(None, tmp_path)
