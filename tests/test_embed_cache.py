"""Tests for the content-addressed vector cache, shard import, corpus-version paths and the corpus switch."""

import json

import numpy as np
import pytest

from src.rag import bm25, chunk, embed, store

MODEL = "x/model"
quiet = {"log": lambda *_: None}


class CountingEncoder:
    """Deterministic fake model: the vector depends only on the text, and every encoded text is counted."""

    def __init__(self, dim=8):
        self.dim, self.seen = dim, []

    def __call__(self, texts):
        self.seen.extend(texts)
        out = []
        for text in texts:
            vector = np.random.default_rng(int.from_bytes(text.encode()[:8].ljust(8, b"\0"), "little")
                                           + len(text)).normal(size=self.dim)
            out.append(vector / np.linalg.norm(vector))
        return np.array(out, dtype=np.float32)


def make_chunks(texts, page=1):
    return [{"text": t, "metadata": {"chunk_id": f"{page}-0-{i}"}} for i, t in enumerate(texts)]


def run(chunks, encoder, directory, cache, shard_size=2, version="v"):
    return embed.embed_corpus(chunks, encoder, shard_size=shard_size, directory=directory, corpus_version=version,
                              model_name=MODEL, cache=cache, **quiet)


def test_corpus_change_encodes_only_new_and_changed_chunks(tmp_path):
    cache = embed.VectorCache(MODEL, tmp_path / "cache")
    first = make_chunks([f"text number {i}" for i in range(6)])
    enc = CountingEncoder()
    stats = run(first, enc, tmp_path / "one", cache, version="v1")
    assert (stats["chunks_encoded"], stats["chunks_reused"]) == (6, 0)

    # new page interleaved, one text edited, ids shifted
    second = make_chunks(["text number 0", "text number 1"], page=1) + make_chunks(["brand new", "text number 2"], page=2) \
        + make_chunks(["text number 3 EDITED", "text number 4", "text number 5"], page=3)
    enc2 = CountingEncoder()
    stats = run(second, enc2, tmp_path / "two", embed.VectorCache(MODEL, tmp_path / "cache"), version="v2")
    assert sorted(enc2.seen) == ["brand new", "text number 3 EDITED"]
    assert (stats["chunks_encoded"], stats["chunks_reused"]) == (2, 5)
    assert stats["reused_estimated_seconds_saved"] is not None
    ids = [k for keys, _ in embed.read_shards(tmp_path / "two") for k in keys]
    vectors = np.vstack([v for _, v in embed.read_shards(tmp_path / "two")])
    assert ids == [c["metadata"]["chunk_id"] for c in second]
    assert np.allclose(vectors, CountingEncoder()([c["text"] for c in second]))


def test_duplicate_texts_in_a_shard_are_encoded_once(tmp_path):
    enc = CountingEncoder()
    stats = run(make_chunks(["same", "same", "other", "same"]), enc, tmp_path / "d", embed.VectorCache(MODEL, tmp_path / "c"),
                shard_size=4)
    assert sorted(enc.seen) == ["other", "same"]
    assert (stats["chunks_encoded"], stats["chunks_reused"]) == (2, 2)


def test_a_different_model_name_does_not_collide():
    assert embed.chunk_hash("a/m1", "t") != embed.chunk_hash("a/m2", "t")
    assert embed.chunk_hash("a/m1", "t") == embed.VectorCache.chunk_hash("a/m1", "t")


def test_interrupted_run_resumes_at_hash_granularity(tmp_path):
    chunks = make_chunks([f"t{i}" for i in range(6)])

    class Dies(CountingEncoder):
        def __call__(self, texts):
            if len(self.seen) >= 2:
                raise RuntimeError("stopped")
            return super().__call__(texts)

    with pytest.raises(RuntimeError):
        run(chunks, Dies(), tmp_path / "d", embed.VectorCache(MODEL, tmp_path / "c"))
    cache = embed.VectorCache(MODEL, tmp_path / "c")
    assert len(cache) == 2
    (tmp_path / "d" / "shard_00000.npy").unlink(missing_ok=True)  # even without the shard files, the cache has the work
    (tmp_path / "d" / "shard_00000.keys.json").unlink(missing_ok=True)
    enc = CountingEncoder()
    run(chunks, enc, tmp_path / "d", cache)
    assert sorted(enc.seen) == ["t2", "t3", "t4", "t5"]


def test_no_cache_behaviour_is_unchanged(tmp_path):
    chunks = make_chunks(["a", "a", "b"])
    enc = CountingEncoder()
    stats = embed.embed_corpus(chunks, enc, shard_size=2, directory=tmp_path, corpus_version="v", model_name=MODEL, **quiet)
    assert enc.seen == ["a", "a", "b"] and stats["chunks_encoded"] == 3 and stats["chunks_reused"] == 0
    assert stats["reused_estimated_seconds_saved"] is None


def test_vector_cache_segments_persist_skip_orphans_and_pin_meta(tmp_path):
    cache = embed.VectorCache(MODEL, tmp_path)
    vectors = np.eye(3, dtype=np.float32)
    assert cache.add(["a", "b", "a"], vectors) == 2
    assert cache.add(["b", "c"], vectors[:2]) == 1
    assert sorted(p.name for p in tmp_path.glob("seg_*")) == [
        "seg_00000.hashes.json", "seg_00000.npy", "seg_00001.hashes.json", "seg_00001.npy"]
    assert not list(tmp_path.glob("*.tmp"))
    (tmp_path / "seg_00002.npy").write_bytes(b"half written")  # a crash before the hashes file
    again = embed.VectorCache(MODEL, tmp_path)
    assert len(again) == 3 and again.known(["a", "z", "c"]) == {"a", "c"}
    assert np.array_equal(again.get(["c", "a"]), vectors[[1, 0]])
    assert again.add(["d"], vectors[:1]) == 1  # reuses the orphan's number safely
    assert len(embed.VectorCache(MODEL, tmp_path)) == 4
    with pytest.raises(ValueError, match="dimensions"):
        again.add(["e"], np.ones((1, 5), dtype=np.float32))
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert (meta["model"], meta["dim"], meta["max_seq_length"]) == (MODEL, 3, embed.MAX_SEQ_LENGTH)
    with pytest.raises(ValueError, match="model"):
        embed.VectorCache("other/model", tmp_path)
    meta["max_seq_length"] = 128
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="max_seq_length"):
        embed.VectorCache(MODEL, tmp_path)


def test_import_shards_adds_by_hash_and_refuses_misaligned_chunks(tmp_path):
    chunks = make_chunks([f"c{i}" for i in range(5)])
    enc = CountingEncoder()
    embed.embed_corpus(chunks, enc, shard_size=2, directory=tmp_path / "shards", corpus_version="v", model_name=MODEL, **quiet)
    cache = embed.VectorCache(MODEL, tmp_path / "cache")
    assert embed.import_shards(cache, tmp_path / "shards", chunks) == 5
    assert embed.import_shards(cache, tmp_path / "shards", chunks) == 0
    assert np.allclose(cache.get([embed.chunk_hash(MODEL, c["text"]) for c in chunks]), CountingEncoder()([c["text"] for c in chunks]))
    assert embed.verify_sample(cache, CountingEncoder(), chunks, n=3) > 0.999

    other = embed.VectorCache(MODEL, tmp_path / "other")
    shifted = chunks[:2] + make_chunks(["new"], page=0) + chunks[2:]
    with pytest.raises(ValueError, match="does not match"):
        embed.import_shards(other, tmp_path / "shards", shifted)
    with pytest.raises(ValueError, match="does not match"):
        embed.import_shards(other, tmp_path / "shards", chunks[:4])
    assert len(other) == 0
    with pytest.raises(ValueError, match="different model"):
        embed.import_shards(embed.VectorCache("other/m", tmp_path / "o2"), tmp_path / "shards", chunks)


def test_verify_sample_rejects_vectors_from_another_model(tmp_path):
    chunks = make_chunks([f"c{i}" for i in range(4)])
    cache = embed.VectorCache(MODEL, tmp_path)
    cache.add([embed.chunk_hash(MODEL, c["text"]) for c in chunks], np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError, match="disagree"):
        embed.verify_sample(cache, CountingEncoder(dim=4), chunks, n=4)


def write_meta(directory, version):
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps({"corpus_version": version}))


def test_embedding_dir_prefers_versioned_folder_and_falls_back_to_matching_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "ROOT", tmp_path)
    version = "cd" * 32
    base = tmp_path / "cache" / "embeddings"
    legacy = base / f"{embed.model_slug()}__{chunk.chunk_cfg_hash()}"
    versioned = base / f"{legacy.name}__{version[:12]}"
    assert embed.embedding_dir(corpus_version=version) == versioned  # nothing exists yet
    write_meta(legacy, "other" * 8)
    assert embed.embedding_dir(corpus_version=version) == versioned  # legacy is another corpus
    (legacy / "meta.json").write_text(json.dumps({"corpus_version": version}))
    assert embed.embedding_dir(corpus_version=version) == legacy
    versioned.mkdir()
    assert embed.embedding_dir(corpus_version=version) == versioned


def test_bm25_index_dir_follows_the_same_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(chunk, "ROOT", tmp_path)
    monkeypatch.setattr(chunk, "corpus_version", lambda: "ef" * 32)
    legacy = tmp_path / "cache" / "bm25" / chunk.chunk_cfg_hash()
    versioned = legacy.parent / f"{legacy.name}__{'ef' * 6}"
    assert bm25.index_dir() == versioned
    write_meta(legacy, "different")
    assert bm25.index_dir() == versioned
    (legacy / "meta.json").write_text(json.dumps({"corpus_version": "ef" * 32}))
    assert bm25.index_dir() == legacy
    versioned.mkdir()
    assert bm25.index_dir() == versioned


def fake_root(tmp_path, monkeypatch):
    """A data folder with a v1 manifest (one page) and a v2 manifest (two pages)."""
    monkeypatch.setattr(chunk, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    pages = {}
    for pid in (1, 2):
        path = tmp_path / "data" / f"p{pid}.json"
        path.write_text(json.dumps({"page_id": pid, "title": f"T{pid}", "revision_id": 5, "source_tier": 3, "era": None,
                                    "fame_tier": None, "text": f"== Sec ==\nSome words for page {pid}."}))
        pages[pid] = {"id": f"wikipedia:{pid}", "path": f"data/p{pid}.json"}
    for name, version, ids in (("manifest_v1.json", "v1ver", [1]), ("manifest.json", "v2ver", [1, 2])):
        (tmp_path / "data" / name).write_text(json.dumps({"corpus_version": version, "files": [pages[i] for i in ids]}))


def test_corpus_switch_selects_manifest(tmp_path, monkeypatch):
    fake_root(tmp_path, monkeypatch)
    monkeypatch.delenv("SPORTS_RAG_CORPUS", raising=False)
    assert chunk.corpus_version() == "v2ver" and len(chunk.load_pages()) == 2
    monkeypatch.setenv("SPORTS_RAG_CORPUS", "v2")
    assert chunk.corpus_version() == "v2ver"
    monkeypatch.setenv("SPORTS_RAG_CORPUS", "v1")
    assert chunk.corpus_version() == "v1ver" and [p["page_id"] for p in chunk.load_pages()] == [1]
    monkeypatch.setenv("SPORTS_RAG_CORPUS", "v3")
    with pytest.raises(ValueError, match="SPORTS_RAG_CORPUS"):
        chunk.manifest()


def test_chunk_lookup_has_the_get_chunks_shape(tmp_path, monkeypatch):
    fake_root(tmp_path, monkeypatch)
    monkeypatch.delenv("SPORTS_RAG_CORPUS", raising=False)
    lookup = chunk.chunk_lookup(chunk.load_pages())
    assert list(lookup) == ["1-0-0", "2-0-0"]
    one = lookup["1-0-0"]
    assert set(one) == {"chunk_id", "text", "metadata", "distance"} and one["distance"] is None
    assert one["text"] == "T1 > Sec: Some words for page 1." and one["metadata"]["chunk_id"] == "1-0-0"
    assert all(isinstance(v, (str, int, float, bool)) for v in one["metadata"].values())


def test_assert_matches_corpus_names_the_v1_switch(tmp_path, monkeypatch):
    fake_root(tmp_path, monkeypatch)
    monkeypatch.delenv("SPORTS_RAG_CORPUS", raising=False)

    class Collection:
        def __init__(self, n):
            self.n = n

        def count(self):
            return self.n

    store.assert_matches_corpus(Collection(2))
    assert (tmp_path / "cache" / "chunk_count").exists()
    with pytest.raises(RuntimeError, match="SPORTS_RAG_CORPUS=v1"):
        store.assert_matches_corpus(Collection(1))
    monkeypatch.setenv("SPORTS_RAG_CORPUS", "v1")
    store.assert_matches_corpus(Collection(1))
