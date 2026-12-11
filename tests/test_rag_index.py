"""Tests for chunking, shard-by-shard embedding with resume, and the Chroma store. Made-up text only."""

import json

import numpy as np
import pytest

from src.rag import chunk, embed


def make_page(text, page_id=7, title="Sam Example"):
    return {"page_id": page_id, "title": title, "revision_id": 99, "source_tier": 3, "article_type": "player",
            "era": None, "fame_tier": None, "words": len(text.split()), "text": text}


def numbered(n, start=0):
    """A line of n words w0 w1 w2 ..., easy to compare chunk by chunk."""
    return " ".join(f"w{i}" for i in range(start, start + n))


def body_words(c):
    return c["body"].split()


# --- chunking ---------------------------------------------------------------

def test_windows_are_200_words_and_neighbours_share_exactly_40():
    chunks = chunk.chunk_page(make_page(f"== Career ==\n{numbered(500)}"))
    sizes = [len(body_words(c)) for c in chunks]
    assert sizes == [200, 200, 180]  # starts at 0, 160, 320; the last window reaches word 500
    for before, after in zip(chunks, chunks[1:]):
        assert body_words(before)[-40:] == body_words(after)[:40]
        assert len(set(body_words(before)) & set(body_words(after))) == 40
    assert [c["metadata"]["n_words"] for c in chunks] == sizes


def test_short_section_is_one_chunk_and_last_window_is_not_repeated():
    assert len(chunk.chunk_page(make_page(f"== A ==\n{numbered(200)}"))) == 1
    assert len(chunk.chunk_page(make_page(f"== A ==\n{numbered(7)}"))) == 1
    assert len(chunk.windows(360)) == 2 and chunk.windows(360)[-1] == (160, 360)  # not a third window
    # 201 words: the second window holds the one word the first window missed, plus the 40 shared
    assert chunk.windows(201) == [(0, 200), (160, 201)]
    ends = [end for _, end in chunk.windows(1000)]
    assert ends.count(1000) == 1 and ends[-1] == 1000


def test_prefix_ids_and_metadata():
    text = f"Intro line one is here.\n== Career ==\n{numbered(3)}\n=== Stats ===\nA row | 1\n== Career ==\nSecond visit."
    chunks = chunk.chunk_page(make_page(text))
    assert [c["metadata"]["chunk_id"] for c in chunks] == ["7-0-0", "7-1-0", "7-2-0", "7-3-0"]
    assert [c["metadata"]["section"] for c in chunks] == ["lead", "Career", "Career > Stats", "Career"]
    first = chunks[0]
    assert first["text"] == "Sam Example > lead: Intro line one is here."
    assert first["text"] == first["text"][:first["metadata"]["prefix_len"]] + first["body"]
    assert first["metadata"]["prefix_len"] == len("Sam Example > lead: ")
    meta = first["metadata"]
    assert (meta["page_id"], meta["source_tier"], meta["revision_id"], meta["title"]) == (7, 3, 99, "Sam Example")
    assert meta["era"] == "na" and meta["fame_tier"] == "na"  # Chroma cannot store None
    assert all(isinstance(v, (str, int, float, bool)) for c in chunks for v in c["metadata"].values())
    assert chunks[3]["metadata"]["chunk_id"] != chunks[1]["metadata"]["chunk_id"]  # same heading, new section


def test_body_is_an_exact_slice_of_the_section_text():
    lines = [f"Line {i} has several plain words, some   spaced out. And a second sentence follows here." for i in range(60)]
    section = "\n".join(lines)
    chunks = chunk.chunk_page(make_page("== Notes ==\n" + section))
    assert len(chunks) > 1
    for c in chunks:
        assert c["body"] in section
        assert c["body"] == c["body"].strip()
        assert c["text"].endswith(c["body"])
    assert section.startswith(chunks[0]["body"]) and section.endswith(chunks[-1]["body"])


def test_sentence_offsets_slice_back_to_exact_sentences_and_cover_only_whole_ones():
    lines = [f"Player number {i} ran for yards. He then scored a late touchdown. Fans cheered loudly for him." for i in range(40)]
    chunks = chunk.chunk_page(make_page("== Games ==\n" + "\n".join(lines)))
    assert len(chunks) > 1
    seen = set()
    for c in chunks:
        for start, end in json.loads(c["metadata"]["sentence_offsets"]):
            sentence = c["body"][start:end]
            assert sentence.endswith(".") and sentence.startswith(("Player number", "He then", "Fans cheered"))
            seen.add(sentence)
    assert "He then scored a late touchdown." in seen
    # 17 words per line, so window 0 ends after "Fans", cutting the third sentence of line 11 in two
    first = json.loads(chunks[0]["metadata"]["sentence_offsets"])
    assert chunks[0]["body"].endswith("late touchdown. Fans")
    assert len(first) == 11 * 3 + 2 and chunks[0]["body"][first[-1][0]:first[-1][1]] == "He then scored a late touchdown."
    assert chunks[0]["body"][first[-1][1]:] == " Fans"  # the cut sentence is not listed
    second = json.loads(chunks[1]["metadata"]["sentence_offsets"])  # window 1 starts mid-line, so its first sentence is partial too
    assert chunks[1]["body"][second[0][0]:second[0][1]].startswith(("Player number", "He then", "Fans cheered"))


def test_table_rows_and_infobox_lines_have_no_sentence_offsets():
    chunks = chunk.chunk_page(make_page("== Stats ==\nYear | Team | Yards\n2020 | AAA | 100"))
    assert json.loads(chunks[0]["metadata"]["sentence_offsets"]) == []


def test_chunks_come_in_page_section_window_order():
    pages = [make_page(f"== A ==\n{numbered(450)}\n== B ==\n{numbered(5)}", page_id=pid) for pid in (30, 4, 12)]
    ids = [c["metadata"]["chunk_id"] for c in chunk.iter_chunks(pages)]
    assert ids == [f"{pid}-{s}-{w}" for pid in (4, 12, 30) for s, w in ((0, 0), (0, 1), (0, 2), (1, 0))]


def test_chunk_cfg_hash_is_stable_and_follows_the_settings(monkeypatch):
    assert chunk.chunk_cfg_hash() == chunk.chunk_cfg_hash()
    assert set(chunk.chunk_cfg()) == {"window", "overlap", "prefix_format", "chunker_version", "splitter_version"}
    base = chunk.chunk_cfg_hash()
    monkeypatch.setattr(chunk, "WINDOW_WORDS", 150)
    assert chunk.chunk_cfg_hash() != base
    assert len(chunk.chunk_page(make_page(f"== A ==\n{numbered(200)}"))) == 2  # the new window size is used
    monkeypatch.setattr(chunk, "WINDOW_WORDS", 200)
    monkeypatch.setattr(chunk, "CHUNKER_VERSION", "2")
    assert chunk.chunk_cfg_hash() != base


# --- embedding with resume --------------------------------------------------

def tiny_chunks(n):
    return [{"text": f"text {i}", "body": f"text {i}", "metadata": {"chunk_id": f"1-0-{i}"}} for i in range(n)]


class FakeEncoder:
    """Counts how many times it is called; the vector for 'text i' is easy to recognise."""

    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += 1
        return np.array([[float(t.split()[1]), 1.0, 0.0] for t in texts], dtype=np.float32)


def run_embed(chunks, directory, encoder, version="v1", shard_size=4):
    return embed.embed_corpus(chunks, encoder, shard_size=shard_size, log=lambda *_: None,
                              directory=directory, corpus_version=version)


def test_embed_resume_skips_finished_shards(tmp_path):
    chunks, encoder = tiny_chunks(10), FakeEncoder()  # shards of 4, 4, 2
    stats = run_embed(chunks, tmp_path, encoder)
    assert encoder.calls == 3 and stats["shards_encoded"] == 3
    assert sorted(p.name for p in tmp_path.glob("shard_*")) == [
        f"shard_{i:05d}.{ext}" for i in range(3) for ext in ("keys.json", "npy")]
    assert json.loads((tmp_path / "meta.json").read_text())["dim"] == 3
    assert not list(tmp_path.glob("*.tmp"))

    again = run_embed(chunks, tmp_path, encoder)
    assert encoder.calls == 3 and again["shards_skipped"] == 3 and again["encode_seconds"] == 0

    for suffix in ("npy", "keys.json"):  # lose one shard completely: only it is redone
        (tmp_path / f"shard_00001.{suffix}").unlink()
    run_embed(chunks, tmp_path, encoder)
    assert encoder.calls == 4

    (tmp_path / "shard_00002.npy").unlink()  # a half-finished shard (keys without vectors) is redone too
    run_embed(chunks, tmp_path, encoder)
    assert encoder.calls == 5

    keys = [k for ks, _ in embed.read_shards(tmp_path) for k in ks]
    vectors = np.vstack([v for _, v in embed.read_shards(tmp_path)])
    assert keys == [c["metadata"]["chunk_id"] for c in chunks]
    assert vectors.dtype == np.float32 and vectors[:, 0].tolist() == [float(i) for i in range(10)]


def test_embed_refuses_a_changed_corpus_or_changed_keys(tmp_path):
    chunks = tiny_chunks(6)
    run_embed(chunks, tmp_path, FakeEncoder())
    with pytest.raises(ValueError, match="corpus_version"):
        run_embed(chunks, tmp_path, FakeEncoder(), version="v2")
    with pytest.raises(ValueError, match="n_chunks"):
        run_embed(tiny_chunks(7), tmp_path, FakeEncoder())
    other = tiny_chunks(6)
    other[1]["metadata"]["chunk_id"] = "9-9-9"
    (tmp_path / "meta.json").unlink()  # same meta, but a shard that holds other chunk ids
    with pytest.raises(ValueError, match="different chunk ids"):
        run_embed(other, tmp_path, FakeEncoder())


def test_embed_stats_without_a_tokenizer_have_null_truncation(tmp_path):
    stats = run_embed(tiny_chunks(3), tmp_path, FakeEncoder())
    assert stats["truncation_rate"] is None and stats["n_chunks"] == 3
    assert json.loads((tmp_path / "stats.json").read_text())["truncation_rate"] is None


def test_embed_reports_truncation_when_the_encoder_has_a_tokenizer(tmp_path):
    class Tok:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[0] * (10 if t == "text 0" else 3) for t in texts]}

    encoder = FakeEncoder()
    encoder.tokenizer, encoder.max_seq_length = Tok(), 5
    assert run_embed(tiny_chunks(4), tmp_path, encoder)["truncation_rate"] == 0.25


def test_embed_texts_and_queries_use_the_model_and_the_query_prefix():
    class FakeModel:
        def encode(self, texts, **kwargs):
            assert kwargs["normalize_embeddings"] is True
            self.texts = texts
            return np.ones((len(texts), 2), dtype=np.float64)

    model = FakeModel()
    out = embed.embed_queries(model, ["a claim"])
    assert out.dtype == np.float32 and model.texts == [embed.QUERY_PREFIX + "a claim"]
    embed.embed_texts(model, ["a chunk"])
    assert model.texts == ["a chunk"]
    assert embed.model_slug() == "BAAI__bge-small-en-v1.5"


# --- Chroma store -----------------------------------------------------------

def test_store_round_trip_returns_nearest_first(tmp_path):
    pytest.importorskip("chromadb")
    from src.rag import store

    chunks = chunk.chunk_page(make_page("== A ==\nThe first line has six words.\n== B ==\nThe second line has six words.\n== C ==\nThe third line has six words.\n== D ==\nThe fourth line has six words."))
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    basis = np.eye(4, dtype=np.float32)
    shards = [(ids[:3], basis[:3]), (ids[3:], basis[3:])]

    collection = store.build_store(chunks, iter(shards), directory=tmp_path, log=lambda *_: None)
    assert collection.count() == 4
    wanted = np.array([[0.1, 0.9, 0.3, 0], [0.1, 0.05, 0.2, 1.0]], dtype=np.float32)
    results = store.query(collection, wanted, k=3)
    assert [[r["chunk_id"] for r in row] for row in results] == [[ids[1], ids[2], ids[0]], [ids[3], ids[2], ids[0]]]
    top = results[0][0]
    assert top["text"] == chunks[1]["text"] and top["metadata"]["section"] == "B"
    assert json.loads(top["metadata"]["sentence_offsets"]) == [[0, len("The second line has six words.")]]
    assert [r["distance"] for r in results[0]] == sorted(r["distance"] for r in results[0])

    # building again changes nothing, and reopening finds the same data
    store.build_store(chunks, iter(shards), directory=tmp_path, log=lambda *_: None)
    assert store.open_collection(tmp_path).count() == 4
    assert len(store.query(collection, wanted[:1], k=99)[0]) == 4  # k larger than the store is clamped
