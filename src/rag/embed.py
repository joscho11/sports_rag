"""Turn chunk texts and claims into vectors with a small model that runs on this machine's CPU.

Embedding the whole corpus takes hours, so embed_corpus() saves its work in numbered shard files and
never redoes a shard that is already on disk. If a run stops, starting it again carries on.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from src.rag import chunk

ROOT = chunk.ROOT
# Set before sentence_transformers is imported, which happens inside load_model().
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # for claims, not for chunks
MAX_SEQ_LENGTH = 512  # tokens the model reads; anything longer is cut off


def model_slug(model_name=MODEL_NAME):
    return model_name.replace("/", "__")


def embedding_dir(model_name=MODEL_NAME):
    """Where this model's vectors for this chunking setup are kept (gitignored)."""
    return ROOT / "cache" / "embeddings" / f"{model_slug(model_name)}__{chunk.chunk_cfg_hash()}"


def load_model(model_name=MODEL_NAME):
    """Load the embedding model on the CPU. The first call downloads it into cache/huggingface."""
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def embed_texts(model, texts, batch_size=32):
    """Vectors for texts as a float32 array with one unit-length row per text."""
    vectors = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def embed_queries(model, claims):
    """Vectors for claims. The model expects this instruction in front of a search query."""
    return embed_texts(model, [QUERY_PREFIX + claim for claim in claims])


class Encoder:
    """The model as a plain function (texts in, vectors out) that also exposes its tokenizer."""

    def __init__(self, model, batch_size=32):
        self.model, self.batch_size = model, batch_size
        self.tokenizer, self.max_seq_length = model.tokenizer, model.max_seq_length

    def __call__(self, texts):
        return embed_texts(self.model, texts, self.batch_size)


# --- Shards on disk ---------------------------------------------------------

def _save(path, write):
    """Write through a temporary file, so a crash cannot leave half a file behind."""
    temp = path.parent / f"{path.name}.{os.getpid()}.tmp"
    with open(temp, "wb") as file:
        write(file)
    os.replace(temp, path)


def _clock(seconds):
    return f"{int(seconds // 3600):d}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"


def _check_meta(directory, want):
    """Refuse to add to vectors that were made from different chunks or a different model."""
    path = directory / "meta.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for key, value in want.items():
            if old.get(key) != value:
                raise ValueError(f"{path} was made with {key}={old.get(key)!r}, now {value!r}. "
                                 "Use a new directory instead of resuming.")


def truncation_rate(chunks, tokenizer, limit):
    """Share of chunks whose text is longer than limit tokens (the model cuts those short)."""
    over = 0
    for lo in range(0, len(chunks), 4096):
        ids = tokenizer([c["text"] for c in chunks[lo:lo + 4096]], truncation=False,
                        add_special_tokens=True, verbose=False)["input_ids"]
        over += sum(len(one) > limit for one in ids)
    return over / len(chunks) if chunks else None


def embed_corpus(chunks, encode, shard_size=2048, log=print, directory=None, corpus_version=None,
                 model_name=MODEL_NAME):
    """Embed every chunk, saving shard_00000.npy (vectors) and shard_00000.keys.json (chunk ids) per shard.

    chunks: ordered list of chunk dicts. encode(list of texts) returns one vector per text.
    A shard that is already on disk with the right chunk ids is skipped, never recomputed. A shard whose
    ids differ from what is expected raises. meta.json pins the corpus and chunk count, so resuming
    against a changed corpus raises too. Writes stats.json at the end and returns those stats.
    """
    directory = Path(directory or embedding_dir(model_name))
    directory.mkdir(parents=True, exist_ok=True)
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk ids are not unique")
    n_shards = -(-len(ids) // shard_size)
    want = {"model": model_name, "chunk_cfg": chunk.chunk_cfg(), "chunk_cfg_hash": chunk.chunk_cfg_hash(),
            "corpus_version": corpus_version or chunk.corpus_version(), "n_chunks": len(ids),
            "shard_size": shard_size}
    _check_meta(directory, want)

    began, spent, encoded, skipped = time.perf_counter(), 0.0, 0, 0
    for i in range(n_shards):
        lo, hi = i * shard_size, min((i + 1) * shard_size, len(ids))
        npy, keys_file = directory / f"shard_{i:05d}.npy", directory / f"shard_{i:05d}.keys.json"
        if npy.exists() and keys_file.exists():
            if json.loads(keys_file.read_text(encoding="utf-8")) != ids[lo:hi]:
                raise ValueError(f"{keys_file} holds different chunk ids than expected. Use a new directory.")
            vectors = np.load(npy)
            if len(vectors) != hi - lo:
                raise ValueError(f"{npy} has {len(vectors)} rows, expected {hi - lo}.")
            skipped += 1
            note = "skipped, already done"
        else:
            tick = time.perf_counter()
            vectors = np.asarray(encode([c["text"] for c in chunks[lo:hi]]), dtype=np.float32)
            if len(vectors) != hi - lo:
                raise ValueError(f"encode gave {len(vectors)} vectors for {hi - lo} texts.")
            _save(npy, lambda file: np.save(file, vectors))
            _save(keys_file, lambda file: file.write(json.dumps(ids[lo:hi]).encode("utf-8")))  # last: marks it done
            spent += time.perf_counter() - tick
            encoded += hi - lo
            note = "encoded"
        if not (directory / "meta.json").exists():  # written once, when the vector size is first known
            _save(directory / "meta.json", lambda file: file.write(
                json.dumps({**want, "dim": int(vectors.shape[1])}, indent=2).encode("utf-8")))
        rate = encoded / spent if spent else 0.0
        eta = (len(ids) - hi) / rate if rate else 0.0
        log(f"shard {i + 1}/{n_shards} {note} | {hi}/{len(ids)} chunks | elapsed {_clock(time.perf_counter() - began)}"
            f" | {rate:.1f} chunks/s | ETA {_clock(eta)}")

    stats_path = directory / "stats.json"
    old = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    limit = getattr(encode, "max_seq_length", MAX_SEQ_LENGTH)
    cut = old.get("truncation_rate") if old.get("n_chunks") == len(ids) else None
    if cut is None and getattr(encode, "tokenizer", None) is not None:
        cut = truncation_rate(chunks, encode.tokenizer, limit)
    stats = {"n_chunks": len(ids), "n_shards": n_shards, "shards_encoded": n_shards - skipped,
             "shards_skipped": skipped, "encode_seconds": round(spent, 1),
             "encode_seconds_total": round(old.get("encode_seconds_total", 0.0) + spent, 1),
             "chunks_per_second": round(encoded / spent, 2) if spent else None,
             "max_seq_length": limit, "truncation_rate": cut}
    _save(stats_path, lambda file: file.write(json.dumps(stats, indent=2).encode("utf-8")))
    return stats


def read_shards(directory=None):
    """Yield (chunk ids, vectors) for each finished shard, in order."""
    directory = Path(directory or embedding_dir())
    for keys_file in sorted(directory.glob("shard_*.keys.json")):
        npy = keys_file.with_name(keys_file.name.replace(".keys.json", ".npy"))
        yield json.loads(keys_file.read_text(encoding="utf-8")), np.load(npy)
