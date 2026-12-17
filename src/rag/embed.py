"""Turn chunk texts and claims into vectors with a small model that runs on this machine's CPU.

Embedding the whole corpus takes hours, so embed_corpus() saves its work in numbered shard files and
never redoes a shard that is already on disk. If a run stops, starting it again carries on.
"""

import hashlib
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


def embedding_dir(model_name=MODEL_NAME, corpus_version=None):
    """Where this model's vectors for this chunking setup and corpus are kept (gitignored).

    Shards written before corpus versions were part of the name live in <slug>__<chunk_cfg_hash>. That
    folder is still used when its meta.json says it was made from this very corpus.
    """
    version = corpus_version or chunk.corpus_version()
    base = ROOT / "cache" / "embeddings"
    legacy = base / f"{model_slug(model_name)}__{chunk.chunk_cfg_hash()}"
    current = base / f"{legacy.name}__{version[:12]}"
    if not current.exists() and legacy_matches(legacy, version):
        return legacy
    return current


def legacy_matches(directory, corpus_version):
    """True when directory holds a meta.json made from this corpus version."""
    path = Path(directory) / "meta.json"
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8")).get("corpus_version") == corpus_version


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


# --- Content-addressed vector cache ----------------------------------------

def chunk_hash(model_name, text):
    """The cache key of one chunk text for one model. The text includes the title and section prefix."""
    return hashlib.sha256(f"{model_name}\x00{text}".encode("utf-8")).hexdigest()


class VectorCache:
    """Unit vectors keyed by chunk_hash, so a changed corpus only needs its new or edited chunks embedded.

    Stored as append-only segments seg_00000.npy (float32 rows) with seg_00000.hashes.json beside them.
    The hashes file is written last, so a segment without one is a crash leftover and is ignored.
    """

    chunk_hash = staticmethod(chunk_hash)

    def __init__(self, model_name=MODEL_NAME, directory=None):
        self.model_name = model_name
        self.directory = Path(directory or ROOT / "cache" / "embeddings" / "by_hash" / model_slug(model_name))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dim = None
        meta = self.directory / "meta.json"
        if meta.exists():
            old = json.loads(meta.read_text(encoding="utf-8"))
            _check_meta(self.directory, {"model": model_name, "max_seq_length": MAX_SEQ_LENGTH})
            self.dim = old["dim"]
        self._segments, self._where = [], {}
        for hashes_file in sorted(self.directory.glob("seg_*.hashes.json")):
            npy = hashes_file.with_name(hashes_file.name.replace(".hashes.json", ".npy"))
            if not npy.exists():
                continue
            self._register(np.load(npy, mmap_mode="r"), json.loads(hashes_file.read_text(encoding="utf-8")))

    def _register(self, vectors, hashes):
        if len(vectors) != len(hashes):
            raise ValueError(f"segment in {self.directory} has {len(vectors)} rows for {len(hashes)} hashes")
        index = len(self._segments)
        self._segments.append(vectors)
        self._where.update({h: (index, row) for row, h in enumerate(hashes)})

    def __len__(self):
        return len(self._where)

    def known(self, hashes):
        """The set of these hashes that are already stored."""
        return {h for h in hashes if h in self._where}

    def get(self, hashes):
        """A float32 array with one stored vector per hash, in this order. Raises KeyError for an unknown hash."""
        hashes = list(hashes)
        out = np.empty((len(hashes), self.dim or 0), dtype=np.float32)
        for i, h in enumerate(hashes):
            segment, row = self._where[h]
            out[i] = self._segments[segment][row]
        return out

    def add(self, hashes, vectors):
        """Store vectors under their hashes as one new segment. Hashes already stored are skipped."""
        vectors = np.asarray(vectors, dtype=np.float32)
        hashes = list(hashes)
        if len(vectors) != len(hashes):
            raise ValueError(f"{len(vectors)} vectors for {len(hashes)} hashes")
        seen, rows = set(), []
        for i, h in enumerate(hashes):
            if h not in self._where and h not in seen:
                seen.add(h)
                rows.append(i)
        if not rows:
            return 0
        fresh = np.ascontiguousarray(vectors[rows])
        if self.dim is None:
            self.dim = int(fresh.shape[1])
            _save(self.directory / "meta.json", lambda file: file.write(json.dumps(
                {"model": self.model_name, "max_seq_length": MAX_SEQ_LENGTH, "dim": self.dim},
                indent=2).encode("utf-8")))
        elif fresh.shape[1] != self.dim:
            raise ValueError(f"vectors have {fresh.shape[1]} dimensions, the cache holds {self.dim}")
        name = f"seg_{len(self._segments):05d}"
        kept = [hashes[i] for i in rows]
        _save(self.directory / f"{name}.npy", lambda file: np.save(file, fresh))
        _save(self.directory / f"{name}.hashes.json", lambda file: file.write(json.dumps(kept).encode("utf-8")))
        self._register(fresh, kept)
        return len(kept)


def import_shards(cache, shard_dir, chunks):
    """Add the vectors of finished shards to cache, keyed by the hash of each chunk's text.

    chunks must be the same chunks, in the same order, that the shards were made from: every shard's
    chunk ids are checked against them first, and any difference raises before anything is added.
    Returns the number of vectors added (those the cache already had are skipped).
    """
    shard_dir = Path(shard_dir)
    meta = shard_dir / "meta.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("model") != cache.model_name:
        raise ValueError(f"{shard_dir} was made with a different model than the cache ({cache.model_name})")
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    key_files = sorted(shard_dir.glob("shard_*.keys.json"))
    at = 0
    for keys_file in key_files:
        keys = json.loads(keys_file.read_text(encoding="utf-8"))
        if keys != ids[at:at + len(keys)]:
            raise ValueError(f"{keys_file} does not match the chunks at positions {at}-{at + len(keys)}. "
                             "Import needs the chunks the shards were made from, in the same order.")
        at += len(keys)
    if at != len(ids):
        raise ValueError(f"shards hold {at} chunks, expected {len(ids)}")
    added, at = 0, 0
    for keys, vectors in read_shards(shard_dir):
        if len(vectors) != len(keys):
            raise ValueError(f"a shard in {shard_dir} has {len(vectors)} rows for {len(keys)} ids")
        hashes = [chunk_hash(cache.model_name, c["text"]) for c in chunks[at:at + len(keys)]]
        at += len(keys)
        missing = [i for i, h in enumerate(hashes) if h not in cache._where]
        if missing:
            added += cache.add([hashes[i] for i in missing], vectors[missing])
    return added


def verify_sample(cache, encode, chunks, n=20, seed=0):
    """Re-encode n random chunks and compare with their cached vectors. Returns the lowest cosine.

    Raises when any cosine is 0.999 or lower, which means the cache does not hold this model's vectors.
    """
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(chunks), size=min(n, len(chunks)), replace=False)
    texts = [chunks[i]["text"] for i in picked]
    cached = cache.get([chunk_hash(cache.model_name, t) for t in texts])
    fresh = np.asarray(encode(texts), dtype=np.float32)
    cosines = np.sum(cached * fresh, axis=1) / (np.linalg.norm(cached, axis=1) * np.linalg.norm(fresh, axis=1))
    worst = float(cosines.min())
    if worst <= 0.999:
        raise ValueError(f"cached vectors disagree with a fresh encode (lowest cosine {worst:.5f})")
    return worst


def truncation_rate(chunks, tokenizer, limit):
    """Share of chunks whose text is longer than limit tokens (the model cuts those short)."""
    over = 0
    for lo in range(0, len(chunks), 4096):
        ids = tokenizer([c["text"] for c in chunks[lo:lo + 4096]], truncation=False,
                        add_special_tokens=True, verbose=False)["input_ids"]
        over += sum(len(one) > limit for one in ids)
    return over / len(chunks) if chunks else None


def embed_corpus(chunks, encode, shard_size=2048, log=print, directory=None, corpus_version=None,
                 model_name=MODEL_NAME, cache=None):
    """Embed every chunk, saving shard_00000.npy (vectors) and shard_00000.keys.json (chunk ids) per shard.

    chunks: ordered list of chunk dicts. encode(list of texts) returns one vector per text.
    A shard that is already on disk with the right chunk ids is skipped, never recomputed. A shard whose
    ids differ from what is expected raises. meta.json pins the corpus and chunk count, so resuming
    against a changed corpus raises too. Writes stats.json at the end and returns those stats.

    With a VectorCache, each new shard encodes only the texts the cache lacks (once per distinct text),
    stores them in the cache straight away, and takes the shard's vectors from the cache.
    """
    directory = Path(directory or embedding_dir(model_name, corpus_version))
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
    reused, enc_seconds = 0, 0.0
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
            if cache is None:
                vectors = np.asarray(encode([c["text"] for c in chunks[lo:hi]]), dtype=np.float32)
                if len(vectors) != hi - lo:
                    raise ValueError(f"encode gave {len(vectors)} vectors for {hi - lo} texts.")
                new = hi - lo
            else:
                hashes = [cache.chunk_hash(model_name, c["text"]) for c in chunks[lo:hi]]
                stored = cache.known(hashes)
                todo = {}  # dict keeps first-seen order and drops repeated texts inside the shard
                for h, c in zip(hashes, chunks[lo:hi]):
                    if h not in stored and h not in todo:
                        todo[h] = c["text"]
                new = len(todo)
                if todo:
                    began_encode = time.perf_counter()
                    fresh = np.asarray(encode(list(todo.values())), dtype=np.float32)
                    if len(fresh) != new:
                        raise ValueError(f"encode gave {len(fresh)} vectors for {new} texts.")
                    cache.add(list(todo), fresh)
                    enc_seconds += time.perf_counter() - began_encode
                reused += hi - lo - new
                vectors = cache.get(hashes)
            _save(npy, lambda file: np.save(file, vectors))
            _save(keys_file, lambda file: file.write(json.dumps(ids[lo:hi]).encode("utf-8")))  # last: marks it done
            spent += time.perf_counter() - tick
            encoded += new
            note = "encoded" if cache is None else f"encoded {new}, reused {hi - lo - new}"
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
    measured = encoded / enc_seconds if cache is not None and enc_seconds else None
    measured = measured or old.get("encode_rate_measured")
    stats = {"n_chunks": len(ids), "n_shards": n_shards, "shards_encoded": n_shards - skipped,
             "shards_skipped": skipped, "encode_seconds": round(spent, 1),
             "encode_seconds_total": round(old.get("encode_seconds_total", 0.0) + spent, 1),
             "chunks_per_second": round(encoded / spent, 2) if spent else None,
             "max_seq_length": limit, "truncation_rate": cut,
             "chunks_reused": reused, "chunks_encoded": encoded,
             "encode_rate_measured": round(measured, 2) if measured else None,
             "reused_estimated_seconds_saved": round(reused / measured, 1) if measured else None}
    _save(stats_path, lambda file: file.write(json.dumps(stats, indent=2).encode("utf-8")))
    return stats


def read_shards(directory=None):
    """Yield (chunk ids, vectors) for each finished shard, in order."""
    directory = Path(directory or embedding_dir())
    for keys_file in sorted(directory.glob("shard_*.keys.json")):
        npy = keys_file.with_name(keys_file.name.replace(".keys.json", ".npy"))
        yield json.loads(keys_file.read_text(encoding="utf-8")), np.load(npy)
