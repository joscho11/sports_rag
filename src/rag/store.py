"""Keep chunk vectors in a local Chroma database and search them.

build_store() copies the saved shard vectors into the database next to each chunk's text and metadata.
query() takes claim vectors and returns the nearest chunks, closest first.
"""

import chromadb

from src.rag import chunk, embed

COLLECTION = "chunks"
SETTINGS = chromadb.Settings(anonymized_telemetry=False)


def vector_dir():
    """Where the Chroma database for this model and chunking setup lives (gitignored)."""
    return chunk.ROOT / "cache" / "vector" / f"{embed.model_slug()}__{chunk.chunk_cfg_hash()}"


def _open(directory):
    """(client, collection) for the database in directory, created if it is new."""
    client = chromadb.PersistentClient(path=str(directory or vector_dir()), settings=SETTINGS)
    # embedding_function=None: we always pass our own vectors, so Chroma must never embed anything itself.
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"},
                                                 embedding_function=None)
    return client, collection


def open_collection(directory=None):
    """Open the database (creating it if it is new). Distance is cosine: 0 is identical, 1 is unrelated."""
    return _open(directory)[1]


def build_store(chunks, shard_reader, directory=None, batch=2048, log=print):
    """Load the vectors from shard_reader (yielding (chunk ids, vectors)) into Chroma with their chunks.

    Safe to run again: if the database already holds every chunk it does nothing, and after an
    interrupted run it only adds the chunks it is missing. Returns the collection.
    """
    by_id = {c["metadata"]["chunk_id"]: c for c in chunks}
    client, collection = _open(directory)
    if collection.count() == len(by_id):
        log(f"store already holds {len(by_id)} chunks, nothing to do")
        return collection
    batch = min(batch, client.get_max_batch_size())
    done = 0
    for keys, vectors in shard_reader:
        have = {found for lo in range(0, len(keys), batch)
                for found in collection.get(ids=keys[lo:lo + batch], include=[])["ids"]}
        todo = [i for i, key in enumerate(keys) if key not in have]
        for lo in range(0, len(todo), batch):
            rows = todo[lo:lo + batch]
            picked = [by_id[keys[i]] for i in rows]
            collection.upsert(ids=[keys[i] for i in rows], embeddings=vectors[rows],
                              documents=[c["text"] for c in picked], metadatas=[c["metadata"] for c in picked])
        done += len(keys)
        log(f"store {done}/{len(by_id)} chunks ({len(todo)} added from this shard)")
    if collection.count() != len(by_id):
        raise ValueError(f"store holds {collection.count()} chunks, expected {len(by_id)}")
    return collection


def query(collection, vectors, k):
    """The k nearest chunks for each query vector: a list (one per vector) of [{chunk_id, text, metadata, distance}]."""
    k = min(k, collection.count())
    found = collection.query(query_embeddings=vectors, n_results=k, include=["documents", "metadatas", "distances"])
    return [[{"chunk_id": cid, "text": text, "metadata": meta, "distance": dist}
             for cid, text, meta, dist in zip(*row)]
            for row in zip(found["ids"], found["documents"], found["metadatas"], found["distances"])]


def get_chunks(collection, ids):
    """The chunks with these ids, in this order, shaped like query() results (distance is None)."""
    found = collection.get(ids=list(ids), include=["documents", "metadatas"])
    by_id = {cid: {"chunk_id": cid, "text": text, "metadata": meta, "distance": None}
             for cid, text, meta in zip(found["ids"], found["documents"], found["metadatas"])}
    return [by_id[cid] for cid in ids]


def assert_matches_corpus(collection):
    """Raise when the Chroma collection was not built from the current corpus (the chunk counts differ).

    The Chroma store was built from the first corpus only, so a larger corpus needs the shard-based search.
    """
    have, want = collection.count(), chunk.chunk_count()
    if have != want:
        raise RuntimeError(f"the Chroma store holds {have} chunks but the current corpus has {want}. "
                           "It was built from the v1 corpus: set SPORTS_RAG_CORPUS=v1 to use it.")
