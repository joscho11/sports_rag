"""Re-order retrieved chunks with a cross-encoder, which reads the claim and a chunk together.

Every score is appended to a file under cache/rerank/ with the seconds it took, so an interrupted
run resumes and latency is still known for scores that come from the file.
"""

import json
import time

from src.evals import core
from src.rag import chunk, embed  # embed points HF_HOME at cache/huggingface before the model library loads

MODEL_NAME = "BAAI/bge-reranker-base"
MAX_LENGTH = 512  # tokens of claim plus chunk; anything longer is cut off
BATCH_SIZE = 16


def cache_path():
    """Chunk ids only mean the same text for one corpus and chunking setup, so both are in the name."""
    name = f"{embed.model_slug(MODEL_NAME)}__{MAX_LENGTH}__{chunk.chunk_cfg_hash()}__{chunk.corpus_version()[:12]}"
    return chunk.ROOT / "cache" / "rerank" / f"{name}.jsonl"


def load_model():
    from sentence_transformers import CrossEncoder  # slow import, so only when needed
    return CrossEncoder(MODEL_NAME, device="cpu", max_length=MAX_LENGTH)


class Reranker:
    def __init__(self, get_chunks, model=None, path=None):
        """get_chunks(ids) returns the chunk dicts in that order. The model is loaded on the first real score."""
        self.get_chunks, self.model, self.path = get_chunks, model, path or cache_path()
        self.cache = {}  # (claim hash, chunk id) -> (score, seconds)
        text = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
        for line in text.splitlines():
            try:
                claim, cid, score, seconds = json.loads(line)
            except ValueError:  # a line cut short by a killed run
                continue
            self.cache[claim, cid] = score, seconds
        self._separator = "\n" if text and not text.endswith("\n") else ""
        self.pairs_scored, self.seconds_scoring = 0, 0.0

    def _score(self, claim, text, ids):
        self.model = self.model or load_model()
        pairs = [(text, found["text"]) for found in self.get_chunks(ids)]
        tick = time.perf_counter()
        scores = self.model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        spent = time.perf_counter() - tick
        self.pairs_scored += len(ids)
        self.seconds_scoring += spent
        new = {(claim, cid): (float(score), spent / len(ids)) for cid, score in zip(ids, scores)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(self._separator + "".join(json.dumps([*key, *value]) + "\n" for key, value in new.items()))
        self._separator = ""
        self.cache.update(new)

    def rerank(self, text, ids):
        """(ids best first, seconds the model needed for these pairs). Equal scores keep their input order."""
        claim = core.sha(text)
        missing = [cid for cid in ids if (claim, cid) not in self.cache]
        if missing:
            self._score(claim, text, missing)
        found = [self.cache[claim, cid] for cid in ids]
        order = sorted(range(len(ids)), key=lambda i: -found[i][0])
        return [ids[i] for i in order], sum(seconds for _, seconds in found)

    def mean_latency(self):
        """Mean model seconds per claim over every claim ever scored into the cache file, or None."""
        per_claim = {}
        for (claim, _), (_, seconds) in self.cache.items():
            per_claim[claim] = per_claim.get(claim, 0.0) + seconds
        return sum(per_claim.values()) / len(per_claim) if per_claim else None
