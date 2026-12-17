"""Keyword (BM25) search over the same chunk texts the embedding arm searches.

The index is built once and kept in cache/bm25/<chunk_cfg_hash>__<corpus version>/ together with the chunk ids in index order.
"""

import json
import re
import unicodedata

import bm25s
import numpy as np

from src.rag import chunk

TOKENIZER_VERSION = "1"  # bump when tokenize() changes, so an old index is rebuilt
PARAMS = {"method": "lucene", "k1": 1.5, "b": 0.75}
TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
APOSTROPHES = str.maketrans({c: "'" for c in "‘’ʻʼ`´"})
POSSESSIVE = re.compile(r"'s\b")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")  # so "3,167" and "3167" are the same token


def fold(text):
    """Lowercase, straight apostrophes, no accents, no possessive "'s", no thousands commas."""
    # Apostrophes first: NFKD turns the acute accent into a space plus a combining mark.
    text = text.translate(APOSTROPHES)
    if not text.isascii():
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return THOUSANDS.sub("", POSSESSIVE.sub("", text.lower()))


def tokenize(text):
    """Word and number tokens. An apostrophe inside a word stays (o'brien); no stopwords are removed."""
    return TOKEN.findall(fold(text))


def index_dir():
    """The folder of this corpus's index. An index saved before corpus versions were part of the name is
    used when its meta.json says it was made from this very corpus."""
    legacy = chunk.ROOT / "cache" / "bm25" / chunk.chunk_cfg_hash()
    current = legacy.parent / f"{legacy.name}__{chunk.corpus_version()[:12]}"
    meta = legacy / "meta.json"
    if (not current.exists() and meta.exists()
            and json.loads(meta.read_text(encoding="utf-8")).get("corpus_version") == chunk.corpus_version()):
        return legacy
    return current


class Index:
    def __init__(self, model, ids):
        self.model, self.ids = model, ids
        self.position = {cid: i for i, cid in enumerate(ids)}

    def _all_scores(self, text):
        return self.model.get_scores_from_ids(self.model.get_tokens_ids(tokenize(text)))

    def scores(self, text, ids):
        """BM25 score of the claim against each of the given chunk ids, in that order."""
        return self._all_scores(text)[[self.position[cid] for cid in ids]]

    def search(self, texts, k):
        """For each text the ids of its k best chunks, best first. Chunks sharing no word are never returned."""
        out = []
        for text in texts:
            scores = self._all_scores(text)
            n = min(k, len(scores))
            cut = np.partition(scores, len(scores) - n)[len(scores) - n]
            found = np.flatnonzero((scores >= cut) & (scores > 0))  # keeps every tie at the cut
            best = found[np.lexsort((found, -scores[found]))][:n]  # ties go to the earlier chunk
            out.append([self.ids[i] for i in best])
        return out


def build(chunks):
    """Index from an iterable of chunk dicts (read once, so a generator is fine)."""
    vocab, docs, ids = {}, [], []
    for one in chunks:
        ids.append(one["metadata"]["chunk_id"])
        # Token ids instead of strings: tens of millions of separate strings would not fit comfortably.
        docs.append([vocab.setdefault(token, len(vocab)) for token in tokenize(one["text"])])
    model = bm25s.BM25(**PARAMS)
    model.index(bm25s.tokenization.Tokenized(ids=docs, vocab=vocab), show_progress=False)
    return Index(model, ids)


def _meta():
    return {"corpus_version": chunk.corpus_version(), "chunk_cfg_hash": chunk.chunk_cfg_hash(),
            "tokenizer_version": TOKENIZER_VERSION, "bm25s": bm25s.__version__, **PARAMS}


def load_or_build(pages=None, directory=None):
    """The cached index for this corpus, built (and saved) first if it is missing or out of date."""
    directory = directory or index_dir()
    meta_path, want = directory / "meta.json", _meta()
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) == want:
        ids = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
        return Index(bm25s.BM25.load(directory, show_progress=False), ids)
    index = build(chunk.iter_chunks(pages or chunk.load_pages()))
    directory.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)  # written last, so a half-saved index is never loaded
    index.model.save(directory, show_progress=False)
    (directory / "ids.json").write_text(json.dumps(index.ids), encoding="utf-8")
    meta_path.write_text(json.dumps(want), encoding="utf-8")
    return index
