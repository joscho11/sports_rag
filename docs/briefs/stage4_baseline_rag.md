# Stage 4 brief: baseline RAG

You are the build session for Stage 4 of `sports_rag`. The project lead (another Claude session) reviews your work, and Joseph, the owner, signs off. Joseph must understand every step, so write the notebook in plain language.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `README.md` and `DECISIONS.md` (D1-D14) first.
- Always use `.venv/Scripts/python`. Bare `python` points to the wrong venv.
- Never push. Commit locally once tests pass. Joseph pushes.
- Never commit secrets, raw data, corpus text, caches or vectors. `data/raw/` and `cache/` stay git-ignored.
- Put scratch in `%TEMP%\cowork_OS\sports_rag\`.
- Keep notebook cells under 8 minutes each. Run long jobs (embedding) as resumable background scripts, and have the notebook only load their results.
- Use the skills `cowork-debugging-playbook` (env or dependency issues) and `cowork-failure-archaeology` (before writing interpretation). Use Haiku subagents for routine scripting and Sonnet for retrieval and eval logic.
- Do not touch `data/evals/test.jsonl` or score anything on test. Stage 4 works on **dev** only.

## Step 0: finish the closed-book baseline
Gemini's free quota ran out at 303 of 320 dev claims. Rerun `.venv/Scripts/python -m src.evals.run baseline` so it completes dev and `script_holdout.jsonl`. Re-execute `notebooks/03_evals.ipynb`. If the quota runs out again, stop and report.

## Goal
Build the first real RAG pipeline and measure two things on dev:
1. **Retrieval:** does search find the article piece that proves or disproves the claim?
2. **Verdict:** how much do the models improve over closed-book when given those pieces?

## Build
1. **Chunking** (`src/rag/chunk.py`): fixed windows of about 200 words with 40 words of overlap, split within sections. Prefix each chunk with `"<title> > <section>: "`. Keep metadata: chunk_id, page title, section, source_tier, fame_tier, era, revision_id, and the character offsets of each sentence. Hash the chunk config into `chunk_cfg_hash`.
2. **Embeddings** (`src/rag/embed.py`, `scripts/embed_corpus.py`): `BAAI/bge-small-en-v1.5` through sentence-transformers on CPU. Use bge's query instruction prefix for claims. Run in batches, write shards to `cache/embeddings/<model>__<chunk_cfg_hash>/`, skip finished shards on restart, and never recompute an existing key. Run it in the background and log progress.
3. **Vector store** (`src/rag/store.py`): Chroma persisted in `cache/vector/<model>__<chunk_cfg_hash>/`, with cosine distance. Store the metadata above.
4. **Retrieve and answer** (`src/rag/pipeline.py`): embed the claim, pull the top 20, and pass the top 5 into `configs/prompts/rag_v1.txt`. Reuse `src/llm.py` (`complete`) for Gemini and llama. Reuse the closed-book output parsing and the three labels. The prompt tells the model to judge only from the given chunks, cite chunk ids, and answer not_found when the chunks don't settle the claim. Include the source-trust rule (stat table > record book > Wikipedia; one tier-3 source alone cannot contradict) and the compound rule from D13.
5. **CLI:** `python -m src.rag.run --split dev --provider {gemini,ollama}`. It writes leaderboard rows through `src/runs.py`, with a `config_hash` covering the chunk config, embedding model, k and prompt version.

## Metrics (dev)
- **Retrieval:** a retrieved chunk counts as a hit if it contains a gold evidence sentence. Report recall@1, @5 and @20, plus MRR. Claims with no gold sentence (not_found) are excluded from retrieval metrics, and the count is reported.
- **Verdict:** accuracy, macro F1 (primary), and recall per label, each beside its closed-book row.
- **Breakdowns:** by source_type (stat vs text), by fame_tier x era, and by label.
- **Expected weak spot:** stat claims depend on Wikipedia text until the stat tool arrives in Stage 7. Report this, don't fix it.

## Notebook `notebooks/04_baseline_rag.ipynb`
Plain-language markdown before each step: what a chunk is, what an embedding is, what the vector store does, and what recall@k means.
- Corpus and chunk counts, with a chunk-length histogram.
- Three real examples, each showing the claim, the gold sentence and the top 5 chunks: one hit, one miss, and one where retrieval hit but the verdict was wrong.
- Charts: recall@k curve; RAG vs closed-book macro F1 per model; RAG minus closed-book by fame x era (heatmap); per-label recall.
- An interpretation that answers "so what?": did retrieval help, where did it fail (retrieval miss vs reasoning miss), and what Stage 5 (chunking/hybrid/reranking) should target first.
- Run it top to bottom, then open every saved chart PNG and confirm it's readable (no clipped labels or overlap).

## Tests
Add tests for: chunk overlap and prefix; `chunk_cfg_hash` stability; embed resume skipping finished shards; hit detection against a gold sentence; and recall@k/MRR on a tiny hand-made example. Keep `test.jsonl`'s hash check passing.

## Records
- Add D15 to `DECISIONS.md`: the configuration, dev results for both models, cache size, embedding runtime, and known gaps.
- Add new dependencies (sentence-transformers, chromadb, any others) to `requirements.txt` with pinned versions.
- Keep only the cache for the best run plus the latest one.

## Done when
- pytest passes, and 04 runs top to bottom with every chart checked.
- Leaderboard has RAG dev rows for Gemini and llama next to closed-book.
- One local commit: `Stage 4: baseline RAG (chunk, embed, Chroma, top-5)`.
- Report back briefly: retrieval numbers, verdict numbers vs closed-book for both models, the biggest failure pattern, runtime, cache size, commit sha, and anything unverified.
