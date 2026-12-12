# Stage 5 brief: Stage 4 close-out + better retrieval

You are the build session for Stage 5 of `sports_rag`. The project lead (another Claude session) will review your work, and Joseph (the owner) signs off. Joseph must understand every step, so write the notebook in plain language.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `README.md`, `DECISIONS.md` (D1-D15), and `docs/briefs/stage4_baseline_rag.md` first.
- Always use `.venv/Scripts/python`. Bare `python` points to the wrong venv.
- Never push. Commit locally after tests pass. Joseph pushes.
- Never commit secrets, raw data, corpus or article text, caches, or vectors.
- Put scratch in `%TEMP%\cowork_OS\sports_rag\`. Keep notebook cells under 8 minutes. Run long jobs (indexing, re-embedding) as resumable background scripts, and have the notebook only load their results.
- Use the skills `cowork-debugging-playbook` (env/deps) and `cowork-failure-archaeology` (before interpretation). Use Sonnet subagents for retrieval and eval logic, Haiku for routine scripting.
- **Dev only.** Do not read or score `data/evals/test.jsonl`. Its sha256 must stay `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`.
- Do not change `configs/prompts/rag_v1.txt`. Every retrieval arm uses it, so the arms compare only retrieval.

## Part 1: Stage 4 close-out (commit separately first)
1. **not_found precision:** add precision for each label (at least not_found) to the metrics in `src/rag/metrics.py` / `src/evals` and as leaderboard columns. Backfill the Stage 3 and Stage 4 rows from their saved predictions; don't call any model. Gemini's Stage 4 not_found precision should come out to about 0.32.
2. **D15 wording** (edit in place, marking the change as an amendment):
   - Say the 97.5% (118/121) is "among the 186 claims that have Wikipedia evidence."
   - Report the 26 compound sentence+stat claims as their own retrieval group, since a hit there covers only the sentence half.
   - Disclose that the scoped trust rule was motivated by counts taken from dev labels (90 of 139 contradicted claims).
   - Add Gemini's not_found precision.
3. **Leaderboard:** add a `superseded` column (true/false) and flag the old partial n=285 closed-book rows. `src/runs.py` must keep the column on future writes. Update its tests.
4. **Reproducibility:** un-ignore and commit `runs/04_baseline_rag/artifacts/metrics_*.csv` and `retrieval_metrics.csv`. Commit prediction or retrieval CSVs only if they contain no article or chunk text (check first). Add a markdown note above notebook 04 Step 4 saying its output is cleared on purpose so no article text lands in the public repo.
5. pytest passes. Commit: `Stage 4 close-out: label precision, D15 amendments, superseded flag`.

## Part 2: retrieval arms
Every arm uses the same 162,634 chunks (chunk_cfg_hash `154f53317fb6`), the same dev set, top 5 into `rag_v1`, and Gemini. Report recall@1/5/20 and MRR on the 186 evidence claims (with the compound group shown separately), plus Gemini macro F1, accuracy, per-label recall and precision on all 320. One leaderboard row per arm. Stage 4's dense arm is the baseline (0.706 macro F1, 0.651 recall@5).

Retrieval-only metrics need no LLM. **Compute recall for every arm first**, then spend Gemini calls only on arms that change recall@5. Watch the free-tier quota. If you hit it, stop and resume later; don't switch models.

1. **`bm25`:** keyword search over the same chunks (`rank_bm25` or `bm25s`, pinned). Tokenize so names, years and numbers survive (lowercase, keep digits, keep apostrophes in names). Cache the index under `cache/bm25/<chunk_cfg_hash>/`.
2. **`hybrid`:** take the top 50 from dense and the top 50 from BM25 and fuse them with reciprocal rank fusion, `score = sum 1/(60 + rank)`.
3. **`hybrid_page`:** find player or team names in the claim by matching them against page titles (exact and normalized; handle "Jr.", initials and disambiguation suffixes like "(American football)"). If a match is found, rank that page's chunks first using hybrid scores, then fill the rest from the full hybrid list. Report the detection rate, and how often the detected page is the gold page, as a diagnostic only. The gold page must never be used for retrieval.
4. **`hybrid_rerank`:** a cross-encoder `BAAI/bge-reranker-base` (CPU) rescores the top 50 from the best of arms 1-3, keeping the top 5. Report its mean latency per claim.
5. **Chunking sweep (optional, only if 1-4 are done):** try 120 words / 20 overlap and 300 / 60 on the winning arm. Re-embed each as a background resumable job, about 90 minutes each, using the existing cache keys. Skip it and say so if time runs short.
5b. **Bigger embedding model (run after 1-5, retrieval-only first):** embed the Stage 4 chunks (`154f53317fb6`) with `BAAI/bge-base-en-v1.5` as a background resumable job, about 3-4 hours on CPU, using the existing cache-key scheme. Plug it into the winning arm in place of bge-small and compute recall@1/5/20 and MRR with no LLM calls. **Rule:** if recall@5 improves by 3 points or more over the same arm with bge-small, run Gemini once on it. Otherwise record it as "tested, not worth the cost" in D16. Report embed time and cache size. Prune its cache if it loses.
6. **Not-found caution check:** on the winning arm, count how often Gemini says not_found when the gold chunk is in the top 5. If that's 10% or more of those claims, write `rag_v2.txt` with one targeted change, run it once on the winner, and report both versions. Don't iterate on dev more than once.
7. **Llama:** run it on the final winning pipeline only.

CLI: `python -m src.rag.run --split dev --provider gemini --retriever {dense,bm25,hybrid,hybrid_page,hybrid_rerank}`, plus a retrieval-only mode (`--retrieval-only`) that makes no LLM calls. The config_hash must include the retriever, fusion k, candidate depth and reranker model. Reuse `src/rag/metrics.py`, `store.py`, `pipeline.py`, `embed.py` and `src/runs.py`; don't duplicate them.

## Notebook `notebooks/05_retrieval.ipynb`: a guided lab
Joseph runs this notebook cell by cell himself to learn the material, so build it as a lab, not a report. Follow the style of `notebooks/00_lab_foundations.ipynb`.
- **Speed:** every cell runs in seconds. All heavy work (BM25 index, embeddings, reranker scoring over dev, Gemini runs) is precomputed by background scripts, and the notebook only loads the results. Total run time is under 3 minutes.
- **One idea per cell,** with short plain-language markdown above each one.
- **"🔮 Predict" cells** before key results, such as which chunk BM25 ranks first, how much hybrid adds, and whether the reranker beats hybrid. The discussion goes after the output.
- **"🧪 Try it" cells:** an editable claim run live through dense, BM25 and hybrid side by side (top 5 titles and sections); the RRF constant (60 vs 5) and candidate depth; reranker on/off for one claim.
- **Mechanics by hand:** BM25 scoring of one query against 3 chunks, written out term by term (term frequency, inverse document frequency, length normalization) and checked against the library; RRF fusion of two short ranked lists, by hand and then with `src/rag/hybrid.py`.
- **Code tour:** one markdown cell per new file (`bm25.py`, `hybrid.py`, `rerank.py`, run flags), 3-5 lines each, saying what it does and where it is called.
- **"Check yourself" questions** at the end of each section, answered to the project lead in chat. No answers go in the notebook.
- **Public repo:** commit with outputs cleared if any cell prints article or chunk text, plus a top note saying so. Execute a copy in scratch to verify it.
- Charts:
  - a recall@k curve with one line per arm
  - a bar chart of Gemini macro F1 per arm, with the Stage 4 dense bar and the closed-book line
  - latency per arm
  - a fixed/broken count against dense for each arm
- Examples: for the winner, one claim it fixed and one it broke, showing claim, gold and top 5 chunk ids/titles. Leave out article text, and clear any cell that prints chunk text, as in 04.
- Interpretation answering "so what?": which pipeline becomes the default and why, how much of the remaining error is retrieval versus reasoning, and what Stage 6 (the LLM judge / eval harness) should know.
- Run top to bottom, then open every saved PNG and confirm it's readable at normal size.

## Tests
Cover: BM25 on a 5-doc toy corpus (an exact name/year query ranks first), RRF ordering on hand-made lists, page-boost fallback when no name matches, reranker ordering on a fixed tiny example (mark it slow, or mock the model), precision math, and `superseded` handling. Existing tests and the test-hash check must still pass.

## Records and cleanup
- D16 in `DECISIONS.md`: the arms tried with their numbers, the winner and why, what was rejected, Gemini calls used, runtimes, and cache sizes.
- Pin new dependencies in `requirements.txt`.
- Prune `cache/` to the best config plus the latest one.
- Commit: `Stage 5: hybrid retrieval, page boost, reranker`.

## Report back (short)
- Part 1 commit sha
- Per arm: recall@5, MRR, Gemini macro F1
- The winner against Stage 4 (0.706 / 0.651)
- Llama on the winner
- The not_found check result
- Runtimes, cache sizes, Stage 5 commit sha
- Anything unverified or skipped
