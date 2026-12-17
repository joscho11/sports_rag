# sports_rag

sports_rag, a hands-on RAG + evaluation lab. Products: (1) fact-checker: checks football script claims against stat tables and documents, verdict supported / contradicted / not found with sources; (2) football assistant: direct answers for facts, factors-not-verdicts for fantasy and betting. Roadmap: Phase 1 stages 1-10 fact-checker, Phase 2 stages 11-14 assistant, Phase 3 NBA + men's college basketball. Data: Wikipedia (CC BY-SA) and nflverse are downloaded by script, never committed; code MIT.

## Learning labs

- `notebooks/00_lab_foundations.ipynb`: guided catch-up lab on the library, the quiz, chunking, embeddings, search and recall@k (Stages 2 to 4; runs in about a minute, outputs cleared).
- `notebooks/06_harness_judge.ipynb`: guided lab on the Stage 6 harness (`python -m src.harness run ...`), citation metrics, the LLM judge and its calibration, and the regression gate (`pytest -m regression`; update the baseline with `python -m src.harness baseline --update --reason ...`).
