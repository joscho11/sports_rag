# sports_rag

sports_rag, a hands-on RAG + evaluation lab. Products: (1) fact-checker: checks football script claims against stat tables and documents, verdict supported / contradicted / not found with sources; (2) football assistant: direct answers for facts, factors-not-verdicts for fantasy and betting. Roadmap and status: see docs/ROADMAP.md. Data: Wikipedia (CC BY-SA) and nflverse are downloaded by script, never committed; code MIT.

## Learning labs

- `notebooks/00_lab_foundations.ipynb`: guided catch-up lab on the library, the quiz, chunking, embeddings, search and recall@k (Stages 2 to 4; runs in about a minute; saved with outputs, except the cells that print article text, which are cleared).
- `notebooks/06_harness_judge.ipynb`: guided lab on the Stage 6 harness (`python -m src.harness run ...`), citation metrics, the LLM judge and its calibration, and the regression gate (`pytest -m regression`; update the baseline with `python -m src.harness baseline --update --reason ...`).
- `notebooks/07_stat_tool.ipynb`: guided lab on the Stage 7 stat tool, source trust and the poisoning test.
- `notebooks/07b_stat_coverage.ipynb`: guided lab on Stage 7b stat coverage and the script holdout v2.
- `notebooks/08_coverage_round2.ipynb`: guided lab on Stage 8 stat coverage, round 2.
- `notebooks/08b_right_row.ipynb`: lab on Stage 8b, returning the right row or no row (being built in this stage).
