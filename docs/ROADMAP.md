# Roadmap

Status as of 2026-12-24. Decision records for each stage are in `DECISIONS.md`, and build briefs are in `docs/briefs/`.

## Phase 1: fact-checker for script claims

| Stage | What | Status | Record |
|---|---|---|---|
| 1 | Setup: Ollama, Gemini, provider layer, notebooks | Done | D1-D8 |
| 2 | Library: Wikipedia NFL articles plus nflverse stat tables, manifest | Done | D9 |
| 3 | Quiz: true, mutated-false and unverifiable claims, split by page, test frozen | Done (test rebuilt once as v2) | D10-D14 |
| 4 | Baseline RAG: chunks, bge-small, Chroma, top 5, prompted verdict | Done | D15 |
| 5 | Better search: BM25, hybrid RRF, page boost, reranker, bge-base | Done (reranker tested and dropped) | D16 |
| 5b | Library gap: current players, name matching, name-variant evals | Done | D17 |
| 6 | Eval harness, citation metrics, calibrated LLM judge, regression gate | Done (pulled forward from the original stage 8) | D18 |
| 7 | Stat tool, source trust, poisoning test | Done, signed off 2026-12-18 (judge sample finishes in 7b) | D19 |
| 7b | Stat coverage from the tables, double-checked script holdout v2 | Done, signed off 2026-12-19 (holdout v2.1 corrects 3 labels) | D20 |
| 8 | Stat coverage round 2 (EPA rates, game lines, records, passer-receiver), fresh holdout v3, fine-tune lab | Part 1 done 2026-12-24, awaiting sign-off (frozen tool 54399d0); holdout v3 and fine-tune lab deferred | D21 |
| 8b | Right row or no row, then the new scripts (holdout v3) | Part 1 built 2026-12-24, frozen and awaiting the lead's fresh-claim test; Part 2 (new scripts) not started | D22 |
| 9 | MCP server inside the script workflow, plus Receipts pages | Planned | |
| End of Phase 1 | Score the frozen test set once, write up results | Planned | |

Changes from the original plan:
- The reranker became part of stage 5.
- The judge moved forward to stage 6. It is calibrated against a code-built answer key (evidence rule v2), not hand labels.
- The regression gate, originally in stage 14, moved into stage 6.
- Stage 5b was added after the Stage 5 review showed that real script claims name current players missing from the library.
- Stage 7b was added after Stage 7: real script claims failed on stat words the tool lacked.
- Stage 8 changed from fine-tunes to coverage round 2. On fresh script claims no setup beat always answering "supported", the misses were coverage, and retrieval already finds 93% of dev evidence in the top 5. Fine-tuning remains as a learning lab.
- Stage 8b was added because live tests showed the tool returned the wrong row when a claim carried a limit the request could not hold.

Labs for the latest stages: `notebooks/07_stat_tool.ipynb`, `07b_stat_coverage.ipynb`, `08_coverage_round2.ipynb` and `08b_right_row.ipynb` (being built in this stage).

## Phase 2: football assistant (public)

| Stage | What |
|---|---|
| 10 | Router, plus rulebook and glossary sources |
| 11 | Live tools: injuries, lines, projections, TD model; answers carry timestamps |
| 12 | Answer rules: facts are answered directly; fantasy and betting get factors only, with a responsible-gambling note |
| 13 | Deploy (site page or Hugging Face Space), with monitoring, tracing and weekly replay |

Open decision: whether the betting-aware assistant lives on the main site or separately.

## Phase 3 (later)

NBA and men's college basketball: same engine, with a new corpus and stat tool.

## Standing rules

- The test set is scored once, at the end of Phase 1. All tuning is done on dev.
- Free local models are the default. The Gemini paid tier is approved for eval runs.
- Each stage ships with a guided-lab notebook that Joseph runs himself.
- Joseph pushes; build sessions commit locally only.
