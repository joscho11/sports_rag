# Scorecard: script_holdout (c836a2c7f1e4)

- arm: hybrid_page_stat, retrieval source: live, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 62
- fresh model calls: 94, fresh tokens: 96518

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 62 | 0.7153 | 0.8548 | 0.8750 | 0.5000 | 0.8571 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |
| source_type | script | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.8548 | 0 |
| source_type:script | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.8548 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 1.0000 | 1.0000 | 1.0000 |
| source_type:script | 1.0000 | 1.0000 | 1.0000 |

Cites parsed: 35 tolerant, 35 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 62 |
| n_prefiltered | 0 |
| n_stat_checkable | 39 |
| n_router_invalid | 0 |
| n_with_rows | 30 |
| tool_errors | {'unknown_stat': 9} |
| router_calls | 63 |
| router_tokens | 40701 |
| claims_citing_stat | 26 |
| n_stat_cites | 27 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 15 |
| n_stat_gold | 21 |
| n_stat_gold_match_shown | 15 |
| n_stat_gold_match_cited | 15 |
| n_stat_gold_correct_and_matched | 15 |
| as_of | 2026-12-19 week 14 |
