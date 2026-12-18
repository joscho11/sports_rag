# Scorecard: script_holdout (86a05578ebbf)

- arm: hybrid_page_stat, retrieval source: saved, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 62
- fresh model calls: 82, fresh tokens: 70607

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 62 | 0.6526 | 0.7903 | 0.6875 | 0.5000 | 0.9286 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |
| source_type | script | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.7903 | 0 |
| source_type:script | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.7903 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 1.0000 | 1.0000 | 1.0000 |
| source_type:script | 1.0000 | 1.0000 | 1.0000 |

Cites parsed: 36 tolerant, 36 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 62 |
| n_prefiltered | 0 |
| n_stat_checkable | 37 |
| n_router_invalid | 0 |
| n_with_rows | 19 |
| tool_errors | {'not_found': 2, 'unknown_stat': 16} |
| router_calls | 63 |
| router_tokens | 36059 |
| claims_citing_stat | 17 |
| n_stat_cites | 18 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 13 |
| n_stat_gold | 21 |
| n_stat_gold_match_shown | 13 |
| n_stat_gold_match_cited | 13 |
| n_stat_gold_correct_and_matched | 13 |
| as_of | 2026-12-18 week 14 |
