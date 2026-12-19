# Scorecard: script_holdout_v2 (88ba4310c941)

- arm: hybrid_page_stat, retrieval source: live, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 44
- fresh model calls: 57, fresh tokens: 67329

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 44 | 0.3819 | 0.5682 | 0.5588 | 0.0000 | 1.0000 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |
| source_type | script | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 44 | 1.0000 | 1.0000 | 10 | 0.3810 | 1.0000 | 0.8000 | 1.0000 | 0.5682 | 0 |
| source_type:script | 44 | 1.0000 | 1.0000 | 10 | 0.3810 | 1.0000 | 0.8000 | 1.0000 | 0.5682 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.7143 | 1.0000 | 0.9000 |
| source_type:script | 0.7143 | 1.0000 | 0.9000 |

Cites parsed: 25 tolerant, 25 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 44 |
| n_prefiltered | 2 |
| n_stat_checkable | 20 |
| n_router_invalid | 0 |
| n_with_rows | 13 |
| tool_errors | {'not_found': 1, 'unknown_stat': 6} |
| router_calls | 42 |
| router_tokens | 26861 |
| claims_citing_stat | 11 |
| n_stat_cites | 12 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 4 |
| n_stat_gold | 13 |
| n_stat_gold_match_shown | 3 |
| n_stat_gold_match_cited | 3 |
| n_stat_gold_correct_and_matched | 3 |
| as_of | 2026-12-19 week 14 |
