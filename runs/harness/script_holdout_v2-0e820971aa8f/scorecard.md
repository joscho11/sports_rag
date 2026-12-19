# Scorecard: script_holdout_v2 (0e820971aa8f)

- arm: hybrid_page_stat, retrieval source: live, corpus v2
- model: ollama / llama3.2:3b, claims: 44
- fresh model calls: 95, fresh tokens: 103184

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 44 | 0.3617 | 0.6364 | 0.7353 | 0.0000 | 0.5000 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |
| source_type | script | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 44 | 1.0000 | 1.0000 | 10 | 0.2414 | 0.8750 | 0.7000 | 1.0000 | 0.6364 | 0 |
| source_type:script | 44 | 1.0000 | 1.0000 | 10 | 0.2414 | 0.8750 | 0.7000 | 1.0000 | 0.6364 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.5172 | 1.0000 | 0.9000 |
| source_type:script | 0.5172 | 1.0000 | 0.9000 |

Cites parsed: 101 tolerant, 101 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 44 |
| n_prefiltered | 2 |
| n_stat_checkable | 35 |
| n_router_invalid | 4 |
| n_with_rows | 17 |
| tool_errors | {'not_found': 4, 'out_of_coverage': 3, 'unknown_stat': 11} |
| router_calls | 51 |
| router_tokens | 33516 |
| claims_citing_stat | 9 |
| n_stat_cites | 9 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 2 |
| n_stat_gold | 13 |
| n_stat_gold_match_shown | 3 |
| n_stat_gold_match_cited | 2 |
| n_stat_gold_correct_and_matched | 2 |
| as_of | 2026-12-19 week 14 |
