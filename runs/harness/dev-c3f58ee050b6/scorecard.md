# Scorecard: dev (c3f58ee050b6)

- arm: hybrid_page_stat, retrieval source: live, corpus v2
- model: ollama / llama3.2:3b, claims: 320
- fresh model calls: 0, fresh tokens: 0

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 320 | 0.6284 | 0.6750 | 0.9645 | 0.4460 | 0.4500 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 186 | 0.6183 | 0.9355 | 0.9946 | 0.7603 |
| source_type | stat | 66 | 0.3030 | 0.8485 | 0.9848 | 0.5377 |
| source_type | text | 120 | 0.7917 | 0.9833 | 1.0000 | 0.8827 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 320 | 0.9781 | 0.9883 | 186 | 0.3830 | 0.8448 | 0.5968 | 0.7258 | 0.6750 | 4 |
| source_type:not_found | 40 | 1.0000 | 1.0000 | 0 | n/a | n/a | n/a | n/a | 0.4500 | 0 |
| source_type:stat | 160 | 0.9750 | 0.9820 | 66 | 0.3774 | 0.7143 | 0.4394 | 0.6818 | 0.6750 | 4 |
| source_type:text | 120 | 0.9750 | 0.9894 | 120 | 0.3852 | 0.9068 | 0.6833 | 0.7500 | 0.7500 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.5553 | 0.8895 | 0.6452 |
| source_type:not_found | n/a | n/a | n/a |
| source_type:stat | 0.5849 | 0.7903 | 0.5152 |
| source_type:text | 0.5442 | 0.9412 | 0.7167 |

Cites parsed: 599 tolerant, 598 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 320 |
| n_prefiltered | 0 |
| n_stat_checkable | 279 |
| n_router_invalid | 33 |
| n_with_rows | 116 |
| tool_errors | {'not_found': 45, 'out_of_coverage': 96, 'unknown_stat': 22} |
| router_calls | 407 |
| router_tokens | 267561 |
| claims_citing_stat | 59 |
| n_stat_cites | 60 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 54 |
| n_stat_gold | 120 |
| n_stat_gold_match_shown | 107 |
| n_stat_gold_match_cited | 54 |
| n_stat_gold_correct_and_matched | 38 |
| as_of | 2026-12-19 week 14 |
