# Scorecard: dev (6dd5f071339e)

- arm: hybrid_page_stat, retrieval source: saved, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 320
- fresh model calls: 123, fresh tokens: 113139

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 320 | 0.9321 | 0.9500 | 0.9574 | 0.9281 | 1.0000 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 186 | 0.6183 | 0.9355 | 0.9946 | 0.7603 |
| source_type | stat | 66 | 0.3030 | 0.8485 | 0.9848 | 0.5377 |
| source_type | text | 120 | 0.7917 | 0.9833 | 1.0000 | 0.8827 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 320 | 1.0000 | 1.0000 | 186 | 0.6911 | 0.9598 | 0.8871 | 0.9516 | 0.9500 | 0 |
| source_type:not_found | 40 | 1.0000 | n/a | 0 | n/a | n/a | n/a | n/a | 1.0000 | 0 |
| source_type:stat | 160 | 1.0000 | 1.0000 | 66 | 0.7703 | 1.0000 | 0.8182 | 0.8939 | 0.9125 | 0 |
| source_type:text | 120 | 1.0000 | 1.0000 | 120 | 0.6570 | 0.9407 | 0.9250 | 0.9833 | 0.9833 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.9390 | 0.9724 | 0.9355 |
| source_type:not_found | n/a | n/a | n/a |
| source_type:stat | 0.9865 | 0.9355 | 0.8485 |
| source_type:text | 0.9186 | 0.9916 | 0.9833 |

Cites parsed: 312 tolerant, 312 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 320 |
| n_prefiltered | 0 |
| n_stat_checkable | 203 |
| n_router_invalid | 1 |
| n_with_rows | 112 |
| tool_errors | {'not_found': 7, 'out_of_coverage': 70, 'unknown_stat': 14} |
| router_calls | 323 |
| router_tokens | 184331 |
| claims_citing_stat | 107 |
| n_stat_cites | 107 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 100 |
| n_stat_gold | 120 |
| n_stat_gold_match_shown | 101 |
| n_stat_gold_match_cited | 100 |
| n_stat_gold_correct_and_matched | 99 |
| as_of | 2026-12-18 week 14 |
