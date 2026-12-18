# Scorecard: dev (016d68ca7f2f)

- arm: hybrid_page_stat, retrieval source: saved, corpus v2
- model: ollama / llama3.2:3b, claims: 320
- fresh model calls: 0, fresh tokens: 0

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 320 | 0.6186 | 0.6719 | 0.9645 | 0.4460 | 0.4250 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 186 | 0.6183 | 0.9355 | 0.9946 | 0.7603 |
| source_type | stat | 66 | 0.3030 | 0.8485 | 0.9848 | 0.5377 |
| source_type | text | 120 | 0.7917 | 0.9833 | 1.0000 | 0.8827 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 320 | 0.9781 | 0.9885 | 186 | 0.3846 | 0.8506 | 0.5914 | 0.7312 | 0.6719 | 2 |
| source_type:not_found | 40 | 1.0000 | 1.0000 | 0 | n/a | n/a | n/a | n/a | 0.4250 | 0 |
| source_type:stat | 160 | 0.9688 | 0.9787 | 66 | 0.3738 | 0.7143 | 0.4242 | 0.6970 | 0.6750 | 2 |
| source_type:text | 120 | 0.9833 | 0.9929 | 120 | 0.3887 | 0.9153 | 0.6833 | 0.7500 | 0.7500 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.5590 | 0.8950 | 0.6452 |
| source_type:not_found | n/a | n/a | n/a |
| source_type:stat | 0.5794 | 0.7903 | 0.5152 |
| source_type:text | 0.5512 | 0.9496 | 0.7167 |

Cites parsed: 608 tolerant, 607 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 320 |
| n_prefiltered | 0 |
| n_stat_checkable | 305 |
| n_router_invalid | 5 |
| n_with_rows | 124 |
| tool_errors | {'not_found': 46, 'out_of_coverage': 102, 'unknown_stat': 33} |
| router_calls | 336 |
| router_tokens | 195775 |
| claims_citing_stat | 63 |
| n_stat_cites | 64 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 59 |
| n_stat_gold | 120 |
| n_stat_gold_match_shown | 116 |
| n_stat_gold_match_cited | 59 |
| n_stat_gold_correct_and_matched | 40 |
| as_of | 2026-12-18 week 14 |
