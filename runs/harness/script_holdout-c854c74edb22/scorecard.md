# Scorecard: script_holdout (c854c74edb22)

- arm: hybrid_page_stat, retrieval source: saved, corpus v2
- model: ollama / llama3.2:3b, claims: 62
- fresh model calls: 3, fresh tokens: 4919

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 62 | 0.4902 | 0.6935 | 0.8750 | 0.0000 | 0.5357 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |
| source_type | script | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 62 | 0.9839 | 0.9910 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.6935 | 0 |
| source_type:script | 62 | 0.9839 | 0.9910 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.6935 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 1.0000 | 1.0000 | 1.0000 |
| source_type:script | 1.0000 | 1.0000 | 1.0000 |

Cites parsed: 111 tolerant, 111 by the pipeline parser.

## Stat tool

| measure | value |
|---|---|
| n_claims | 62 |
| n_prefiltered | 0 |
| n_stat_checkable | 54 |
| n_router_invalid | 6 |
| n_with_rows | 32 |
| tool_errors | {'not_found': 8, 'unknown_stat': 14} |
| router_calls | 69 |
| router_tokens | 40596 |
| claims_citing_stat | 22 |
| n_stat_cites | 23 |
| n_invalid_stat_cites | 0 |
| n_match_stat_cites | 15 |
| n_stat_gold | 21 |
| n_stat_gold_match_shown | 20 |
| n_stat_gold_match_cited | 15 |
| n_stat_gold_correct_and_matched | 15 |
| as_of | 2026-12-18 week 14 |
