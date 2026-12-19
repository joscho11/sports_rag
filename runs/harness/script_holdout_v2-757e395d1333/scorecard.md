# Scorecard: script_holdout_v2 (757e395d1333)

- arm: hybrid_page_bge-base_v2b, retrieval source: live, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 44
- fresh model calls: 13, fresh tokens: 22297

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 44 | 0.2925 | 0.4318 | 0.3824 | 0.0000 | 1.0000 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |
| source_type | script | 10 | 0.4000 | 0.8000 | 0.9000 | 0.5300 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 44 | 1.0000 | 1.0000 | 10 | 0.3810 | 1.0000 | 0.8000 | 1.0000 | 0.4318 | 0 |
| source_type:script | 44 | 1.0000 | 1.0000 | 10 | 0.3810 | 1.0000 | 0.8000 | 1.0000 | 0.4318 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.7143 | 1.0000 | 0.9000 |
| source_type:script | 0.7143 | 1.0000 | 0.9000 |

Cites parsed: 24 tolerant, 24 by the pipeline parser.
