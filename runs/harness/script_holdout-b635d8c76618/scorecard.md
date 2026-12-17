# Scorecard: script_holdout (b635d8c76618)

- arm: hybrid_page_bge-base_v2b, retrieval source: saved, corpus v2
- model: gemini / gemini-3.5-flash-lite, claims: 62
- fresh model calls: 0, fresh tokens: 0

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 62 | 0.4977 | 0.7258 | 0.5938 | 0.0000 | 0.9286 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |
| source_type | script | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.7258 | 0 |
| source_type:script | 62 | 1.0000 | 1.0000 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.7258 | 0 |

Cites parsed: 36 tolerant, 36 by the pipeline parser.
