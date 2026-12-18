# Scorecard: script_holdout (c646896b6708)

- arm: hybrid_page_bge-base_v2b, retrieval source: saved, corpus v2
- model: ollama / llama3.2:3b, claims: 62
- fresh model calls: 0, fresh tokens: 0

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 62 | 0.4686 | 0.6613 | 0.8125 | 0.0000 | 0.5357 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |
| source_type | script | 1 | 0.0000 | 1.0000 | 1.0000 | 0.3333 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 62 | 0.9839 | 0.9931 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.6613 | 0 |
| source_type:script | 62 | 0.9839 | 0.9931 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.6613 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 1.0000 | 1.0000 | 1.0000 |
| source_type:script | 1.0000 | 1.0000 | 1.0000 |

Cites parsed: 144 tolerant, 142 by the pipeline parser.
