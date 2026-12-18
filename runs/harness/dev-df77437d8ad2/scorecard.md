# Scorecard: dev (df77437d8ad2)

- arm: hybrid_page_bge-base_v2b, retrieval source: saved, corpus v2
- model: ollama / llama3.2:3b, claims: 320
- fresh model calls: 0, fresh tokens: 0

## Headline

| n | macro F1 | accuracy | recall supported | recall contradicted | recall not_found |
|---|---|---|---|---|---|
| 320 | 0.5575 | 0.6156 | 0.9007 | 0.3813 | 0.4250 |

## Retrieval (eligible claims)

| group | value | n | recall@1 | recall@5 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| overall | all | 186 | 0.6183 | 0.9355 | 0.9946 | 0.7603 |
| source_type | stat | 66 | 0.3030 | 0.8485 | 0.9848 | 0.5377 |
| source_type | text | 120 | 0.7917 | 0.9833 | 1.0000 | 0.8827 |

## Citations

| group | n_claims | validity_claim | validity_cite | n_eligible | precision | recall | right_for_right_reason | accuracy_eligible | accuracy_all | uncited_verdicts |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 320 | 0.9844 | 0.9925 | 186 | 0.3759 | 0.8678 | 0.6237 | 0.7258 | 0.6156 | 1 |
| source_type:not_found | 40 | 1.0000 | 1.0000 | 0 | n/a | n/a | n/a | n/a | 0.4250 | 0 |
| source_type:stat | 160 | 0.9875 | 0.9933 | 66 | 0.3577 | 0.7857 | 0.5000 | 0.6667 | 0.5563 | 1 |
| source_type:text | 120 | 0.9750 | 0.9894 | 120 | 0.3838 | 0.9068 | 0.6917 | 0.7583 | 0.7583 | 0 |

Evidence rule v2 (a cited chunk counts when it states the fact in any wording):

| group | precision_v2 | recall_v2 | right_for_right_reason_v2 |
|---|---|---|---|
| overall | 0.5430 | 0.9171 | 0.6774 |
| source_type:not_found | n/a | n/a | n/a |
| source_type:stat | 0.5447 | 0.8710 | 0.5909 |
| source_type:text | 0.5423 | 0.9412 | 0.7250 |

Cites parsed: 671 tolerant, 669 by the pipeline parser.
