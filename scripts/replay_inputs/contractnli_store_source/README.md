# Annotated natural evidence for a two-store routing study

ContractNLI provides 17 fixed hypotheses, document-level entailment, contradiction and absent-mention annotations, and publisher evidence intervals. The training source contains **423** separate contracts. A normalized text, source location and shingle-family join retained **414** source families. This is a benchmark source check. [Publisher specification and license](https://stanfordnlp.github.io/contract-nli/) · [Primary paper](https://aclanthology.org/2021.findings-emnlp.164/)

Geometry requires one unique 24–192-token evidence span and two disjoint equal-length donors outside all annotated evidence and at least 32 tokens away from the witness. Three rules were measured on the publisher training member.

| Donor geometry | Candidate families | Entailment | Contradiction | Balanced maximum per label |
| --- | ---: | ---: | ---: | ---: |
| Equal-token windows from untouched text | 358 | 345 | 257 | 179 |
| Whole spans of exactly the same width | 34 | 29 | 10 | 10 |
| Whole spans plus up to two neighboring tokens | 166 | 145 | 50 | 50 |
| Whole spans plus up to four neighboring tokens | 235 | 212 | 81 | 81 |
| Whole spans plus up to eight neighboring tokens | 292 | 270 | 128 | 128 |

The union includes families eligible for both labels. The last row passes the stated source geometry floor of 28 independent families per class. Independent review must still establish that both selected donors are irrelevant to the target claim and that the witness is sufficient. Benchmark labels, witness documents and reader outcomes remain unopened on the publisher development and test splits. This source audit contains no model scores. [Initial aggregate](../../../results/general_benchmarks_evidence_loss/ld-contractnli-store-source-geometry.json) · [Bounded donor aggregate](../../../results/general_benchmarks_evidence_loss/ld-contractnli-complete-donor-source.json)

The download used two authenticated HTTPS ranges totaling **1,798,287** bytes from the 65,362,913-byte publisher archive. It fetched the ZIP directory and the compressed training member. Validation used the archive's CRC plus the archived SHA-256 pins. The source copyright remains with the publisher and original sources, under the distribution's CC BY 4.0 license. A raw replay can reconstruct the training member with `read_ranges.py` using ranges `65231841–65362912` and `776011–2443225`. Both CPU runners take the reconstructed training member, pinned tokenizer and fresh JSON output path. [Acquisition](acquisition-receipt.json) · [Initial design](protocol.json) · [Bounded donor design](bounded-protocol.json)

Run `python3.11 -B scripts/replay_inputs/contractnli_store_source/verify_public.py` from the repository root for the aggregate verification. The public package carries no document text, hypotheses, spans, individual outcomes or source identifiers.
