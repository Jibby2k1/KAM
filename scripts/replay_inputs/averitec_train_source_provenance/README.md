# AVeriTeC training-source metadata feasibility

AVeriTeC contains real-world claims, fact-checking question–answer annotations, claim dates, source URLs and four author-assigned verdicts. The authors publish separate split files and CC BY-NC 4.0 terms. This private noncommercial audit used the pinned 10,184,813-byte training JSON only. Publisher hosting and license cover the annotation release. Each underlying evidence page would need its own provenance and terms check. [Dataset paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/cd86a30526cd1aff61d6f89f107634e4-Abstract-Datasets_and_Benchmarks.html) · [Publisher documentation and terms](https://github.com/MichSchli/AVeriTeC/blob/7c62d1ec8df3fb560d6efe2b85fa191135636f81/README.md) · [Publisher schema](https://fever.ai/dataset/averitec.html)

| Official training metadata restriction | Rows | Claim/page components | Components also grouped by evidence host |
| --- | ---: | ---: | ---: |
| Conflict/cherrypicking verdict | 195 | 142 | 17 |
| Two distinct extractive answers from distinct pages and hosts | 90 | 66 | 3 |
| Both sources have matching archive URL metadata | 69 | 53 | 2 |
| Both matching captures dated on or before the claim date | 0 | 0 | 0 |

The structural conflict counts exceed the prespecified volume gates of 16 components and eight with matching archive URLs. The largest exact claim/page component contains 472 of 3,068 rows. Joining on any common normalized evidence host instead makes the largest component 2,609 rows and leaves two archive-qualified conflict components. This sensitivity limits any claim of source-independent coverage. Archive date measures capture time. An original source may predate its recorded archive capture. Evidence stance, as-of provenance and span sufficiency require a separate source adjudication.

The temporal admission gate required eight families with the same normalized claim, opposite support/refute verdicts, different recorded dates and cited source pages. One family met it. Different claims with opposite verdicts share a source page in 228 annotation pairs across 19 exact claim/page components. Applying different known dates reduces this to 118 pairs in 13 components. These counts measure source reuse. A same-query revision experiment needs independent evidence of changed state. [Count-only original aggregate](../../../results/general_benchmarks_evidence_loss/ld-averitec-train-source-provenance.json)

The initial schema check stopped on verdict punctuation variants and one blank normalized claim. A locked schema amendment maps the same four established verdict categories and keeps the blank query outside query matching. It preserves the original definitions and thresholds. The acquisition receipt records one pinned training member and zero evidence-page or protected-annotation fetches.

```sh
python3.11 -B scripts/replay_inputs/averitec_train_source_provenance/verify_public.py
```

The verifier checks the protocol, acquisition and amendment commitments, a generated structural fixture, and aggregate arithmetic. To acquire the pinned source for private replay, copy the replay code and protocol files to a restricted directory with no existing acquisition receipt and run `python3.11 -B acquire_train.py`. The acquisition makes a new receipt. With a verified private training member and its receipt present, run `python3.11 -B census.py --train train.private.json --output fresh-aggregate.json` to reproduce the published byte sequence.
