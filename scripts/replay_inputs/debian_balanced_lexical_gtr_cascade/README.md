# Discovery-selected lexical to GTR cascade

The CPU replay asked whether cheap query-local lexical signals could route a subset of queries to an already evaluated frozen GTR model. The discovery block alone selected the thresholds. The selected half-budget rule called GTR when the BM25 and trigram winners disagreed. Later labels scored the locked rules after selection.

| Early budget policy | Later dense calls | Later strict successes |
| --- | ---: | ---: |
| Lexical | 0/320 | 35/80 |
| 25% cap | 62/320 | 44/80 |
| 50% cap | 102/320 | 45/80 |
| 75% cap | 260/320 | 48/80 |
| All GTR | 320/320 | 51/80 |

A strict success requires both opposing queries to retrieve their own associated identity at rank one on both dates. The half-budget rule met the later call cap and fell 7.5 points below all GTR. It missed the five-point retention criterion. The paired family bootstrap interval was −11.1 to 0.0 points, conditional on this one block and its role-family grouping. One of 21 components contains 46 of 80 cases. Omitting it reduces the GTR deficit to 5.9 points and the lexical gain from 12.5 to 2.9 points.

The historical component-based latency estimate was 6.31 ms per role query for the cascade and 18.30 ms for GTR. It adds measured component medians using realized call frequencies, without a new end-to-end timing. The retrospective label-aware oracle could solve 58 of 80 pairs at the call cap. It uses correct identities to choose which predictions to retain and serves as a ceiling for the fixed prediction streams.

```sh
python3.11 -B scripts/replay_inputs/debian_balanced_lexical_gtr_cascade/verify_public.py
```

The score and component influence reports separately reproduce byte for byte with their sealed private inputs. The public package contains the archived programs, frozen early selection and aggregate receipts. It contains no raw cues, target IDs, candidate rows, rank traces or scorer labels.

[Locked cascade frontier](../../../results/general_benchmarks_evidence_loss/ld-debian-balanced-lexical-gtr-cascade.json) · [Component sensitivity](../../../results/general_benchmarks_evidence_loss/ld-debian-balanced-lexical-gtr-cascade-component-sensitivity.json) · [Frozen GTR baseline](../debian_balanced_store_dense_scout/README.md)
