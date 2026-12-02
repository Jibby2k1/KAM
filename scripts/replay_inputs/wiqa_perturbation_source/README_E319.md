# E319 WIQA source qualification stopped

WIQA supplies all 6,894 official development questions, covering 424 original influence graphs and 77 paragraphs across 23 released process topics. Publisher training has 29,808 questions. We used its rows solely to identify shared sources and suppressed 89,424 answer or option fields before JSON decoding. Publisher dev has 2,298 each of more, less and no effect. The paper describes the perturbed questions as derived from human-annotated influence graphs. A released answer witnesses the benchmark annotation. It may be inferable from question wording or prior knowledge. [Author paper](https://aclanthology.org/D19-1629/) · [Publisher dataset card](https://huggingface.co/datasets/allenai/wiqa/blob/8dda4b5e237452fb939b39326f68ad6607e75ab6/README.md).

| Capacity tier | All publisher dev | After tracked exact-source exclusion |
| --- | ---: | ---: |
| Opposite A/B, same literal process and graph | 14,317 | 11,911 |
| Also same printed effect, options, type and raw path length in 1–3 | 967 | 797 |
| Also equal cause length and ordered polarity cue signature | 84 | 73 |
| Also distinct normalized cue-removed content with ≥0.50 Jaccard | 18 | 16 |
| One retained witness per graph under the fixed split | — | 13 |

The exact component closure connects four dev topics to publisher training through question identity or exact stem. A context-only grouping shows all 23 topics separate from publisher training. The stronger lock leaves 5,566 rows across 19 components. The archived ROPES, SciQ, scoped OpenBookQA and eQASC projections yield zero exact overlap at the registered text keys. The exact audit covers these named source scopes. Comparable paraphrases, unknown training exposures, writer identity and base-model pretraining stay unmeasured.

The fixed one-per-graph witness finds three calibration pairs across two independent components and ten assessment pairs across five components. All 13 pairs are exogenous. The frozen gate needs 12 calibration pairs in at least six components, and 36 assessment pairs in at least twelve components including eight in-paragraph pairs across four components. Even the 18 final candidates before exclusions and split are below the total pair floor. Unrestricted candidate pairs can reuse questions and should never count as independent evidence.

The publisher’s raw nonzero `path_len` values 2, 3 and 4 reproduce the paper’s one-, two- and three-edge frequencies. The original author code treats the path length as node count and counts traversed edges between adjacent nodes. We kept literal registered length 1–3 as the binding calculation and used raw lengths 2–4 only as a source-definition sensitivity. That sensitivity finds three calibration and thirteen assessment witnesses across two and six components, still with zero in-paragraph matched witnesses. Removing the exact-stem links only as a scope sensitivity gives three and twelve witnesses across two and six components and one assessment in-paragraph witness. Neither sensitivity qualifies. Five original dev rows lack a uniquely parseable template. Thirty-six have an exactly matching normalized question in the same context with conflicting labels; the paired search excludes those rows and leaves them in the ordinary publisher-dev denominator. The serialized no-effect class `no_effect` maps to unchanged display text `no effect` and option C in the author's wrapper. [Author path and label definitions](https://github.com/allenai/wiqa-dataset/blob/edeef924188a7caa4493c305209e0b20d20b375c/src/helpers/situation_graph.py).

The official development multiple-choice accuracy denominator remains 6,894. That is a possible separate benchmark with its own locked reader and shortcut controls. The failed mechanism does not warrant running the frozen matched pairing or treating a plain development score as evidence of process use. A future signed-chain consistency study on the publisher’s annotated graph paths would target a different measurable property.

## Custody and independent replay

Three conditional HTTPS GETs took 28,665,045 source bytes inside the 29,000,000-byte ceiling. The dev and topic files match independent file MD5 values from their original ETags. Each fetched object has its own SHA-256, recorded before interpreting rows. The publisher test question object, the ZIP containing it, and the graph-all object were never acquired. Test-partition lines in the small topic metadata table were skipped. The study generates no prompt or individual label deliverable, no trained model and no GPU job. The publisher provides the benchmark for research, and the repository carries Apache-2.0 for its code. The data card does not resolve the separate corpus redistribution license. Only code, protocols and count/hash aggregates are packaged. [Author source routes](https://github.com/allenai/wiqa-dataset/blob/edeef924188a7caa4493c305209e0b20d20b375c/src/helpers/dataset_info.py).

The same private source can be reacquired in a fresh local custody directory under the same frozen publisher ETags and hard byte cap. Use Python 3.11. In addition to E319 source, replay requires the previously authorized original ROPES archive, the E311 verifier source and the exact archived SciQ, OpenBookQA, and eQASC inputs. The safe aggregate specifies their digests. The independent verifier computes breadth-first connectivity and an opposite-label Cartesian enumeration, reproduces all census tiers and checks the graph witness commitment on each of the three scopes.

```bash
sha256sum -c E319_PUBLIC.sha256
umask 077
python3.11 -B acquire_e319.py private-custody
python3.11 -B audit_e319.py \
  --custody private-custody --prior-code "$E311_CODE" \
  --ropes "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" \
  --openbook "$OPENBOOK_PROJECTION" --eqasc "$EQASC_DEV" \
  --output replay-source.safe.json
python3.11 -B verify_e319.py \
  --custody private-custody --prior-code "$E311_CODE" \
  --ropes "$ROPES_ARCHIVE" --sciq "$SCIQ_ARCHIVE" \
  --openbook "$OPENBOOK_PROJECTION" --eqasc "$EQASC_DEV" \
  --output replay-source.safe.json
```
