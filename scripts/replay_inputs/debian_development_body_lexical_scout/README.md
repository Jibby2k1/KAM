# Paired Debian published-body lexical scout

The scout ran the original lexical candidate search with the same opaque candidate IDs, same signed as-of synopsis profiles, and same tie order. A separate query lane used alternate wording from the signed package description body. The scorer joined labels after ranking. All 326 verbatim ranked records matched the original lexical scout.

At depth 64, BM25 with trigram reciprocal-rank fusion recovered the associated target at both dates for 83 of 163 body queries and for all 163 matched synthetic queries. Mean token and trigram Dice recovered 69 of 163 body queries at that depth. The figures describe a single development block. Package body and synopsis authorship are shared, and semantic uniqueness remains unreviewed.

```sh
python3.11 -B scripts/replay_inputs/debian_development_body_lexical_scout/verify_aggregate.py
```

The public verifier checks sealed artifacts, paired recall arithmetic, and source input boundaries. Exact source and the frozen lock are present. An authorized exact replay requires the sealed restricted projections and the original lexical and source qualification dependency bundles at their recorded digests. Run `body_scout.py score --result REPLAY_OUTPUT` in an isolated copy of that layout to replay aggregate bytes. Retiming the rank stage creates fresh wall-time measurements. The archive publishes no rank rows, cue text, or identifiers.

[Paired aggregate](../../../results/general_benchmarks_evidence_loss/ld-debian-development-body-lexical-scout.json) · [Original scout](../debian_development_lexical_scout/README.md) · [Signed alternate wording](../debian_translation_en_source_feasibility/README.md)
