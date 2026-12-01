# Debian candidate ceilings across two development blocks

This retrospective used the sealed lexical, dense and hybrid rank lists from both candidate-profile variants. Combining all six lists at depth 64 per list recovered 131 of 163 discovery pairs and 143 of 190 family-purged later pairs at both dates. The median union widths were 147 and 155. At depth 128 per list the ceilings were 138 and 151 pairs, with median widths of 293 and 300. Each ceiling concerns a ranker or oracle confined to the respective candidate union.

The assessed target identities are distinct within each block and paired across dates. The 163 discovery cases contain 70 distinct normalized body cues, and the 190 later cases contain 144. A deterministic singleton selector with the same candidate inventory and scope at each cutoff can choose at most one associated identity for each normalized cue. A store whose membership varies by episode provides additional information.

The blocks share 37,230 catalogue candidate IDs. Their assessed cases, associated targets, exact normalized cue types, effective captures and registered target/sham families are disjoint. Descriptive field-availability slices preserve the association-only label. The same metadata source supplied the wording and candidate profiles, and semantic uniqueness remains unreviewed.

```sh
python3.11 -B scripts/replay_inputs/debian_metadata_cross_block_retrospective/verify_public.py
```

The public verifier checks the nested original aggregate against its exact readback checksum, then checks the released counts and scope. The retrospective source is archived. A raw replay requires the private sealed inputs, and the public archive contains no cues, candidate identifiers, ranks or source records.

[Ceilings, overlap, and concordance](../../../results/general_benchmarks_evidence_loss/ld-debian-metadata-cross-block-ceilings.json) · [Discovery](../debian_metadata_augmented_scout/README.md) · [Later replication](../debian_metadata_late_replication/README.md)
