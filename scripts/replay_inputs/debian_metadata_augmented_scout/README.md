# Signed as-of candidate metadata comparison

The experiment added Package, Source, Section and unversioned Provides tokens to the original synopsis on the same signed capture. Candidate IDs, query wording, frozen GTR-Base, lexical ranking and fusion were held fixed. Exact synopsis lookup retained its original registry.

On 163 paired development cases, metadata increased hybrid both-date recall at 64 from 117 to 126, with 11 rescues and two losses. At 128, it increased recall from 126 to 132. All verbatim controls passed. The synopsis-only rankings reproduced all 652 records exactly for each method.

Cold candidate encoding rose from 51 to 155 seconds on the local Mac GPU. Paired median warm hybrid latency was essentially unchanged in both capture views, with five paired measurements per batch size and capture. This one-block result measures the revised observation interface. The body wording and candidate metadata share authorship, and semantic uniqueness remains unreviewed.

```sh
python3.11 -B scripts/replay_inputs/debian_metadata_augmented_scout/verify_public.py
```

The public verifier checks the archived copies, rank binding and paired arithmetic. The exact original runner is archived for authorized score replay with its private input layout and sealed ranks. No candidate profiles, body wording, rank rows, embeddings or raw identifiers are included.

[Comparison and timing](../../../results/general_benchmarks_evidence_loss/ld-debian-gtr-asof-metadata.json) · [Frozen model and original ranking package](../debian_gtr_dense_scout/README.md)
