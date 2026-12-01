# Frozen GTR retrieval on Debian development queries

The scout used Google Research GTR-Base in the pinned safetensors conversion and the frozen synopsis-only candidate pools for 163 paired cases. Dense cosine and equal rank fusion with the original lexical scoring improved both-date recall on published body wording. At 64 candidates, lexical recovered 83 cases, dense 106, and hybrid 117. All three recovered every verbatim control.

The pool union is a retrospective candidate ceiling. Unioning the three 64-wide lists recovered 119 cases at a median pool size of 113. Unioning three 128-wide lists recovered 129 cases at a median pool size of 225. A successful union event only requires the associated target to be available somewhere in its pool at both dates.

This is one development block and the package body and synopsis share metadata authorship. Independent query wording and semantic uniqueness remain unvalidated. Encoding and latency were measured on a local Mac GPU. The run made no training updates and opened no natural evaluation rows.

```sh
python3.11 -B scripts/replay_inputs/debian_gtr_dense_scout/verify_public.py
```

The public verifier checks archived hashes, binding to the rank seal and union arithmetic. The exact runner and aggregate scorer are archived. An authorized exact score replay also requires the original private body dependencies, frozen ranks and labels. The publication contains no candidate text, query wording, rank rows, embedding tensors or raw identifiers.

[Comparison and timing](../../../results/general_benchmarks_evidence_loss/ld-debian-gtr-dense-scout.json) · [Expanded shortlist ceiling](../../../results/general_benchmarks_evidence_loss/ld-debian-gtr-candidate-union.json) · [Public file manifest](publication-manifest.json)
