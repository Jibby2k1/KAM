# Controlled English active-to-passive source feasibility

The native cross-voice source result remains unchanged. This separate controlled qualification replayed all four native maximum-pair witnesses and excluded their 26-document union from both roles. The 33 remaining licensed GUM training articles supplied 14 explicit native `by` passive participle anchors. No active source clause passed the frozen finite past, noun-only, auxiliary/negation-free and whole-sentence layout checks. The source gate therefore fails before the exact same-form morphology matching stage. The required panel was 12 distinct verb lemmas across at least two active genres. No natural transformed strings, selected source IDs, or model results were saved.

| Active filter | Candidates excluded at that step |
| --- | ---: |
| Finite root past, native `VBD`, `Tense=Past`, `VerbForm=Fin` | 551 |
| Clean parent clause and nominal geometry | 21 |
| Pronoun, auxiliary, negation, second verb, or multiword token | 78 |
| Exact simple subject–verb–object and final period layout | 6 |
| **Total** | **656** |

The six late layout exclusions also rule out the narrow clause-only sensitivity. Two lack a contiguous exact subject–verb–object core. Four have that exact inner core, but each has outside words attached to a nominal role, including noun modifiers, appositions, and repairs. Root-attached discourse or oblique material appears in some of these same cases. Allowing punctuation attached anywhere leaves no viable case. Dropping those nominal dependents would change the frozen role content. The additional count-only description uses no lexical form matching, and the whole-sentence outcome is preserved.

Generated fixtures verify that the transformation preserves the two normalized grammatical referents by moving the original object to passive subject and the original subject to the explicit `by` phrase. The lexical form is unchanged, auxiliary agreement comes from explicit original object number, and the generated past form must match publisher-attested passive form character for character. These controls establish the specified syntactic transformation geometry. Truth conditions, discourse meaning, and human attestations of constructed passive strings are outside the scope. [GUM source and annotation license](https://github.com/amir-zeldes/gum/blob/1d999e5a0327ecb83015007774f6a9be23ecbc41/LICENSE.md), [Universal Dependencies passive argument convention](https://universaldependencies.org/en/dep/obl-agent.html).

## Replay

Use Python 3.11, NumPy 2.4.6 and SciPy 1.17.1. Run the upstream pinned GUM fetcher locally to create its separate private training archive. `NATIVE_GUM` points to the directory containing its source scripts and adjacent private archive. The synthetic pipeline can run from the source scripts and protocol alone.

```sh
python -B audit_controlled.py --self-test
python -B verify_generated_pipeline.py --native-code "$NATIVE_GUM"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B audit_controlled.py --source "$NATIVE_GUM" --out replay.json
cmp aggregate.json replay.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B describe_six_layouts_detail.py --source "$NATIVE_GUM" --out replay-layouts.json
cmp six-layouts-detail.json replay-layouts.json
```

The controlled audit aggregate SHA-256 is `afa5f0a70e358ad8074d965e47ecb13a6f29c576bf3a2ce60940c61bb07a631b`.
