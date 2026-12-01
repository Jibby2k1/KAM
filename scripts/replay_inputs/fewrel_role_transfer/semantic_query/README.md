# Refitting with semantic and constant relation descriptors

This retrospective study keeps the prior three FewRel source families, candidate evidence features, output shapes, parameter counts, seeds, data exposure, and rate grid. Refit the four activation layouts with three alternative 97-dimensional queries. One uses the frozen GTR description with a prespecified projection from 768 to 96 coordinates and the shared constant. One permutes the same descriptors among relation labels. The third keeps the shared constant alone. Leave the original hashed fit sealed and use it as the paired archived reference. Only one input feature family changes, and the feature-qualified arrays preserve every other field exactly. [Original task and controls](../README.md) · [Locked feature intervention](protocol.json)

| Affine descriptor | Strict pair EM | Raw binary NLL | Development-scaled binary NLL |
| --- | ---: | ---: | ---: |
| Signed hashing | 41.59% | 1.57954 | 0.64963 |
| Frozen GTR | 42.09% | 1.58384 | 0.64961 |
| Permuted GTR | 44.07% | 1.18400 | 0.68046 |
| Constant and refit | 45.64% | 1.34398 | 0.62778 |

For the primary affine comparison, frozen GTR improves strict pair correctness by **0.50 percentage points [−0.73, +1.75]** across three fixed source families and five realized seeds. Three seeds improve. The study misses the registered five-point increase and interval conditions. The projection's maximum absolute original-cosine change is 0.2194. Average query energy outside the fit-family span drops only **4.58 points**, below the ten-point mechanism threshold. The ranking effect stays small across nonlinear arms. With constant queries, all four arms span **45.35–45.66%** strict pair accuracy. The constant arm preserves stored parameter count and has a one-dimensional input inventory. [Feature geometry and coefficient leverage](feature-qualification.json) · [Full paired results](../../../../results/general_benchmarks_evidence_loss/ld05-fewrel-semantic-query.json)

The strongest scores on this reused panel come from removing the relation descriptor and refitting. The evidence features still contain the local sentence around each candidate. The permutation control is one locked assignment. Both controls motivate an independent matched corpus comparison with a genuine transfer claim. [Approximate training-span and leverage proofs](../../query_span_approximation/README.md)

## Reproduce

Use the original prepared train panel and fit receipts, the locally verified GTR assets and the repository's pinned GTR runner. Python 3.11 is required. The score phase verifies all three development seals before joining held-out labels and keeps only aggregate paired outcomes.

~~~sh
python3.11 -B run_semantic.py encode --source "$READER_SPLITS" --original "$ORIGINAL_WORK" \
  --work "$WORK" --assets "$PINNED_GTR" --encoder-code "$GTR_RUNNER"
for variant in semantic permuted constant; do
  python3.11 -B ../run.py fit --source "$READER_SPLITS" --work "$WORK/$variant" --threads 1 --workers 3
done
python3.11 -B run_semantic.py score --source "$READER_SPLITS" --original "$ORIGINAL_WORK" \
  --work "$WORK" --result "$AGGREGATE"
~~~
