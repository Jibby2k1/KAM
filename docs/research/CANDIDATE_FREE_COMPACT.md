# Can the same reader generate the answer with compact evidence?

The 4K and 8K candidate-free test keeps the marked support contents fixed while changing the length of the reference context. Add a compact 1,024-token diagnostic to test whether the same answer and rejection instruction works at short range. Use the same 60 exact deletion pairs, original answer and alias source, protected and Flash policies, six frozen weights, identical candidate token sections and 24-token cap. Replace reference filler only. Require exact future-filler replay before scoring each policy. Report standard answer EM and token F1, exact rejection, unsupported gold emission, and both-version correctness on the same 36 clean pairs and all 60 pairs. Keep the original 8K primary criterion unchanged. [Locked 4K and 8K study](CANDIDATE_FREE_DELETION.md)

HPG CPU job 53304975 reproduced every complete and edited candidate section at 1K with identical source labels and exact edit spans. [Compact fixture manifest](../../results/general_benchmarks_evidence_loss/candidate-free-compact-manifest.json) · [Evaluator](../../scripts/eval_kam_candidate_free_deletion.py) · [Paired analysis](../../scripts/summarize_kam_candidate_free_deletion.py)

## HPG readout

| Reader, clean 36 | Intact EM | Exact rejection | Both versions correct |
| --- | ---: | ---: | ---: |
| Protected | 30.56 → 33.33% | 60.19 → 43.52% | 12.96 → 7.41% |
| Flash | 35.19 → 36.11% | 49.07 → 31.48% | 12.96 → 6.48% |

The compact reader recovered more exact answers than the 8K readers on the same support sections. The effect of the endpoint loss on compact intact EM was uncertain for both readers. Rejection dropped by 16.67 protected and 17.59 Flash points. On all 60 pairs the protected both-version result moved from 10.00% to 7.78% and Flash from 11.11% to 7.22%. The protection and width diagnostics share the same published cases. [Matched compact statistics](../../results/general_benchmarks_evidence_loss/candidate-free-compact-summary.json) · [Six numeric receipts](../../results/general_benchmarks_evidence_loss/candidate-free-compact-outcomes.json.gz)
