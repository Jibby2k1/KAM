# E159 · Single-order recovery from sealed TabFact model scores

A label-free calibration preserved the two-view readout closely but missed the practical computation target. The fixed connected-component split had 64/64/164 components and 386/444/1,167 claims in fit, calibration and held diagnostics. The seven parent outputs from E149 job 53724679 were authenticated before reading individual rows. A separate custody process exported only component and historical-membership information into the private model-side input. It discarded labels. The analyst sealed the fitted policy and all held decisions before the grading process joined the original labels.

| Reader | One view accepted | Reference views saved | Decision or tie disagreement | Exact accuracy delta, pp [conditional 95%] |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 0.69% | 0.34% | 0.086% | −0.086 [−0.267, 0] |
| KAM, three paired seeds | 3.23% | 1.61% | 0.029% | −0.029 [−0.129, 0] |
| Dot, three paired seeds | 9.08% | 4.54% | 0.029% | +0.029 [0, +0.167] |

Exact counts move from 692 to 691 of 1,167 for untouched, 2,199 to 2,198 of 3,501 for KAM, and 2,244 to 2,245 of 3,501 for dot. None of the individual assignments reach 40% single-view acceptance. Always using the bias-corrected first view has a 50% nominal view saving and loses 4.88, 4.00 and 3.08 points in the same order. The aggregate preserves separate entailed/refuted counts, ties, per-checkpoint thresholds, and wider conditional comparisons. [Aggregate](aggregate.json) · [Registered protocol](PROTOCOL.md) · [Worked recurrence](RECURRENCE.md)

These are computational view counts on a fixed reuse of the legacy TabFact panel. Effects and intervals are conditional on this grouped holdout and the frozen calibration. They carry no measured GPU latency or generalization claim.

## Verification and private replay

```sh
python3 -B verify_public.py
python3 -B diagnose.py --phase fixture
```

The first command requires only the Python standard library. It checks receipt relationships, exact counts, the practical gates and independent rational-arithmetic fixtures. The diagnostic script and complete private replay use Python 3.11 and NumPy. Pass the original E149 scorer-side references only to the custody and grading steps. The predictor has no gold input.

```sh
python3 -B diagnose.py --phase authenticate --work "$PRIVATE_NEW" \
  --run "$E149_PRIVATE_OUTPUTS" --source "$E149_STAGE" --reference "$E149_REFERENCE"
python3 -B diagnose.py --phase project --work "$PRIVATE_NEW" --reference "$E149_REFERENCE"
python3 -B diagnose.py --phase predict --work "$PRIVATE_NEW" --run "$E149_PRIVATE_OUTPUTS"
python3 -B diagnose.py --phase grade --work "$PRIVATE_NEW" --reference "$E149_REFERENCE"
cmp aggregate.json "$PRIVATE_NEW/aggregate.json"
```

Two independent processes with different Python hash seeds produced byte-identical replay files. The package includes the locking and custody commitments. Source rows, identities, prompts, per-row labels, logits and decisions stay in private storage.
