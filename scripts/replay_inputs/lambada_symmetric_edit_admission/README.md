# E222 · Generated qualification complete

The generated fixture qualifies a symmetric four-cell edit at layer 7 ingress and immediately before final RMSNorm. The proof uses the factorial coefficient δ, which is one quarter of the unscaled residual plotted in E214. The cast, hook and suffix tests use the frozen raw carrier, all selected word predecessor positions together, and blind branch names. Each reader boundary is tested separately.

| Generated BF16 tiny-model boundary | Largest retained δ RMS fraction | Largest projected-vs-sham realized movement mismatch | Largest projected cast-error RMS |
| --- | ---: | ---: | ---: |
| Layer 7 ingress | 5.42% | 0.654% | 0.00008469 |
| Final RMSNorm input | 5.09% | 0.330% | 0.00009256 |

All 12 tiny model, boundary and blind-center cells cleared the prospective numerical gates. No-hook, gather-only and exact-no-op scatter logits matched bitwise across all ten conditions at both boundaries. Non-target carrier bits stayed exact. Each of 96 generated edited-branch checks retained the earlier prediction under a later teacher-forced token mutation. An exact dyadic precursor yields zero projected residual and zero cast error. The deliberate quarter-ULP fixture retains 100% of the original residual after BF16 conversion and trips the registered numerical stop. The tiny adapter fixtures exercise generated hooks and do not reproduce the production checkpoint's attachment topology. No registered weights, native rows, source roles or native scoring were opened.

The attached exact-real proof covers linear factorial coefficients and the rotation control; the CPU trace separately quantifies real BF16 rounding. The rotated comparator controls intended displacement while changing the interaction in an orthogonal direction. This makes the outcome direction-specific under this fixed patch, conditional on its observed realized precision.

## Local generated replay

Use the separately verified E214 source-only folder. Python 3.11, PyTorch, Transformers 5.14 and the corresponding KAM package are needed for the generated tiny trace. The aggregate verifier uses only the standard library.

```bash
shasum -a 256 -c E222_STAGE.sha256
PYTHONPATH="$E214_SOURCE:$PYTHONPATH" python3.11 -B generated_qualification.py --output "$FRESH_GENERATED"
cmp "$FRESH_GENERATED" generated-cpu-receipt.json
python3.11 -B verify_receipt.py
```

## Separately authorized GPU continuation

The optional batch script exposes these arguments, in order. E222 code stage, E214 source-only stage, the registered E214 model root, a fresh output parent and the exact E222 manifest digest. It runs generated fixtures only, checks the original E214 runtime and its three registered assignments, and exercises the four unchanged B8 physical shape ceilings. Every boundary must preserve the original raw no-op logits and pass the same BF16 gates. The script has no route for a native wire or semantic role file. No submission occurred.

If a separately approved follow-up needs the smallest target-level causal contrast, run the same three patch paths at final RMSNorm input on the untouched checkpoint, with layer 7 ingress retained as the independently nominated earlier-boundary contrast. Fix role orientation, effects and source eligibility before execution. A new title, passage or publisher component qualification is required for a fresh-source claim. The existing E214 panel could support a distinctly labeled exploratory replay after separate authorization. Neither source was opened by this qualification.

## Generated HiPerGator result

The separate RTX PRO 6000 job **53752863** completed in **2:07** with the three registered checkpoint assignments and all four fixed B8 widths. Across **24** generated checkpoint, width and center cells per boundary, final RMSNorm ingress retains at most **8.50%** of the original interaction RMS. At layer 7 ingress the maximum is **4.29%**. The largest projection-versus-sham realized displacement mismatch is **0.405%** at final RMSNorm ingress and **0.0481%** at layer 7. Exact raw no-op logits and the future-token controls pass. Peak allocated or reserved memory is **15.46 GiB**. This authorizes a separately sealed causal inference replay on the reused cohort. [Exact generated GPU receipt](receipts/generated-receipt.json)

Replay generated CPU checks from the `source` directory and verify GPU arithmetic with `python3.11 -B verify_gpu.py`. The two source closures are [E214](../lambada_layerwise_interaction/README.md) and [E052](../factorial_state_projection_lean/README.md).
