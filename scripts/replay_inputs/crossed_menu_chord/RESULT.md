# What accounts for the nonlinear Llama menu response?

Keep the original causal mask and write into the complete pre-block-16 residual. In each generated two-code question, the first group A consists of the two token rows displaying the answer codes, and B consists of the other five menu rows. Cross the host, nearest represented midpoint, and donor for both groups. The same frozen suffix reads every physically issued state. The registered decomposition expresses the diagonal midpoint deficit as endpoint coupling plus two marginal-centering terms. [Protocol](PROSPECTIVE_E686.md) · [Lean derivation](../chord_group_decomposition_lean/README.md)

The nine physical states on each of the two placements replicate a positive midpoint deficit. The dominant term is the marginal-centering response of the displayed-code rows. A separate positive endpoint coupling is present and much smaller. All **128/128** independent held families have the stock ordering correct in all 16 views, above the preregistered 96-family floor.

| Menu intervention | BF16 mean [paired 95% CI], logits | FP32 mean [paired 95% CI], logits |
| --- | ---: | ---: |
| Full donor shift | 9.274 [9.017, 9.529] | 9.283 [9.026, 9.539] |
| Diagonal midpoint deficit | 1.430 [1.348, 1.510] | 1.427 [1.345, 1.507] |
| Marginal sum | 1.381 [1.303, 1.458] | 1.379 [1.300, 1.455] |
| Marginal A, displayed-code rows | 1.384 [1.307, 1.459] | 1.382 [1.305, 1.457] |
| Marginal B, other menu rows | −0.002 [−0.006, 0.001] | −0.0032 [−0.0061, −0.0003] |
| Endpoint coupling | 0.048 [0.043, 0.054] | 0.048 [0.043, 0.053] |

The adjusted one-sided BF16 lower bounds are 0.04152 logits for endpoint coupling, 1.27204 for the positive marginal sum, and 0.61445 for the marginal sum minus half the total deficit. The adjusted bound on the deficit above the registered 0.25 reference is 1.06519. These pass the signed-interaction and marginal-dominance gates. All three preregistered ±0.15-logit precision equivalence checks pass. The precision comparison uses the same represented BF16 input states and a promoted FP32 suffix. [All 15 simultaneous checks](assessment.safe.json)

The opposite seven-row neutral band gives a BF16 gap of 0.00032 [−0.00240, 0.00299] logits. Its mean absolute viewwise gap is 0.04683, compared with 1.55087 in the menu. The neutral band's donor displacement can differ. Treat it as a descriptive location control.

![Held Llama full midpoint deficit and paired terms under BF16 and FP32](../../../docs/demo/media/llama-crossed-menu-gap.png)

This result concerns a finite residual intervention under the observed placement and readout. Marginal A pools over the other group's doses. It includes any nonlinear combination of the two code rows and cannot distinguish their individual contributions. The small endpoint coupling measures the interaction across the two declared groups, rather than interactions within A. An independent crossing of the two code rows would test that distinction directly.

## Provenance

The commissioning GPU job **53970320** and local CPU grade **53971304** pass at 62/64 complete stock families. Assessment job **53972024** and local CPU grade **53972029** finish successfully. Two prior assessment launches stop before model execution because the launch omitted the commissioning argument, then the pinned runtime import path. The corrected launch uses the original held roster and certified commissioning result. GPU runs use one Joel RTX PRO 6000 and zero Bala GPUs. The source role, physical scoring, and independent grading all use the original held protocol. [Custody and score scope](CUSTODY_E686.md) · [Aggregate receipt](assessment.safe.json)

The published packet contains only pooled statistics, uncertainty, and scope receipts. The original score words, source rows and per-family outcomes are maintained in the authorized compute workspace. Recreate the figure locally from the aggregate with \`python3.11 plot_e686.py --output crossed-menu-gap.png\`.
