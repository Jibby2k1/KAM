# The frozen gate transferred to unseen websites

**The learned gate beat calibrated one-token copy and reduced nonrepeat damage in all three panels.** The test covered 960 host families and 229,299 next-token predictions, with no refitting or recalibration. All three seeds improved on each of the six registered endpoints. The confidence intervals stayed above zero after adjustment for the six comparisons.

![Overall and nonrepeat loss saved by the frozen gate, with adjusted intervals](transfer.png)

## Registered results

The qualification criteria and split audit were registered before acquiring test windows. Every site supplied two nonoverlapping windows from one document. All three decoders reproduced the earlier evaluation exactly before scoring new predictions.

| Host panel | Targets | Loss with copy → gate, nats | Overall gain | Nonrepeat gain | Repeat gain |
|---|---:|---:|---:|---:|---:|
| .com | 76,309 | 3.4382 → 3.4047 | 33.5 [30.7, 36.5] | 49.8 [45.4, 54.0] | 23.7 |
| .org | 76,584 | 3.4726 → 3.4405 | 32.1 [29.3, 35.0] | 51.2 [46.3, 56.0] | 20.0 |
| Other domains | 76,406 | 3.4751 → 3.4434 | 31.7 [28.2, 35.9] | 50.8 [45.5, 55.8] | 19.8 |

Gains are millinats saved per relevant token. Brackets show paired 95% family-wise intervals over 24,000 whole-host bootstrap draws. The repeat column is descriptive.

The gate won overall on **920 of 960 hosts** and reduced nonrepeat damage on **888 of 960** after averaging paired seeds. [Both improved on 856 hosts](hosts.json). Each panel's median host improved overall, by 31.6, 31.1 and 29.0 millinats respectively. Removing any single host left all six primary gains positive. These host-level comparisons describe the distribution of effects. The registered estimates weight by target count.

## What the gate changed

The copy candidates were identical for both methods. The learned gate varied how much probability to assign them using the visible prefix, earlier text and short decoder's prediction. A nonrepeat means the correct token is absent from the entire earlier bank. The table shows its penalty against using the decoder alone.

| Panel | Nonrepeats | Penalty with copy → gate, millinats | Reduction | Mean memory weight on nonrepeats |
|---|---:|---:|---:|---:|
| .com | 28,770 | 159.6 → 109.8 | 31.2% | 13.3% → 8.9% |
| .org | 29,770 | 151.5 → 100.2 | 33.8% | 12.7% → 8.3% |
| Other domains | 29,261 | 157.0 → 106.2 | 32.4% | 13.1% → 8.6% |

Nonrepeat damage remained positive. A second failure was narrower. On about 5% of predictions the target appeared somewhere in the bank but was missing from the continuations of the matched key. The gate increased loss versus copy in that subset, costing 1.7, 1.2 and 1.5 millinats per all targets respectively. Other repeat gains more than offset that cost.

## Did the retrieved token matter?

Both wrong-evidence shams kept the intact gate, slot weights, normalization and bank token counts fixed. They changed which continuation each slot returned. The correct assignment beat both swaps and no memory across all three panels. The nine separate control comparisons passed their own adjusted decision rule.

| Gate gain over comparator | .com | .org | Other domains |
|---|---:|---:|---:|
| No memory | 217.5 [192.2, 243.9] | 205.3 [179.4, 231.7] | 205.3 [175.5, 242.3] |
| Within-width shuffle | 272.5 [243.4, 302.7] | 263.4 [233.3, 296.4] | 257.8 [224.9, 296.7] |
| Half-bank rotation | 331.1 [297.8, 365.0] | 311.5 [277.8, 346.9] | 311.2 [273.6, 356.3] |

The shuffle changed the observed token's probability on approximately 22% of predictions. The rotation changed it on 28–29%. Nonrepeat losses were invariant under both swaps, as the mixture identity requires. This isolates the effect of assigning the correct values while keeping the gate's original information fixed.

A frozen control that uniformly scaled down copying protected nonrepeats slightly more. The learned gate still beat it overall by 36.3, 33.9 and 33.4 millinats per target. Removing decoder features from the gate cost 4.7, 4.0 and 4.3 overall. These comparisons are descriptive.

## Limit of the finding

The three groups are distinct previously unseen website families from the same [FineWeb-Edu collection](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) used in development. Screening excluded recorded source families and overlapping text. The study cannot rule out unrecorded exposure or shared publishers across different domains. Transfer to a different corpus and improvements to pretraining remain open questions. These panels are now opened.

[Registration and split audit](QUALIFICATION.md) · [Methods and interpretation](METHOD.md) · [Aggregate scores and intervals](scores.json)
