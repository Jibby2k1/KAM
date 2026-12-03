# Two-record lookup controls and physical commissioning

A generated prompt contains two drawer–code records. Both code words occur in each world. Swapping their record positions while keeping the query and token inventory fixed tests whether the reader follows the requested assignment. The first [64-family model result](../two_record_lookup_competence/README.md) earned 64/64 strict both-world correct preferences between the two codes.

## Could the model ignore the query?

On those same 64 families, the companion changes exactly the requested drawer token in each world. Untouched Llama changes its code preference in the correct direction on 128/128 fixed-record comparisons. All 64 families have the correct preference in both queries and both worlds, evenly across the eight balance cells. The smallest correct-minus-other margin across all four views is 3.625 logits. Every unrestricted exact first-token denominator remains at zero. This is a query dependence control on the original families. [E565 aggregate](e565-companion.safe.json)

## Is the physical intervention numerically valid?

Eight fresh families check the physical attention path before assessment. Under forced SDPA MATH, stock 2-D and no-op 4-D masks produce identical complete first-token score rows in 16/16 comparisons in both FP32 and BF16. Both formats reproduce exact same-input runs. Full source cuts give 8/8 bitwise across-world comparisons in each precision. In FP32, all 14,784 non-source hidden-snapshot rows match. For the direct active and both direct sham cuts, all 90,288 aggregate earlier snapshot row comparisons match in each precision. Under automatic BF16 dispatch the same stock input matches zero of 16 complete forced-MATH rows. The causal comparison consequently fixes one common forced-MATH BF16 computation. [E568 exact physical receipt](e568-technical.safe.json)

On a separate 64-family commissioning cohort, the unedited frozen model achieves 64/64 strict preferences in both worlds under this computation. The mean sum of the two signed margins is 21.1212 logits and unrestricted exact predictions remain zero. The fixed competence threshold was 48/64. The commissioning outputs contain only the unedited endpoint. [E571 owner grade](e571-grade.safe.json)

| Job | HiPerGator lane | Evidence |
| --- | --- | --- |
| 53929561 and 53930515 | Joel GPU, UF DSI CPU | E565 companion score and independent grade |
| 53930482 | Joel GPU | E568 FP32 and BF16 technical checks and unedited BF16 commissioning |
| 53932131 | UF DSI CPU | E571 independent commissioning grade |

Prompt data, score arrays and grading keys stay in separate owner custody. These checks establish the scope of the later seven-arm assessment. The [Lean nonidentifiability result](../relay_intervention_identifiability_lean/README.md) distinguishes a surviving signal in an edited computation from a fixed-mask contribution.
