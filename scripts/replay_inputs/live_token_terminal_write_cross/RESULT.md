# Swapping the diverging terminal writes barely changes the 2Wiki answer

The layer-31 write geometry diverges during training, yet crossing the native linear and SiLU writes has a small effect on the answer. On **148 unlinked 2Wiki families**, the symmetric write effect on the gold-oriented margin is **+0.000352 logits** at update 64 and **+0.001408 logits** at update 256. The registered late-minus-early change is **+0.001056 [−0.002745, +0.004856]**. Its three fit estimates are **+0.00739, −0.00465, +0.00042**. This is a terminal intervention on the existing calibration cohort. [Frozen comparison](PROTOCOL.md) · [Native write geometry](../live_token_native_write_geometry/RESULT.md)

![Physically swapping the late writes makes small changes to the answer margin. Paired intervals bracket the late-minus-early changes.](../../../docs/demo/media/terminal-write-cross.png)

## The write and the recipient residual

At the last adapter, the recipient residual contains the computation up to the write addition. For each prompt and answer order we keep that residual fixed and separately add the two genuine matched writes. Both original weights and each arm’s donor write remain untouched. The two same-arm additions reproduce the stock cases. The table shows what happens when only the write is exchanged.

| Update 256, unlinked | Linear write | SiLU write |
| --- | ---: | ---: |
| Linear recipient, gold margin | 2.055884 | 2.056869 |
| SiLU recipient, gold margin | 2.051239 | 2.053069 |
| Linear recipient, both orders correct | 339 / 444 | 340 / 444 |
| SiLU recipient, both orders correct | 337 / 444 | 339 / 444 |

The write effect is the mean of the two within-recipient changes. At update 256 those changes are **+0.000985 [−0.003378, +0.005349]** for the linear recipient and **+0.001830 [−0.002534, +0.006194]** for the SiLU recipient. The symmetric recipient effect on the native margin changes by **−0.008376 [−0.016188, −0.000422]** from early to late, with one fit positive. The total stock change is **−0.007320 [−0.016118, +0.001548]**. These are pointwise intervals over whole questions, conditional on the three fits. The decomposition keeps both swap directions visible and does not establish the layer where the recipient difference arose.

The late-minus-early write effect on exact both-order accuracy is **+0.113 [−0.676, +0.901] percentage points**. Its change in order half-gap is **−0.001760 [−0.005842, +0.002393] logits**. Among the **19 linked families**, the corresponding registered margin calculation is **−0.002741 [−0.012610, +0.007127]**. These experiments give no clear direction for a terminal write improvement on this cohort.

## Why a large movement can have little answer effect

The final readout can be insensitive to large changes in the full write geometry. In real arithmetic the output contrast numerator only sees the component of the write along the A/B output direction after applying the fixed RMSNorm weights. Changing the recipient cancels in the difference of two such numerators. The RMS denominator can scale the margin, and rounding can affect the represented choice. The real-valued numerator threshold agrees with the native A/B threshold on **3,521/3,552** unlinked crossed cells at update 64 and **3,507/3,552** at update 256. The causal estimates use the actual native logits throughout. [Checked projection and decomposition](TerminalCross.lean) · [Axiom audit](lean-axioms.txt)

The divergence in 4,096-coordinate write geometry has little measured effect on this decision. A source-dependent contribution could still be carried by the residual entering layer 31 or by a different intervention. The independent Natural Questions witness experiment earlier in the reader found a reproducible causal role for an annotated span and left the architecture contrast unresolved. [Independent source-span result](../nq_source_span_confirm/RESULT.md)

## Verification

Three non-Bala GPU workers reproduced **4,008** stock rows, including the archived selected indices and exact option-score words. They also physically issued **96** stock restorations or cross-arm writes at width-extreme native prompts. Every edited score agreed bit for bit with the corresponding isolated final normalization and projection. CPU grade **54300623** admitted all worker receipts and rechecked every diagonal score before orienting answers. The released aggregate has SHA-256 `8c27c368c82f105c71d35fb62940bf108905422ddea27a1cbe39320f89c00416`. The raw logits, residuals, prompts, and answer keys stayed on HiPerGator. [Authorized aggregate](terminal-cross.safe.json) · [Vector figure](../../../docs/demo/media/terminal-write-cross.pdf)
