# The original FP32 decoder preserves a directly fitted same-key write

On 128 fresh mirrored bitemporal families and three frozen early KAM heads, direct same-key fitting reproduces the native selected-head write and all 192 decoder task logits within the registered tolerances in **452 of 768 views**. It succeeds in both worlds of **177 of 384 model–family pairs**. The same-key forward-KL refit gives zero matches under the same criteria. The paired gain is **46.09 [41.41, 50.78] percentage points** on the full family roster.

## Physical comparison

The source audit excludes the old E697, E703 and E707 roles and the separate 32-family E711 commissioning role. For each held model and view, the test uses the native causal mask, prepared keys, full value operands and original FP32 path. The optimizer chooses a dot query for the full native value vector without task labels. Its score span, support and full coordinate error are independently recomputed in FP64 before the actual probability replay. The native p/V clone and independent head-word continuation must reproduce their reference outputs bitwise. [Prespecified source, masks, tolerances and outcomes](PROSPECTIVE_E711.md)

A result counts as represented write recovery if it clears the per-view pre-OV maximum-coordinate tolerance and the realized post-OV RMS remains within 0.001 of commissioning stock RMS. The terminal tolerance is a maximum absolute difference of \(2\times10^{-4}\) across all 192 logits simultaneously, in each world. The original fit and all independent physical and suffix checks pass in all 452 issued direct matches. Their largest actual pre-OV coordinate error is \(9.54\times10^{-7}\), and the largest terminal logit error is \(6.20\times10^{-6}\). No issued terminal vector is bitwise identical to native. The clone and independent replay controls give bitwise checks of their own reference paths. [Independent pooled scoring and observed errors](assessment.safe.json)

| Checkpoint site | Both-world matches | View matches | View matches among radial-geometry-qualified views |
| --- | ---: | ---: | ---: |
| 791513, block 0 head 0 | 45/128 | 123/256 | 102/223 |
| 791543, block 0 head 1 | 65/128 | 165/256 | 134/207 |
| 791553, block 0 head 2 | 67/128 | 164/256 | 106/176 |
| Pooled fixed models | **177/384** | **452/768** | **342/606** |

The 316 other views stop at the numerical iteration budget and take the exact existing KL arm for the all-roster summary. Their global reach remains unresolved. A local sufficient radius is certified in every view and includes no native target, including the 452 independently reconstructed examples. The finding is existence for the demonstrated views, with no performance comparison on a different architecture or answer distribution.

## HiPerGator receipts

The first two engineering jobs, 53980764 and 53982146, stopped before any measurement because an inherited launch script overwrote the new stage path and then its checksum variable. The corrected stage changes that launch scope only. Engineering job 53982643 and held job 53983287 both completed on one Joel RTX PRO 6000 each. The held pooled result SHA-256 is 91ce308fbeab5a7e0a16e4d494c2871272701eb38f8a020692da89cef79215f1. The comparison used no task labels and retained all per-view diagnostics and tensors inside the source-side process.
