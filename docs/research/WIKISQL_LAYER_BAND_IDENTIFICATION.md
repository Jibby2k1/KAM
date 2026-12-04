# A read can control an answer while a different route carries the fact

The independent WikiSQL replication found that cutting direct attention from the table to the answer suffix across all layers cut correct fact swaps from 91 to 3 out of 144. The band screen asks whether deleting or retaining reads in a smaller set of layers changes that effect. A successful band could carry the changed fact to the answer. It could also control how a downstream reader uses the fact from a different route. [Independent test](WIKISQL_HELD_FLASH_EDGES.md) · [Band screen](../../scripts/replay_inputs/oracle_value_path/wikisql_edge_bundle/LAYER_BAND_LOCALIZATION.md)

## A worked example

![Two routes give the same margins. In the first, the fact travels separately and the band controls its gain. In the second, the band carries the signed fact to the gain.](../demo/media/layer-band-identification.png)

[Vector figure](../demo/media/layer-band-identification.pdf) · [Plot source](../../scripts/replay_inputs/oracle_value_path/wikisql_edge_bundle/plot_layer_band_identification.py)

Let the fact be $x\in\{-1,+1\}$. In the first mechanism, a separate route carries $x$. The band writes $(u,v)$, with native output $(1/2,-1/2)$ and suppressed output $(-1/2,-1/2)$ for either fact. The answer margin is $xu(3/2-v)$. The band changes the gain on the fact from the separate route. In the second mechanism, the band writes $(xu,v)$ and the reader multiplies its first coordinate by $3/2-v$. The first coordinate now carries the fact.

| Intervention | Gold margin in either mechanism |
| --- | ---: |
| Stock | +1 |
| Cut the band | −1 |
| Retain only the band | +1 |
| Cut all registered reads | −1 |
| Rotated cut control | +0.5 |
| Rotated add-back control | −0.5 |

The rotated controls use orthogonal displacements and match the true edits' displacement and result norms. Both comparisons with rotated controls gain 1.5 logits. The original and swapped option orders yield the same gold-oriented margins. Within either fact, the two mechanisms have equal read norms and equal distances between every pair of intervention arms. Across facts, the displacement direction distinguishes them. [Lean fixture and checked scope](LayerBandIdentification.lean)

## What the experiment can identify

Write $m_{bc}$ for the margin when $b$ indicates whether registered reads are enabled in the band and $c$ does the same for its complement. The stock-context loss is $m_{11}-m_{01}$ and the recovery over the all-cut context is $m_{10}-m_{00}$. Their difference is the finite interaction $m_{11}-m_{10}-m_{01}+m_{00}$. The two prespecified comparisons against rotated controls also include the offsets between the rotated and absolute references. Reporting the four native and suppressed cases alongside the shams makes the contexts of necessity and recovery explicit.

To test whether a selected band carries the fact, exchange sender values between matched factual and changed worlds at fixed recipient queries and keys. The donor fact should predict the answer change after reversing the recipient's answer order. Use same-fact donors and matched rotated edits, then repeat on untouched table families before attributing the effect to a head or a small set of heads. The present proof supplies two exact synthetic mechanisms and leaves the native reader's mechanism as an empirical question.

Lean 4.23.0 with the cached Mathlib build from recorded clone `37df177aaa770670452312393d4e84aaad56e7b6` compiled all nine theorems with warnings treated as errors. The audit reported `propext`, `Classical.choice` and `Quot.sound`. [Recorded compiler audit](layer-band-identification-lean-audit.txt)
