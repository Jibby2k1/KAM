# Does the learned memory score transfer to another backbone?

The contextual scoring method worked with a GPT-Neo-native refit. The unchanged DistilGPT-2 coefficients fell below the practical gain threshold when applied directly to GPT-Neo geometry. A label-free scale correction recovered much of the transfer on the already opened panels. Separately, increasing the number of candidate records gave the fixed read a larger improvement than changing the fitted score.

## Checkpoint crossing with shared candidate lists

DistilGPT-2 and [GPT-Neo-125M](https://huggingface.co/EleutherAI/gpt-neo-125m) use the same 50,257-entry vocabulary and 50,000 BPE merge rules under the tokenization used here. The verification matches every token ID across the four registered text roles. Equal fractions of model depth pair Distil layers 2/4/6 with Neo layers 4/8/12. Every crossing keeps exact candidate identity, stored values, ordinary lexical features and fixed gate coefficients. Within each crossing, the probability control and full score use the same local language model. The GPT-Neo-native scorer uses three paired fits on the same 46 OpenStax chapters, with the same optimizer and score dimension. The 47,616 ECB and book targets were previously opened for DistilGPT-2, with new GPT-Neo inference and frozen scores. [Protocol](PROTOCOL.md) · [Checkpoint and tokenizer receipts](tokenizer-parity.json) · [Frozen fits](neo-fit-lock.json)

| Contextual features | Local prediction distribution | Fitted coefficients | ECB gain vs. lexical | Pooled books gain vs. lexical |
| --- | --- | --- | ---: | ---: |
| Distil | Distil | Distil | +0.000507 [0.000328, 0.000680] | +0.000636 [0.000347, 0.000972] |
| Neo | Distil | Distil | +0.000197 [0.000131, 0.000273] | +0.000228 [0.000146, 0.000317] |
| Distil | Neo | Distil | +0.000475 [0.000316, 0.000641] | +0.000333 [0.000179, 0.000515] |
| Neo | Neo | Distil | +0.000176 [0.000092, 0.000271] | +0.000124 [0.000068, 0.000186] |
| Neo | Neo | Neo refit | +0.000514 [0.000194, 0.000899] | +0.000332 [0.000190, 0.000493] |

Gains are nats per subword. The fully migrated Distil coefficients miss the registered +0.00025 threshold in both panels. Changing the scorer's hidden-state source is enough to push the original fit below the threshold even with the same local decoder. Both panels of the Neo refit pass, including the paired lexical and shuffled-context seed requirements. In the Neo refit, lexical-to-contextual mean perplexity is **30.00679 to 29.99139** on ECB, **38.25358 to 38.24956** on Du Bois, and **23.86193 to 23.85112** on Keller. This supports training the score on a second frozen backbone. The raw coefficient transfer and broader source transfer remain open. [Grouped crossover, shams and perplexity](crossing.json)

## Why rank agreement can coexist with a portability loss

On the previously opened OpenStax development text, candidate-pair order agreement is **77.4%, 81.8%, and 66.6%** across the three layer pairs. Median within-list cosine standard deviations in the middle pair are **0.02799** for Distil and **0.00052** for Neo. At the final pair the scales reverse, **0.00300** versus **0.04273**. A positive scale preserves within-layer pair order before clipping, as Lean verifies. It changes how strongly each layer contributes to the learned sum.

A post hoc diagnostic multiplies Neo cosine margins by the three ratios of these label-free development scales, roughly **68.1, 53.8, and 0.070**, before reusing the frozen Distil coefficients. Compared with raw coefficient transfer on Neo, this gains **0.000248 [0.000084, 0.000411]** on ECB and **0.000204 [0.000089, 0.000339]** on pooled books. The repaired scores gain **0.000424** and **0.000328** over lexical. Because this diagnostic followed the opened comparison, the scale correction requires fresh validation. [Scale diagnostic](rescale-audit.json) · [Rank and scale receipts](crossing.json)

## Candidate coverage is the larger effect on these sources

This is a companion diagnostic on the 47,616 previously opened [contextual transfer targets](../regime_matched_successor/RESULT.md). It holds DistilGPT-2 frozen and changes the candidate inventory under the fixed original read. Doubling the number of candidate slots from twelve to 24 increases the ECB share with a true continuation among competing compatible records from **408 to 473** out of 12,288. For the books it increases from **574 to 738** out of 35,328. At capacity twelve, deduplicating value pairs before filling any remaining slots raises those counts slightly and worsens prediction on the books. The reconstructed twelve-slot inventories match every archived field. All 154 sampled future-edit replays match across arms. [Coverage protocol](COVERAGE.md) · [Replayable counts and likelihoods](coverage.json)

| Inventory | ECB gain vs. 12 slots | Pooled book gain vs. 12 slots | ECB correct token among competing records | Book correct token among competing records |
| --- | ---: | ---: | ---: | ---: |
| Original 12 | 0 | 0 | 408 | 574 |
| 24 | +0.005001 [0.002362, 0.007793] | +0.001694 [0.000686, 0.002792] | 473 | 738 |
| 48 | +0.006116 [0.003758, 0.008824] | +0.001447 [0.000439, 0.002529] | 481 | 746 |
| 12 with diversity-first selection | −0.000531 [−0.001532, +0.000348] | −0.000683 [−0.001156, −0.000230] | 414 | 587 |

Gains are nats per subword. The paired group bootstrap resamples meetings or intact book blocks and stratifies the latter by title. Replacing only the current-token cache inventory by the 24-slot version gains **0.005410** on the ECB, while changing only the retained previous-token inventory costs **0.000420**. For books the two changes separately gain **0.000994** and **0.000802**. The experiment therefore supports widening the candidate lists of the fixed read on these opened panels. It does not establish the incremental effect of training a contextual score on the wider inventory.

Coverage and likelihood differ because placing a record in a list changes how all other records are weighted. If the original correct-token mass is $h/w$, adding an incorrect option of weight $d$ changes it to $h/(w+d)$. For instance, two correct units out of three become two out of four after adding one incorrect unit. Lean checks the inclusion result for correct candidates and the dilution inequality. [Lean statements](Coverage.lean) · [Axiom and compiler report](lean-verification.txt)

The next registered evaluation tested scale-only portability alongside an independent current-versus-retained capacity comparison. It found small scale gains and a stronger capacity effect under both backbones, with a substantial transcript formatting contribution. [Fresh scale and capacity report](../fresh_scale_capacity/RESULT.md)

## Replay

Reconstruct the [matched-regime input packages](../regime_matched_successor/RESULT.md) and inherit their Python modules, including the contextual and history-dose directories. Resolve the official Neo files at the revision in the tokenizer receipt. The stage directory uses the original fit tape for tape-dev.npz, the regime development input for landmarks-dev.npz, and the three registered transfer tapes and inputs using the same naming pattern. The input receipt pins all eight arrays. For local scoring, keep these paths under the run directory's stage subdirectory. For GPU capture, place the same inputs directly under the run directory where the worker reads them. Check the lock against the shipped protocol and code. Use the inherited numerical environment and original Distil checkpoint for common lexical features.

```bash
python verify_tokenizer.py "$prior_root" "$context_run" "$regime_run" "$port_run"
python score_crossing.py "$prior_root" "$regime_run" "$port_run" "$port_run/fit-receipt.json" --fit-only
python score_crossing.py "$prior_root" "$regime_run" "$port_run" "$port_run/crossing.json"
python rescale_audit.py "$prior_root" "$regime_run" "$port_run" "$port_run/rescale-audit.json"
python coverage.py "$prior_root" "$regime_run/transfer" "$port_run/coverage.json"
python plot_portability.py "$port_run/crossing.json" "$port_run/coverage.json" "$port_run/portability.png"
```

Use `portability.sbatch` to generate the four per-panel GPT-Neo captures before the scoring commands, with only the development capture used to fit. All four GPU jobs ran on HiPerGator L4s outside Bala. The native fit and crossing, and the CPU-only coverage summary, replay byte for byte. [HiPerGator jobs](job-receipt.txt) · [Crossing replay](crossing-replay.txt) · [Coverage replay](coverage-replay.txt)
