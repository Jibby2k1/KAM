# Aligning hidden coordinates explains most of the output-swap penalty

[Swapping a trained output table](../embedding-use/RESULT.md) into the other checkpoint raises loss by several nats per token. We tested whether a mismatch in the hidden coordinate frame accounts for the penalty. One orthogonal map per seed pair was fitted from corresponding final hidden states on **128 original training host contexts**, giving 2,048 clocked states per fit. An SVD of the uncentered cross-product gives the Procrustes map, with reflections allowed. The same map and its transpose serve opposite directions.

The recipient hidden states stay fixed at every scored position. We compare its native output table, the raw donor table, the donor table after the paired map, and a sham map fitted after rolling one side's calibration rows. The sham keeps each side's hidden-state distribution and removes row correspondence. No likelihood labels are used to fit the maps. The native validation, book, and regulatory panels are the same frozen positions used in the original swap.

| Native validation recipient | Own NLL | Raw donor | Mispaired map | Paired map | Raw penalty removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-only state | 6.42524 | 9.98661 | 10.54404 | 6.61313 | 94.72% |
| Key-only state | 6.38117 | 11.70692 | 11.58705 | 6.61490 | 95.61% |

The paired map beats both controls in both native directions under the registered rule. Over the raw donor, it saves **3.37348 [3.06716, 3.90377]** and **5.09202 [3.57538, 6.92275]** nats/token, with joint host-and-seed intervals. Its remaining penalties against the native table are **0.18789 [0.14164, 0.21989]** and **0.23373 [0.19988, 0.27513]**. These remaining penalties exceed the **0.04407** difference between the intact checkpoints. The alignment removes **94.8–96.3%** of raw swap damage across both directions on the opened external panels.

## Why the aligned table and hidden-state views correspond

For an orthogonal map $Q$, $\langle Qh,Qw\rangle=\langle h,w\rangle$. A donor state mapped into the recipient's frame and scored by the recipient row gives the same logit as the donor state scored by the inverse-mapped recipient row. The two observed reciprocal table swaps therefore give both cross terms in the common-coordinate state-by-table comparison.

If the recipient state differs from the mapped donor state by norm at most $\epsilon$, the aligned logit differs from the donor logit by at most $\epsilon\|w\|$. A donor pairwise score gap bigger than $\epsilon(\|w_a\|+\|w_b\|)$ preserves the pair order. [Lean verifies the matched transport, reciprocal identity, residual bound, and ranking condition](KamAlignedOutput.lean). [Axiom audit](KamAlignedOutput.audit)

On native validation, the sum of the two swapped losses minus the two native losses falls from **8.88712** to **0.42162** after alignment. Averaging the aligned factorial's two orderings gives **0.02292 [0.01248, 0.03086]** nats/token for the table term and **0.02115 [−0.01953, 0.04821]** for the state term. They sum to the intact gain. These are inference-time comparisons in one fitted common frame. They include the remaining incompatibility and cannot allocate shares of the original training gradient.

All three HPG jobs in array 54423293 completed. The [fixed procedure](PROTOCOL.md), [aggregate outcomes](summary.json), and [figure script](plot.py) are public. Host-level scores and calibration states remain private.
