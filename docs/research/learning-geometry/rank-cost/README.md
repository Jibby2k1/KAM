# When rank improves and loss worsens

On fresh software manuals, keeping edited Adam second moments improved the geometric mean rank of the observed piece. Yet the model assigned that piece **less probability in geometric mean**. The difference was large enough to reverse the sign of the overall loss change. On project descriptions, the improvement in rank was larger and survived in the loss.

[Try the interactive example](../../../demo/rank-cost.html)

## One observed piece

Sort N pieces by decreasing probability, breaking ties by smaller token ID. This matches the [study](../source-reversal/README.md) on exact softmax probabilities since softmax preserves logit order. Let r be the one-based rank of the observed piece y, p its positive probability and M the mass of the leading r pieces, including y. All leading probabilities are at least p. Hence 0 < rp ≤ M ≤ 1. The first equality below identifies the part observed from just log rank and loss. The second splits it further.

    loss = −log p = log r + slack
    slack = −log(rp) = −log M + log(M/(rp))

* **Outside cost** −log M measures how much the model spends outside this set. The actual probability outside is 1−M.
* **Competition cost** log(M/(rp)) compares the leading set's mean probability M/r with the target probability. At rank one this term vanishes.

Both terms are nonnegative. For example, a target can advance from third to second as its probability falls from .23 to .22. With the first token observed, change (.23, .39, .34, .04) to (.22, .76, .01, .01) or (.22, .35, .215, .215). The same final rank and loss allow opposite changes in outside cost. [The imported proof](../radial-replication/gate-rank/proof/README.md) also gives a panel where rank and loss move on different observations.

## What changed on the fresh panels?

The ordinary arm O used standard AdamW. VK shrank the accumulated second moment at one update, matched its adaptive step length to ordinary and kept the changed history. All changes below are edited minus ordinary at lag 31, VK versus O. Each panel contains 256 works × 150 targets. Results average three intervention times and 24 paired fits per scorer. Units are millinats per target. Lower is better for loss and log rank.

| Panel | Scorer | Δ log rank | Δ slack | Δ loss | Projected range for Δ slack |
|---|---|---:|---:|---:|---:|
| Manuals | Dot | −27.851 | +100.262 | +72.411 | [68.415, 138.111] |
| Manuals | Radial | −31.394 | +105.701 | +74.307 | [76.539, 142.563] |
| Projects | Dot | −82.347 | +6.870 | −75.477 | [−9.089, 22.183] |
| Projects | Radial | −82.457 | +8.251 | −74.206 | [−5.824, 22.305] |

[Calculation](panel.py) · [Output](panel.log) · [Corrected tables](../source-reversal/tests.csv) · [Arm scores](../source-reversal/scores.csv)

The study reports savings, ordinary minus edited. Thus Δ slack equals the rank saving minus the loss saving. Subtract the upper bound on loss saving from the lower bound on rank saving, and conversely, to project the existing simultaneous interval rectangle. This covers the true difference whenever both original intervals cover. It inherits the approximate bootstrap assumptions and can be wider than direct paired inference. This is a derived diagnostic after scoring. The positive manuals range establishes a rise in the combined costs under those assumptions. The hidden components require further measurements. The original primary manuals NLL reversal criterion failed.

## Bounds and information theory

Each of the N−r trailing probabilities is at most p, even when tied. This gives a stronger bound on the leading mass when p < 1/N.

    M ≥ m = max(rp, 1 − (N−r)p)
    outside cost ≤ −log m
    competition cost ≥ log(m/(rp))

Evaluate this per observed piece before averaging. Plugging mean rank and mean probability into the formulas would generally be invalid.

Let U be uniform over the leading set and P the full predictive distribution. On the support of U the probabilities Pᵢ are positive. Insert the average log probability of the leading pieces into the slack.

    slack = KL(U ‖ P) + mean_leading log(Pᵢ/p)
    outside cost ≤ KL(U ‖ P) ≤ slack

The second term is nonnegative by sorting. For the lower bound apply log z ≤ z−1 to z = rPᵢ/M and average over the leading set. These z values have mean one. Equivalently, subtracting outside cost from KL leaves the divergence to P conditioned on the leading set. Competition includes that divergence **and** the mean log advantage over the observed piece.

U depends on both the model and the observed piece. It is an artificial comparison distribution. This identity gives no estimate of the data distribution's entropy, the predictive entropy or the KL from the true data law. A rise in slack alone cannot diagnose overconfidence or identify an optimizer mechanism.

## Verification

[Manuals.lean](Manuals.lean) · [Audit](audit.log)

Run `./proof.sh` with Lean and Mathlib 4.23.0 and the [rank](../radial-replication/ranking/proof/Rank.lean), [mass](../radial-replication/city-transfer/proof/Slack.lean) and [reversal](../radial-replication/gate-rank/proof/Reversal.lean) files in the linked directories. It rebuilds 42 earlier checks and eight new statements, using warnings as errors and only propext, Classical.choice and Quot.sound. The proof concerns exact finite distributions and deterministic tie order. The empirical table and floating-point scoring are outside its scope. Run `python3 -B panel.py` for the checksum-pinned aggregate calculation.
