# How can rank improve while log loss gets worse?

Rank counts how many alternatives beat the correct token. Log loss measures how much probability the model assigns to that token. A rival can drop below the target even as the target loses probability. There is a second possibility at the dataset level. **Average rank can improve and average loss can worsen even when no individual token shows both changes.**

## Three terms per prediction

Sort tokens by decreasing probability, breaking ties in favor of the smaller token ID. For a true token with probability p>0, let k be its one-based rank and M the total probability of the first k tokens, including the target. The [earlier ranking proof](../../ranking/proof/README.md) defines this order. The [earlier mass decomposition](../../city-transfer/proof/README.md) splits the loss for a specified leading set. Here we apply both results to the actual leading sets, allowing the set to change between predictions.

$$
 -\log p=\underbrace{\log k}_{R}
   +\underbrace{\log\!\left(\frac{M}{kp}\right)}_{C}
   +\underbrace{(-\log M)}_{O}.
$$

- **Rank cost R** falls when the target overtakes other tokens.
- **Concentration cost C** measures how far below the leading tokens' mean probability the target sits. It is zero when the target ranks first.
- **Outside cost O** rises when the leading set contains less probability. The mass outside is 1−M. The cost is its effect through −log M.

Both extra costs are nonnegative because kp ≤ M ≤ 1. With changes measured as new minus old, log rank improves while NLL worsens exactly when

$$
 0 < -\Delta R < \Delta C+\Delta O.
$$

One of the two costs must increase by more than half the rank saving. If the new rank is first, the outside cost alone must rise by more than the entire rank saving. The terms describe changing sets, so differences in M can also reflect which tokens have entered or left the set.

## Two explanations with identical observed scores

In every row the **first** token is correct. These are constructed normalized examples.

| Assignment | Probabilities | k | M | M/(kp) |
|---|---|---:|---:|---:|
| Original | .23, .39, .34, .04 | 3 | .96 | 1.391 |
| More concentrated | .22, .76, .01, .01 | 2 | .98 | 2.227 |
| More dispersed | .22, .35, .215, .215 | 2 | .57 | 1.295 |

Both alternatives save log(3/2) in rank and cost log(23/22) in NLL. In the concentrated case the outside cost falls while the leading rival takes most of the probability. In the dispersed case concentration improves while the outside cost rises. Lean checks both strict comparisons and the equality of the reported rank and NLL across alternatives.

## The same averages can disagree for separate reasons

Take two equally weighted examples starting from the original row. On one, change to (.23, .35, .21, .21). Rank improves from third to second with unchanged loss. On the other, change to (.22, .39, .35, .04). Rank stays third while loss rises. The panel has lower mean log rank and higher mean NLL. **Neither example improves rank while losing probability.**

The theorem `panel_reversal` proves the threshold above for paired weighted means. The theorem `four_events` separately partitions each weighted change into rank improvements with rising loss, improvements without rising loss, unchanged ranks and worsened ranks. The same denominator must be used across all four contributions. Conditional averages within events need their event frequencies as multipliers. These identities alone cannot establish which mechanism dominates in a trained model.

## Verification

[Reversal.lean](Reversal.lean) uses exact real arithmetic and a finite ordered vocabulary. Run `sh proof.sh` with Lean and Mathlib 4.23.0 available and the two sibling studies in place. The [audit](audit.log) records the source digests, 20 new theorems and 22 dependency checks. All passed with warnings treated as errors and only propext, Classical.choice and Quot.sound. The proof does not verify floating-point handling of ties or the experimental replay.
