# Can a useful correction be explained by token identity?

A model can discover that memory works well after a particular word. Every occurrence of that word then receives the same advice. A second model might use details of each sentence to tell when the advice helps. **How much would still work if we shuffled the advice only among occurrences of the same word?**

[Lean decomposition](Exchange.lean) · [Loss and permutation](Contrast.lean) · [Weighted results](Weighted.lean) · [Numerical example](example.py) · [Audit](audit.log)

## An eight-row example

The reader gives memory a 50% chance of including the answer on each row. On four rows ending in A, the outcomes are hit, hit, hit, miss. On four rows ending in B they are miss, miss, miss, hit. We add a number to the log odds of a hit. Inside and outside the suggested set, relative token probabilities are unchanged.

One correction adds 1 after A and subtracts 1 after B. Another adds 0.5, 0.5, 0.5, −1.5 after A and the opposite numbers after B. The latter is a constructed direction to illustrate the algebra. It uses outcomes and is unavailable for forecasting.

| Correction | Between IDs | Within IDs | Mean savings | Mean after shuffling | Difference |
|---|---:|---:|---:|---:|---:|
| Only token identity | 0.250 | 0 | +0.129885 | +0.129885 | 0 |
| Centered within each ID | 0 | 0.375 | +0.287236 | −0.087764 | +0.375 |

The last three columns are nats per token at unit scale. The program enumerates every one of the 576 permutations that preserve IDs. A good average score can coexist with zero ability to tell occurrences apart.

## What the proof separates

For observed token $i$, let $q_i$ be the predicted probability of a hit, $H_i$ its observed indicator, $e_i=H_i-q_i$ its signed error, $h_i$ a proposed log-odds edit and $w_i$ a nonnegative weight. The key $g(i)$ may be a last token or a pair. Write $W_g$ for its total weight and put bars over weighted means within a key. Zero-weight groups contribute zero.

The first-order gain $M=\sum_i w_i e_i h_i$ splits exactly.

$$M=\underbrace{\sum_g W_g\bar e_g\bar h_g}_{A\text{ between IDs}}+
\underbrace{\sum_i w_i(e_i-\bar e_{g(i)})(h_i-\bar h_{g(i)})}_{C\text{ within IDs}}.$$

To see this, write each variable as the group average plus a deviation. Both cross terms vanish because weighted deviations sum to zero in every group. This is a decomposition on a **fixed table**. Sampling noise, variation in the sources and genuine shared structure can all contribute to $A$. An observed between-ID component does not demonstrate memorization of an identity during fitting.

At scale $t$ the total categorical log-loss saving is $G(t)=t(A+C)-P(t)$, where $P$ is the weighted sum of forward KL divergences from the original to the updated binary probabilities. This uses the [existing subset reduction](https://github.com/Jibby2k1/KAM/tree/6a4a061e828a61faad336c8c768535169b447868/docs/research/learning-geometry/error-neighbors/proof). The terms $A$ and $C$ describe the direction of the edit. They do not split the movement cost.

Centering only the edits by subtracting their group means leaves signed gain $C$. There is some positive scale at which these centered edits improve this table **if and only if** $C>0$. This holds for unequal weights, including different per-token contributions from different sites. Centering on evaluation groups describes a diagnostic. To implement it prospectively one must estimate group means without future observations.

## What a shuffle measures

For equal row weights let $\pi$ be uniform over permutations preserving each key. Shuffle the fixed edits, leaving the original probabilities, labels and keys in place. For every occurrence the average shuffled edit equals its group mean. Hence $\mathbb E_\pi M_\pi=A$. The centered edit has zero expected signed gain under this null and nonpositive expected log-loss savings.

When the original hit probability is constant inside each group, the total cost is invariant under permutation. Then $G(t)-\mathbb E_\pi G_\pi(t)=tC$ exactly. If the base probability varies, the correction is

$$G(t)-\mathbb E_\pi G_\pi(t)=tC+\mathbb E_\pi P_\pi(t)-P(t).$$

Both costs lie in the same interval from zero to $t^2\sum_i h_i^2/8$ for unit row weights, so the absolute discrepancy from $tC$ is at most that upper endpoint. In a three-row example with all hits, probabilities 0.75, 0.5, 0.25 and edits 1, −2, 1, the within-ID term vanishes yet the original minus shuffled mean gain is −0.011311 nats per row. [Exhaustive check](example.log).

The exact permutation statements use uniform row weights. A single random shuffle, a shuffle of training errors followed by refitting, or a uniform shuffle across rows of unequal weight is a different control. These results do not supply a hypothesis-test significance level.

## What holding out identities controls

For the specific lookup that assigns an ID the sum of its weighted training residuals, the prediction on a wholly unseen key is zero. The corresponding saving is exactly zero for every scale. This argument does not cover a shared intercept, continuous embeddings or a model already familiar with the tokens. To test those effects, block identity access in the fitted correction and compare it with the same fixed base forecast.

## Reproduction

Use Lean 4.23.0 and Mathlib v4.23.0 with compiled libraries on LEAN_PATH. Supply PC80 and PC95 as paths to the four [earlier binary files](https://github.com/Jibby2k1/KAM/tree/6a4a061e828a61faad336c8c768535169b447868/docs/research/learning-geometry/votes/moments) and the two subset files linked above. Use absolute paths, or paths relative to this folder. The [runner](proof.sh) verifies [six dependency hashes](BASE.sha), compiles with warnings as errors and checks the listed axioms for each theorem. Run it with `bash proof.sh`. There are 37 new statements. The only reported axioms belong to the standard set of propext, Classical.choice and Quot.sound. Run `python3 -B example.py` separately to reproduce the numbers and 1,024 additional checks.
