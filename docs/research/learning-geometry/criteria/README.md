# When does a better error statistic give a worse prediction?

[Try the interactive examples](https://www.raulv.dev/KAM/criteria.html) · [Methods and replication](METHODS.md) · [Lean proofs](proof/) · [Previous chapter](../teaching/)

A memory suggests three possible next tokens. Does the correct token appear in that set? We want the reader to say how likely that is. This chapter follows one question from four predictions we can check by hand to tens of thousands of tokens of real text. **What should we reward the reader for learning?**

## 1. Two forecasters who get the average right

Imagine two hits followed by two misses. The error is the observed outcome minus the forecast probability.

| Forecast | Probabilities | Signed errors | Mean log loss ↓ | Error entropy ↓ |
|---|---|---|---:|---:|
| A | .9, .7, .1, .3 | .1, .3, −.1, −.3 | **0.231** | 1.359 |
| B | .2, .2, .8, .8 | .8, .8, −.8, −.8 | 1.609 | **0.693** |

Both expect exactly two hits. A gives more probability to the correct outcome on every row. B makes two large errors twice each. The repetition helps B on the last metric.

[Erdoğmuş and Príncipe](https://pubmed.ncbi.nlm.nih.gov/18244501/) studied learning from estimates of error entropy. To see how the choice of scale matters, use a finite Gaussian information potential with precision t, including self-pairs, and omit constants common to both forecasts.

$$V_t=\frac{1}{16}\sum_{i,j=1}^4 \exp[-t(e_i-e_j)^2],\qquad H_t=-\log V_t.$$

At t = 100, errors that differ by 0.2 contribute only exp(−4) ≈ 0.018. In A only four pairs are exact repeats, including the diagonal. In B eight pairs are exact repeats. [The proof](proof/) establishes that B gets lower error entropy for **every t ≥ 100**. It also shows why a kernel measuring similarity to zero can fail on a different example. The result concerns these criteria and fixed samples. Whether optimizing them helps a particular model is an empirical question.

## 2. Which parameters carry the signal?

Take the state after processing **one visible token** at its actual position. Its attention weights must be one because there is only one choice. Changing queries and keys left every tested state identical. The extra classifier can still use the token embedding, position, normalization, value transformations and feed-forward layers. The original language model and adaptive memory forecast still have the full prefix.

![Every order of inserting the five groups of learned weights, the effect of replacing nonlinear responses and scores across checkpoints](paths.svg)

We tested all 32 combinations of initial and trained weights and averaged contributions across all 120 insertion orders. At unit edit strength the trained state beat the initial state by 4.752 bits per 1,000 bytes on Web and 3.923 on technical text. The feed-forward layers accounted for 3.571 [0.197, 6.975] and 2.943 [−0.199, 6.580], respectively. That is roughly three quarters of each observed gap. Only Web cleared the contribution rule. These fractions describe the score difference under this intervention.

**Does the nonlinear part matter?** We fitted the best affine approximation to each feed-forward response on its allowed training inputs, retaining the original normalization and residual additions. Changing the first block alone cost 2.554 [0.316, 4.722] Web and 1.688 [−0.014, 3.302] technical. Changing the second cost 0.647 and 0.814. The affine approximations were substantially less accurate on unseen token identities. Keeping the nonlinear residual but shuffling its channels gave an inconclusive comparison. This leaves open how much is due to the particular nonlinear features, shifts in the inputs or other differences between the functions.

**What changed during learning?** The state used fewer effective dimensions at update 64 than at 216. Yet the model made better corrections at 216. A single dimension statistic cannot explain the trajectory. [All swaps](paths/means.csv) · [Affine controls](affine/decisions.csv) · [Simulation checks](paths/sensitivity.csv)

## 3. Do similar states need similar corrections?

We let a classifier use the exact token pair, frequency, and visible confidence cues. Then we asked whether nearby hidden states improved that calibrated forecast. A new example can look up the mistakes made on other hosts where the original model was similarly confident. The most tightly controlled version compares examples ending in exactly the same pair of tokens. Unlike the layer experiment, this test deliberately allows matching identities.

![The average direction looks promising for identical token pairs. Calibrated extra savings are close to zero.](errors/errors.svg)

On Web, calibration alone saved **2.943** bits per 1,000 bytes over adaptive memory. Adding the neighbor rule for identical pairs saved another **0.010** [−0.021, 0.045]. On technical text it added **0.0008** [−0.021, 0.023]. Five out of six fits in each design chose zero strength on development data. The evidence supports keeping the simpler forecast.

**The link to the four predictions.** In the Web comparison with a different previous token, the nearest half of examples had higher average error similarity than the whole candidate pool at kernel width 0.25, and lower similarity at width 1. The examples and their predictions stayed fixed. These descriptive [kernel measurements](errors/similarity.csv) do not establish a learning advantage.

### What we can defend

We located a change in how one-token states support a memory correction. The numerical evidence is strongest for the first feed-forward block on Web text. A trained representation beating an untrained one leaves open whether the learned correction beats a strong simple reference. None of these tests cleared the rule for changing the forecast across both families. All panels were previously examined. No new pretraining run or advantage of KAM over dot attention follows from these diagnostics.
