# A causal query over real tokens

## What was trained

Each seed trains its own small causal transformer for 512 updates on 16,384 randomly ordered FineWeb-Edu windows. This uses 2,097,152 next-token transitions at context lengths 1–128. The decoder has two layers, three attention heads per layer and hidden width 96. The vocabulary has 2,046 prediction classes after removing padding and start symbols. We freeze the resulting network, including its original token output weights. Its existing self-attention projections stay fixed.

The new retrieval head scores seen token types. In a 129-token window with indices 0 through 128, the hidden vector at input index t predicts token t+1. Let xₜ contain a constant and the first seven coordinates of the final normalized hidden vector. At t = 64,…,127, look back over input indices t−63,…,t. For token v with latest occurrence j in this range, use the context immediately **before** that occurrence as its key. Add

    xₜ W xⱼ₋₁ᵀ / √8

to the native output logit for v. All other bonuses are zero. W is an 8 × 8 query matrix initialized to zero. This lets the model learn how strongly one past context should influence a prediction in another. The logit at the current position never reads the target or its future. The head sees the same text as the frozen decoder. It does not extend the native context length.

Each arm gets 64 updates on 4,096 different windows, 262,144 labels in total. The decoder fits, query fits and held scores use disjoint host pools. One training batch consists of 64 windows and 64 positions per window. Each seed uses the same saved order across optimizers. No seed reuses an adaptation window within its trajectory. All four trajectories finish before held features are extracted for that seed. Every target including every miss is scored.

## Why the small calculation is exact

Partition the words into distinct recent types and the complement. Only recent types receive bonuses. The conditional distribution within the complement therefore stays equal to its native distribution. For a miss we add the native negative log conditional probability inside the complement to the grouped loss. KL between successive forecasts has zero conditional term and equals the grouped KL. Duplicate slots have zero features and numerical zero probability. A dense CPU fixture compares the original and reduced computations on hits, misses and duplicate keys.

For each group let φ be its flattened outer-product feature divided by √8, zero for the complement. With probabilities p and observed group y, the per-token gradient is Eₚ φ − φᵧ. The Hessian equals the model Fisher, Covₚ(φ). We average these matrices across the training batch. Fisher uses the negative gradient preconditioned by the inverse Fisher after adding 0.001 times the mean diagonal to each diagonal entry. The whitened comparator instead left-multiplies the ordinary negative matrix gradient by the inverse of the first batch's uncentered query-input second moment C. This is equivalent in the original coordinates to stepping on inputs whitened once by C⁻¹ᐟ². It only addresses query input scale.

At every step vanilla Adam at learning rate 0.015, with bias correction and no decay, sets the reference KL. For each other arm we solve by bisection for positive length along its own ray at its own parameters. With score change h, KL(p || softmax(log p + s h)) = log Eₚ exp(s h) − s Eₚ h. Its derivative vanishes at zero and its second derivative is a variance, positive for a nonconstant score change. This gives a unique positive solution for a positive target when a nonconstant row is present. The recorded discrepancy uses the actual before and after probabilities. The fit does not match held KL, compute or parameter norms.

For the realized step, the exact NLL change is Eₚ h − hᵧ + KL(old || new). The absolute error from replacing KL by Varₚ(h)/2 is at most (max h − min h)³/6. Along the logit line the third derivative is the third central moment, bounded in magnitude by that cubed range. These checks use the full realized change for each held prediction.

## How to read the estimates

Scores are token-weighted. The endpoint is update 64, and the trajectory mean gives equal weight to each of updates 1–64. A gain subtracts Fisher NLL from comparator NLL. Per-step savings relative to the frozen decoder use the total change divided by 64. Perplexity exponentiates the seed-averaged NLL. Each of 24,000 bootstrap draws resamples eight whole seed trajectories and 64 whole host groups independently with replacement. The same seed and host multiplicities carry all methods and times. The denominator counts tokens on resampled hosts, multiplied by the number of sampled seeds. Two-sided percentile limits are pointwise. Seed-only and host-only calculations hold the other axis fixed. Shared text and a small seed count limit precision.

The Web development panel was used in earlier research. None of its hosts contribute gradients here. The protected archive was screened again for exact host and window collisions and for shared contiguous 32-token sequences with held windows. This does not exclude paraphrases or related websites. The experiment tests this initialized output query at one budget with a fixed Adam learning rate. It cannot establish a general advantage for optimizing all parameters or a speedup at matched compute.
