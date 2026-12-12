# The shortcut can be a stage of learning

In a four-record lookup task, two names share the last letter. The requested bit and the bit on that other name can change independently. After 512 updates the raw dot decoder responded almost equally to both. By 2,048 updates it usually followed the requested bit. Giving the decoder a fixed summary of each whole name brought that separation forward.

![Score response across training](learning.png)

## Reading the curves

The solid lines describe how scores change as we flip bits, with all other inputs fixed. At step 512 the requested bit explained 50.4% of score variance in raw dot, and its same-ending competitor explained 48.2%. With pooled names the corresponding shares were 93.3% and 1.1%. For raw radial the shares were 49.3% and 38.8%, compared with 91.1% and 2.1% when pooled. These are averages of per-question variance shares. The dashed line counts a question only if every one of the 16 assignments gets the right answer. This descriptive decomposition followed inspection of the original four-epoch outcomes.

## How much does training time matter?

We continued all four models from the same 32 starts. The first 1,024 updates reproduced the original logits exactly. We kept the training inventory, optimizer and learning rate fixed and extended each run to 2,048 updates. Each cell below uses the paired lists in which every individual suffix letter is ambiguous.

| Model | Strict at 512 | Strict at 1,024 | Strict at 2,048 | Answer accuracy at 2,048 | Loss at 2,048 |
|---|---:|---:|---:|---:|---:|
| Dot, raw | 14.27% | 83.07% | 94.00% | 98.32% | .02677 |
| Dot, pooled | 90.03% | 97.89% | 99.09% | 99.76% | .01126 |
| Radial, raw | 18.19% | 76.58% | 98.12% | 99.41% | .01691 |
| Radial, pooled | 88.03% | 99.38% | 99.59% | 99.90% | .00563 |

![Individual learning trajectories](runs.png)

Of the runs below 50% strict success at 1,024 steps, three of five raw dot and seven of eight raw radial runs exceeded 90% by step 2,048. No previously successful run dropped below 50%. Some weak starts were slow learners. Two raw dot runs finished below 17%.

The test required 80% recovery plus raw performance within two points of pooled performance on both list types. Neither model passed. The one-sided lower bounds for raw minus pooled on distinct and paired lists were −5.57 and −15.49 points for dot and −5.49 and −4.80 points for radial. We used 20,000 paired resamples of starts and held families with a .05/4 lower quantile. The gap narrowed considerably, so a four-epoch comparison alone would overstate the longer-run advantage. We have no asymptotic convergence result.

## Changing the attention rule after training

At the original 1,024-step checkpoint, adding the key-length penalty to the pooled dot reader cost 10.91 strict points. Removing it from pooled radial cost 5.02. Reassigning penalties across heads cost radial 3.03 points. Each trained system relied on its own rule. Neither intervention establishes which one is better to train. [Frozen interventions](switch/REPORT.md) · [Why the shift in expected penalty equals symmetric KL](switch/THEORY.md)

![Changing the length of a key without changing its projection onto the query](switch/tilt.png)

[Test on ordinary next-token prediction](../../pieces/README.md)

## Why isolate each bit?

A high test score alone does not tell us which record a reader follows. Here every list contains three other records. One shares the third letter with the requested name, one shares the fourth, and one shares the last. All 16 assignments occur with equal weight. This lets us exactly separate the effects of the four bits on the predicted log odds.

Represent each bit by −1 or +1. For a fixed question, multiply each of the 16 scores by its requested bit and take the average. This is half the average score change from switching that bit alone. We repeat for the three other bits, then for all products of two, three or four bits. Together with the mean, these coefficients reconstruct the 16 scores exactly up to rounding. Their squares, excluding the mean, add to the variance. We compute shares per question before averaging. [Definition and limits](GEOMETRY.md) · [Numerical checks](geometry.py)

This analysis measures sensitivity to changing the assigned values. It does not identify hidden circuits. A large response share also cannot guarantee a correct decision. Fix the other three bits and call the log odds for positive and negative target values p and n. The correct signs require the following inequality.

$$\frac{p-n}{2} > \left|\frac{p+n}{2}\right|.$$

The response must beat the offset for every one of eight settings of the other bits. Adding a sufficiently large constant to all 16 scores leaves the variance shares unchanged but makes the reader answer positive every time. [Lean results](Response.lean) · [Axiom check](proof.log)

## Reproduction and limits

This study uses the opened [32-start replication](../README.md). It extends the training budget on all 128 fits and keeps the original 1,024-update decision intact. The held panel has 1,024 questions in 64 families per list type and all 16 value assignments. Each epoch has the same 16,384 training rows in a new permutation of question groups. Statistical intervals are conditional on this training inventory. The controlled benchmark provides fixed record positions. A simple hand-coded matcher solves it perfectly. These results do not measure language pretraining quality.

[Budget plan](PLAN.md) · [Paired estimates](results.log) · [Audit](audit.log) · [Frozen score experiment](switch/REPORT.md) · [Verified information identity](switch/THEORY.md)

Run report.py, chart.py and trajectories.py on the supplied aggregates. For the GPU reproduction, complete the parent pilot and confirmation first. Use the same tokens.npz as the confirmation and the same launch and receipt layout with train.py from this directory. Then run extract.py followed by geometry.py. The independent score intervention uses the original four epochs. Repeat the confirmation protocol with switch/train.py in the switch directory, using the same confirmation tokens. Run extract.py, analyze.py, effects.py and tilt.py there.
