# Better perplexity can hide a worse ordering

![Loss and rank contrasts for the two panels](comparison.png)

## What changed

A model can give the right word more probability while giving even more probability to several competitors. Moving from 1% in second place to 2% in fifth place cuts log loss by log 2 while the rank gets worse. The averages in this study show the two metrics moving apart. They do not require the same individual predictions to exhibit both changes.

On the five text sources, uniform smoothing gave the best mean calibrated perplexity among the four objectives for both decoders. Count guidance gave the best mean log rank. On municipal transcripts, count guidance led on both. The strongest evidence for a role of context comes from the shuffle control. Keeping the advice paired with its own input beat shuffling it on both measures for both attention rules and both panels. This is evidence for the value of matching the training signal to the input. The teacher sees just one preceding token, so the test cannot establish long-range retrieval.

| Attention | First-pass target | Text perplexity | Text log rank | Speech perplexity | Speech log rank |
|---|---|---:|---:|---:|---:|
| Dot | Ordinary | 168.65 | 3.1477 | 176.39 | 3.3091 |
| Dot | Counts | 165.82 | **3.1363** | **171.67** | **3.2884** |
| Dot | Uniform | **162.57** | 3.1504 | 179.51 | 3.3144 |
| Dot | Shuffled counts | 168.17 | 3.1482 | 178.25 | 3.3134 |
| Radial | Ordinary | 166.66 | 3.1398 | 172.18 | 3.2931 |
| Radial | Counts | 163.23 | **3.1254** | **166.85** | **3.2695** |
| Radial | Uniform | **160.43** | 3.1427 | 175.12 | 3.2985 |
| Radial | Shuffled counts | 166.22 | 3.1400 | 172.73 | 3.2923 |

Lower is better. Perplexity is exp(mean calibrated log loss). All summaries weight the five text sources or three governments equally. Bold marks the best point estimate within an attention rule. The tests distinguish the preselected contrasts.

## Accounting for the reversal

For radial attention on text, changing from count guidance to uniform smoothing increased the log-rank floor by 17.30 millinats per token [12.22, 22.31]. Loss above that floor fell by 34.65. Together these changes reduced calibrated loss by 17.35 [7.98, 28.64]. On speech the floor increased by 28.99 [14.42, 42.50] and the remainder increased by 19.38, raising loss by 48.38 [29.58, 65.98]. This is a decomposition of averages. It leaves the cause of the difference between domains open.

Under uniform smoothing radial attention reduced calibrated loss relative to dot on both panels. Its log-rank difference on text was −7.70 [−16.85, 0.37] millinats, so it missed the two-endpoint criterion there. Speech passed both endpoints. This limits the architectural claim across training objectives.

![Training trajectories of three interventions versus ordinary training](curves.png)

The strongest sampled rank improvement from aligned advice appeared at step 128 in both panels. It narrowed while advice was still active. The timing alone cannot establish why it faded. Both replays used the same underlying starts as the earlier study. An independent calculation reproduced all 28 estimates, intervals, counts and decisions. We verified 504 fingerprints for 72 fits. The 36 additional training replays ran in eight L4 jobs totaling 1,538 GPU seconds.

## What was held fixed

The [previous study](../ranking/README.md) compared ordinary labels (L) with count guidance (C). For C, 10% of the target distribution comes from a smoothed table of which token follows the last one, built without the recipient training fold. We now compare uniform smoothing (U), which spreads the same weight equally over the vocabulary, and shuffled advice (P), which reassigns the teacher rows among documents within a source and fold. Shuffling preserves the set of distributions but breaks their association with the input.

The first 1,024 updates use the specified training target. The second 1,024 use ordinary labels alone. All fits use the same training order, 2,046-token vocabulary and 9,830,400 target presentations. Each checkpoint uses one positive inverse temperature chosen on separate development data. No teacher is required at evaluation. Dot and radial use the same parameter shapes. The radial score subtracts half the squared key norm from each query–key inner product before scaling.

We examine the first 256 windows per source on Reuters, reviews, XSum, arXiv and C4, 192,000 positions total. The second panel contains 616 MeetingBank meetings from Denver, King County and Alameda, 92,400 positions. Each government gets equal weight. Both panels had been used before. Aggregate endpoint loss and top-one accuracy for the first panel were known when we registered the tests.

All primary contrasts use the final checkpoint. We drew 180,000 paired samples over nine matched starts and either blocks of 32 windows within each text source or 104 shared calendar months for meetings. The intervals adjust over all 28 comparisons by Bonferroni. A directional decision also requires at least eight favorable starts and, for speech, favorable means in every government. We require both loss and log rank to improve in each panel before advancing a comparison. Unresolved intervals leave room for both benefit and harm.

## What the mathematics predicts

For a fixed context, a mixture of the true next-token distribution and the teaching distribution minimizes the corresponding population log loss under the assumptions in the [Lean proof](proof/README.md). With a uniform teacher every probability gap shrinks by the same fraction, so the ideal order stays fixed. With 10% conditional advice, the runner-up overtakes the leader exactly when the teacher favors the runner-up by more than nine times the native gap. Equality gives a tie. [Try a two-word example](https://www.raulv.dev/KAM/smoothing.html).

Real models share parameters across contexts and train on finite samples. We also withdraw the advice halfway through. These facts prevent treating a population ordering theorem as a guarantee about a fitted network. The exact identity for the observed token is loss = log rank + nonnegative remainder. The remainder includes score spacing and allocation to other tokens. It need not disappear under temperature scaling.

[Protocol](PLAN.md) · [Simultaneous intervals](tests.csv) · [Training curves](trajectory.csv) · [Source scores](by_source.csv) · [Formal statements](proof/Smoothing.lean) · [Axiom audit](proof/audit.log)

The analysis scripts use private token arrays, recorded training traces and earlier score archives. The public folder contains the code and aggregate results. It does not distribute the source texts or weights.
