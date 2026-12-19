# Can the model start with what counting already tells us?

[Which ending belongs to which passage?](assignment/) · [Can a late correction catch up?](calibration/)

[Watch the original states move](https://www.raulv.dev/KAM/axis.html) · [The readout intervention](README.md) · [Numbers by site](prior-scores.csv) · [Paired tests](prior-contrasts.csv)

**Yes, in this small training run.** We gave the model a list of how often each token occurred in the training text. Before it had learned any context, it could already favor common tokens. After one pass, both models still predicted better. The benefit was about the same for dot attention and the nonlinear projected hinge.

![Frequency initialization reduced alignment at update 64 and improved final token perplexity in a matched training comparison](prior.svg)

## A change to one existing parameter vector

A language model assigns a score to each possible next token. There is a context-dependent part and a bias. Count each token $i$ among the training targets, add half a count, and call the result $f_i$. Add $\\log f_i-\\mathrm{mean}_j(\\log f_j)$ to the existing output bias **once**, before training. Keep the bias trainable. The other parameters and optimizer start unchanged.

Why logarithms? A softmax exponentiates each score. The common centering term cancels. If the original probability is $p_i$, the new initial probability is

$$q_i=\\frac{p_i f_i}{\\sum_j p_j f_j}.$$

If two tokens initially have equal odds and their smoothed counts are 9 and 1, their odds become 9 to 1. Later training can change them. This is a frequency prior. It does not optimize a Rényi entropy or correntropy objective.

We repeated six starts with three initializations in each reader. One used the usual start. The second assigned the offset to the correct vocabulary entries. A third shuffled the exact same numbers across token IDs using one permutation per start shared by both readers. The last comparison preserves the distribution of offsets and breaks their association with the token. Token frequency is also related to token length and spelling.

## What changed?

At 64 updates, the usual dot reader's last-block unit vectors had **83.42%** of their mean squared length in their common direction. With a frequency prior it was **4.11%** and with the shuffled prior **97.43%**. The centered effective dimensions were 7.52, 13.16 and 6.46 respectively. We measured these on 42,672 positions from 480 fitting hosts. All three began with identical hidden states. The aligned prior also lowered loss on separate evaluation prefixes. The comparison changes learned states and predictions together. It cannot establish how much of the gain came through that change in geometry.

| Dot reader | Web bits per byte | Web token perplexity | Web top-1 | Four-site bits per byte | Four-site token perplexity | Four-site top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Usual start, 216 | 2.72833 | 276.61 | 8.14% | 2.78842 | 295.28 | 8.17% |
| Frequency prior, 216 | 2.63570 | 228.54 | 9.55% | 2.68556 | 239.41 | 9.62% |
| Shuffled prior, 216 | 2.79974 | 320.46 | 7.04% | 2.84983 | 334.70 | 7.04% |

| Savings in bits per byte over the usual start | Web, dot | Web, hinge | Four sites, dot | Four sites, hinge |
|---|---:|---:|---:|---:|
| 64 updates | .139440 | .139442 | .143777 | .143779 |
| 216 updates | .092634 | .092630 | .102856 | .102827 |

At 216, adjusted intervals for dot savings were [.08571, .09758] on Web and [.09914, .10651] on the technical average. With both readers using the prior, the projected hinge saved .000021 and .000028 bits per byte against dot. Those point estimates are far below the .002 threshold. All 16 comparisons of the prior against ordinary or shuffled starts passed. None of the eight tests of a hinge advantage or differential benefit cleared all criteria.

## What would be too much to infer?

The frequency counts use one extra pass over **all** training targets. The 64-update model had already received a summary of tokens it had yet to train on. Even at initialization, Web loss was 3.298 versus 3.781 bits per byte. By update 216 the gap had narrowed. Starting ahead and finishing ahead does not demonstrate faster learning of context. A different final bias alone may account for some of the gain. These five sites have all been studied before. No conclusion about scaling, new publishers or a special KAM advantage follows.

## Reproduction and numerical checks

* Two causal blocks, width 48, 2,046 token IDs, 261,246 parameters in dot and six extra scalars in projected hinge. Six paired starts 7311 through 7316. 27,548 blocks covering 3,526,144 target bytes and 1,161,289 active target tokens. The held calibration group was excluded from counting and training. AdamW learning rate .002, same order, padding and 216 updates within a start. Center log counts in binary64 then convert once to the model dtype. Shuffle with NumPy default_rng(3800 + seed). Each loss sums canonical token losses divided by target bytes.
* Score all 67,927 token positions in 3,141 windows of 64 bytes on Web and four technical sites. Average site means equally for the latter. Geometric mean perplexity, mean accuracy. The [score table](prior-scores.csv) includes each start's bits per byte. The [geometry table](prior-geometry.csv) uses only fitting states.
* For each of 24 comparisons require an absolute difference of .002 bits per byte, adjusted interval excluding zero, five of six starts in that direction and the same sign after every single-group deletion. Pair 30,000 bootstrap draws at the host or local publication-day level, conditional on the six starts. Two-sided tails .025/24.
* An initial plain control exceeded a strict parameter replay tolerance of .00001. Before any treatment training, we documented a functional criterion after repeating the original code. All twelve raw reruns failed the strict parameter check. The largest difference outside the shared key bias was .000350. The largest batch-loss difference was under .00000048 and panel-mean discrepancy below .00000046 bits per byte. Three top predictions changed and all three remained wrong. Substitution of archived costs wherever available or archived controls everywhere preserved all decisions. The [exact key-bias symmetry](keys/) explains why some changes are invisible under real arithmetic. Other parameters also changed.
* Independent replay matched 452,304 fresh window scores to within 3.42 × 10⁻¹³ bit and every corresponding hit count. All 72 rows in the primary and substitution comparisons reconciled. Run `python3 check.py` to check aggregate arithmetic and decision rules. Raw text, checkpoints and resampling inputs stay outside this release.
