# Can a memory reader teach a decoder to predict better on its own?

The memory reader predicted the training text better than the frozen short-context decoder. Its perplexity was **28.18 versus 41.44**. Yet after training, the students taught by the short-context decoder predicted better on all three evaluation panels. The comparison held for each seed. At evaluation, the memory student predicted **whether the next token was in memory** more accurately in log loss. It lost more on **which token to predict**.

![The memory teacher has lower perplexity on the training text, yet students taught by the frozen decoder retain larger gains on all three panels. The loss decomposition shows a small gain in group prediction and a larger cost within groups.](decoder-teacher.png)

## How to read the experiment

Imagine a report about interest rates. The reader can direct more probability toward words mentioned earlier. Its student sees only the short context. The key question is what the student can learn from those extra probabilities once long memory is removed.

We started all students from the same decoder and optimizer state within each of three seeds. After 8,832 updates, we froze the teacher. The teacher assigned probabilities to every possible next token from the visible prefix. For each prediction the student received 75% weight on the observed word and 25% on the teacher’s probabilities. The ordinary baseline used the observed word alone. **Self-distillation** used the frozen short-context decoder as teacher. It controls for the benefit of learning from a softer version of the original decoder’s beliefs.

A copy gate decides how much probability to draw from a distribution of votes over remembered tokens. The peak gate uses the largest vote and the sum of squared votes. The learned gate instead uses the entropy of a learned distribution within memory and its total variation distance from the decoder’s distribution there. Both gates use 14 coefficients and share the other features. The learned cues also use an earlier six-weight adjustment. **Equal mixture** averages the two teachers’ token probabilities. It was the primary comparison and has access to both fitted gates. Every student has the same 2,188,680 trainable decoder parameters.

## What changed after 128 updates?

Standalone perplexity is the exponential of token-weighted log loss averaged across the three paired seeds. Lower is better. The first row shows where all students started.

| Student training | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Before continuation | 35.576 | 40.067 | 48.125 |
| Ordinary | 36.387 | 38.874 | 47.230 |
| Self-distillation | **36.067** | **38.740** | 46.978 |
| Fixed copy gate | 36.168 | 38.815 | **46.937** |
| Peak gate | 36.160 | 38.829 | 47.068 |
| Learned gate | 36.156 | 38.810 | 47.050 |
| Equal mixture | 36.158 | 38.818 | 47.058 |
| Shuffled peak | 39.836 | 42.584 | 50.671 |
| Shuffled learned | 39.828 | 42.576 | 50.659 |
| Shuffled mixture | 39.832 | 42.580 | 50.665 |

On the web panel all students lost ground from their starting checkpoint. The mixture limited the loss to 16.22 millinats per target compared with 22.53 for ordinary training. On APNIC and DataCite the mixture improved from its own starting point by 31.65 and 22.42. These are distinct questions from which training objective performed best.

### Paired evidence

Gain is the comparator’s loss minus the first student’s loss, in millinats per target. Positive favors the first student. Brackets show paired 95% intervals.

| First student versus comparator | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Mixture vs ordinary | +6.31 [5.56, 7.09] | +1.43 [0.92, 1.94] | +3.64 [2.40, 5.44] |
| Mixture vs self | −2.52 [−2.86, −2.19] | −2.04 [−2.33, −1.73] | −1.72 [−2.67, −0.13] |
| Mixture vs fixed copy | +0.28 [−0.19, 0.71] | −0.09 [−0.50, 0.27] | −2.57 [−3.77, −1.64] |
| Learned vs peak | +0.11 [−0.01, 0.23] | +0.49 [0.37, 0.60] | +0.40 [−0.28, 0.80] |

The mixture failed the prespecified test. On the web panel it needed at least 0.5 millinats per target in each seed over ordinary training, self-distillation, fixed copy and its own shuffle, with every paired lower endpoint above zero. It cleared ordinary and the shuffle. Its average penalty on web targets outside memory was 1.097 millinats per miss against an allowed 1.0. Both publisher means versus ordinary were positive.

Separate claims about the mixture and learned cues failed too. Those required the same control, miss and publisher checks for the candidate, plus a web advantage of at least 0.1 in every seed with a positive lower endpoint and positive mean gains on both publishers. The mixture had to beat both individual gates. The learned gate had to beat peak. The learned gate’s three web gains over peak were 0.063, 0.103 and 0.157.

## What the student retained

For a prefix, split the vocabulary into remembered tokens and all others. Let C be the group containing the observed token y. Any positive student distribution u obeys

$$
-\log u(y) = -\log u(C) - \log u(y\mid C).
$$

The first term asks whether the next token belongs to memory. The second asks how much probability the decoder assigns to the actual token within its group. Both terms are measured after removing the reader. Group membership is used only to score the decoder.

| Mixture relative to self-distillation | Group gain | Within-group gain | Total |
|---|---:|---:|---:|
| Web | +0.402 [0.285, 0.522] | −2.926 [−3.228, −2.624] | −2.524 |
| APNIC | +0.753 [0.637, 0.878] | −2.788 [−3.073, −2.499] | −2.035 |
| DataCite | +0.898 [0.647, 1.219] | −2.613 [−3.395, −1.307] | −1.715 |

Each row adds up before rounding. The component intervals are exploratory. This identity locates the difference in prediction loss. It cannot establish whether information missing from the shorter prefix, optimization or another mechanism produced it.

The shuffles kept each teacher’s probability on memory, its entire outside distribution and its entropy fixed. They rotated probabilities among token identities inside memory, disturbing native probabilities too. On the training text the average total variation distance between mixture and shuffle was 0.624. The distance between learned and peak teachers was only 0.044. The shuffled teacher was a severe disruption. Beating it gives little evidence about small architectural improvements.

## Scope and checks

* The continuation contained 63 San Francisco Fed articles and 65 Public Domain Review articles, previously scored on older models. The first eight admitted windows in text order for each article formed a single batch. We used one update per article in publication order, totaling 121,491 target positions. Earlier words could appear in later prefixes within an article. No update from that article was applied before its batch. These publishers are training data for this branch.
* All nine arms used the same three seeds, ordered batches and restored AdamW states, learning rate 0.00003 and gradient clipping at one. The teacher received masked labels and no gradient. Altering later inputs left earlier predictions unchanged on four checked batches. Every arm clipped its gradient at every update. Equal exposure and parameter counts do not establish equal optimization difficulty.
* We reconstructed the earlier training orders. In the **preceding** 128 updates at steps 8,705–8,832, 910, 899 and 921 of 1,024 windows repeated from the previous 512 updates across the three seeds. Those exposures should be counted as training under reuse. The new article batches were screened against 39 earlier roles comprising 177,815 windows. The audit found no matching normalized targets, case-folded 64-byte spans or 13-word sequences. It cannot exclude unrecorded sources, paraphrases or shorter overlap.
* The 128 web hosts for gate fitting, 64 for calibration and 64 for diagnostics were separate. The 64 diagnostic hosts and both publisher panels were outside the recorded decoder fitting batches. Earlier models had been scored on all 256 web hosts. APNIC and DataCite had also been examined. This is an exploratory test on known panels.
* Intervals use 24,000 paired draws with PCG64 seed 731952, resampling 64 web hosts (53,999 targets), 44 APNIC dates (68,510) or 31 DataCite dates (36,896). All students and seeds stay together within each draw. Intervals are unadjusted and conditional on the three fits. The comparison covers a fixed teaching dose and this short continuation. It cannot establish a general pretraining benefit or superiority over dot attention.

[Aggregate scores and diagnostics](DECODER_TEACHER_RESULTS.json) · [Arithmetic checks and paired estimator](decoder_teacher_analysis.py) · [Figure source](plot_decoder_teacher.py)

Run `python decoder_teacher_analysis.py` to check the reported arithmetic and decisions. Run `python plot_decoder_teacher.py` with Matplotlib installed to redraw the figure. The paired estimator accepts grouped loss sums and target counts with NumPy. The aggregate release omits group-level records, so those inputs are needed to regenerate intervals.
