# The same errors can teach opposite lessons

[Try the experiment](https://www.raulv.dev/KAM/error-neighbors.html) · [Methods](METHODS.md) · [Proofs](proof/) · [All comparisons](neighbors/decisions.csv) · [Learning and controls](origin/decisions.csv)

A reader sees the start of a sentence. Three old documents suggest possible next tokens. Should the reader give those suggestions more probability? A useful first question is simpler. **Is the correct answer anywhere on the list?**

In two experiments on previously examined Web and technical text, similar contexts helped predict errors in the probability of a hit. Shuffling the same errors weakened the correction. A simple linear model that could read the network’s hidden state was competitive with the more elaborate method. We looked inside that result.

![Prediction savings as the source of the extra features changes](origin.svg)

## 1 · Why the distribution of errors can miss the answer

A reader gives four tokens probabilities 30%, 20%, 15% and 35%. Memory proposes the first two. Their total is 50%. Two equally likely contexts have opposite outcomes. One answer is on the list, the other is outside it.

Suppose that in four similar cases the reader made an error of +½ for the first context. In four others the errors were −½ for the second. Adding the first four and dividing by their summed forecast variances plus ¼ gives $2/1.25=1.6$. Use that to raise the log odds of a hit in the first context and lower them in the second. Then swap which errors each context receives.

| Same eight errors | Average Gaussian similarity of error pairs | Hit probability on first context | Mean log loss saved |
|---|---:|---:|---:|
| Matched | 0.803265 | 83.20% | +0.509246 nats |
| Exchanged | 0.803265 | 16.80% | −1.090754 nats |

Every error value survived. Every unweighted average over all error pairs survived. The advice reversed. Moving the errors between contexts changes what the learner can infer from them. This exact example uses a Gaussian width of one and includes self-pairs. [Run it locally](proof/check.py).

The connection to [Príncipe and colleagues’ work on information theoretic learning](https://arxiv.org/abs/1301.3551) is the choice of what to measure. A distribution of errors answers a different question from the relationship between errors and nearby states. The signed correction below is our experiment. No neural mutual information estimate is needed.

## 2 · How a binary prediction changes language-model loss

Let $q$ be the total forecast probability of the proposed set, $H$ equal one if the answer is in it, and $h$ be a predicted change in log odds. Multiply every proposed token probability by $e^h$, leave the rest alone, then normalize. Within either group all odds ratios stay fixed. The normalizer is $1-q+qe^h$, so the saving on the actual token is

$$\log(p'_y/p_y)=Hh-\log(1-q+qe^h).$$

There are two contributions. The signed term $(H-q)h$ rewards moving the right way. The cost is the KL divergence from the old Bernoulli forecast to the new one. That cost is always nonnegative. Even advice pointing the right way can cost probability if it moves too far.

On any fixed weighted table, some positive multiple of an edit direction helps **exactly when** its mean signed term is positive. This is a statement about a given table of outcomes. Whether it carries to another source is empirical. [37 statements checked in Lean](proof/README.md).

## 3 · Can we anticipate the errors on other documents?

The baseline already knows the model’s forecast and can learn how much to trust memory from thirteen cues. We calibrate its hit probability using confidence and token frequency. For every training host we estimate its errors using a model fitted without that host’s fold. For a new prediction, the kernel weights errors by how similar the earlier cues and hidden states are. We exclude neighbors with exactly the same two-token key.

We also permute the errors inside confidence and token-frequency bands. Each version chooses its own scale on separate development hosts. Here are held savings over the named reference, in **bits per 1,000 bytes**. Positive favors the first method.

| Contrast | Web | Four technical sites |
|---|---:|---:|
| Signed neighbors vs permuted errors | +1.784 [0.927, 2.630] | +1.027 [0.612, 1.431] |
| Signed neighbors vs calibration alone | +1.788 [0.772, 2.798] | +0.909 [0.414, 1.395] |
| Signed neighbors vs direct linear state correction | −0.554 [−1.377, 0.254] | −0.080 [−0.509, 0.352] |

On Web, advice from similar contexts earned 3.050 bits in the signed term and paid 1.262 in forecast change. After the shuffle it earned 0.192 and paid 0.188. The error histogram alone missed the distinction. The single shuffle controls the marginal distribution exactly. It does not represent all possible permutations. [Terms by site](neighbors/mechanism.csv).

## 4 · What did training make easier to read?

We held the language model fixed. We fitted the same linear correction with an extra 48 numbers from different points in training. The initial hidden state saved 0.329 bits per thousand Web bytes over the baseline, the state at update 64 saved 1.312, and the final state saved 2.319. Technical savings grew from −0.034 to 0.875. This measures how useful those features are for a fixed prediction task. It is separate from a learning curve for the language model itself.

To isolate longer context, we recomputed **only the extra state** with its two most recent tokens at their original positions. The difference between the full state and this shorter state was −0.116 [−0.327, 0.099] on Web and −0.086 [−0.220, 0.045] on technical. A second check kept the correction weights fixed during truncation. Neither comparison resolved an advantage for the full state. Predicting from the latest token’s identity alone, alongside the same fourteen cues, was also competitive.

The main reader and the cues still use the full prefix. The result is about what this extra correction needs. It cannot establish that long context is dispensable for language modeling.

## 5 · The claim this supports

**The placement of errors mattered even with their empirical distribution held fixed.** A learned state made some of that structure easier to read on Web text. Short suffixes and token identities explain enough to prevent a long-context interpretation. No method met the rule for promotion across sources. These experiments change prediction after training and establish no improvement in pretraining or advantage of a nonlinear attention head.

The Web evaluation has 10,920 predictions on 128 hosts. Four technical sites have 34,863 predictions across 405 dates. Only 2,823 and 8,386 predictions have memory suggestions. All tokens and bytes count in the results. Intervals use paired group resampling with adjustment within each study, conditional on six starts and the fitted bank. Every source has been examined before. [Full scores](origin/means.csv) · [A related scale test on training examples](distance/README.md) · [Scorecard](../../BENCHMARKS.md)
