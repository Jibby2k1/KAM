# Can a reader learn to undo memory?

[Try four forecasts](https://www.raulv.dev/KAM/training.html) · [Scorecard](../../BENCHMARKS.md) · [Formal result](proof/) · [Previous vote experiment](../mean/)

**The useful change was adding the three votes when predicting.** We gave two readers exactly the same votes and asked how much extra they gained by training with them. The difference was much smaller, and even its direction depended on the text family. The nonlinear reader tracked dot almost exactly.

![Effects of adding, training with and withdrawing memory, with source intervals for the added value of training](effects.svg)

## Can we detect a cost of relying on memory?

On Web all six starts of both architectures were a little worse after training with votes, even when the votes remained available. The source intervals included zero. The four-site average went the other way in five of six starts and its intervals also included zero. Training with the two-token vote instead of a one-token control at the same positions changed losses by less than .000025 BPB on both families for both readers.

When we removed memory, Web performance did fall relative to the bare baseline. Dot lost .000307 BPB (adjusted interval .000154 to .000462) and the hinge lost .000309 (.000155 to .000463). These are measurable costs below the .001 threshold. Both technical estimates were unresolved. This is not evidence of overall equivalence.

The response to the edit increased by about .000164 BPB on Web and .000162 on the four-site mean for dot. The extra gain from training at fixed memory access was −.000143 and +.000097 BPB. The two measurements can differ because the first includes how much worse the trained reader is when the memory is taken away. The proof shows why increased sensitivity alone is insufficient.

## What a reader can learn from a vote

Imagine two earlier examples continued with “red” and one with “blue.” The memory adds 2/3 to the logit for red and 1/3 to blue. It multiplies their odds ratio by exp(1/3). An ordinary reader may already favor red. A reader trained with that memory could learn to reduce red’s score before receiving the votes.

Here is an extreme case. Suppose the next token is equally likely to be red or blue. The three votes always favor red unanimously. A reader that predicts 50% red without memory rises to 73.1% with memory. Another reader can learn to start at 26.9% and land on exactly 50% after the same vote. It now looks much more responsive to memory. Both readers used as trained still give 50%. [Move the sliders](https://www.raulv.dev/KAM/training.html) or [follow the proof](proof/).

There is an exact reason to test both readers with the same memory. Write $p$ and $q$ for their forecasts before adding the vector $v$ of vote shares. Adding the votes saves $v_y-\log Z_p$ nats on the correct token $y$, where $Z_p=\sum_i p_i\exp(v_i)$. The difference in savings is $\log Z_p-\log Z_q$. The correct answer has dropped out. A change in sensitivity to the votes alone cannot establish a prediction gain. The ideal cancellation example requires access to the same context and enough capacity. It need not describe a trained network.

## What does this have to do with information-theoretic learning?

[Erdoğmuş and Príncipe](https://www1.ece.neu.edu/~erdogmus/publications/J043_SPM_ITLreview.pdf) give a way to learn from the distribution of errors. A practical starting point is to ask which random variable should concentrate. These are three separate questions.

* **Do the memories agree?** Three identical votes give a very concentrated distribution. They can agree on a wrong continuation.
* **Do the predictions need similar changes?** Along the vote direction the derivative of the log probability of the true answer is $s=v_y-p\cdot v$. A positive value rewards a little more of that vote. A negative value calls for less. Compare errors from different hosts or publication days. The [pair score](potential.py) uses the negative log average of $\exp(-(s_i-s_j)^2/(4\sigma^2))$. It is unchanged by a common offset. A constant 0.2 and a constant zero look equally concentrated.
* **Are the changes close to zero?** Gaussian correntropy with zero uses the mean of $\exp(-s_i^2/(2\sigma^2))$. This measures closeness to the origin on a chosen scale. A reader may also have zero slope when none of the voted words is plausible. Its probability for the actual answer can still be poor.

![Four biased predictions have the same projected error and beat more accurate predictions on pairwise concentration.](toy.svg)

This schematic uses the same correct class for four synthetic cases. The projected error is the true class’s vote share minus the forecast-weighted vote share. The biased model always assigns 20% to the correct answer. The centered model always assigns 80%. The difference in the other two class probabilities shifts the projection. [Recreate the example](toy.py).

These are diagnostics on fixed predictions. The language models optimized next-token cross-entropy. The pair statistic excludes within-source pairs and omits the Gaussian density constant. It differs from the [matrix conditional entropy approach](https://arxiv.org/abs/1301.3551) in our [previous assignment experiment](../mean/). Neither score here measures population mutual information.

## How to read the experiment

* **Training.** Six starts (7311–7316), 27,548 blocks of 128 bytes, 1,161,289 token targets per fit. Identical joined tokenizer, vocabulary of 2,046, frequency initialization, minibatches, AdamW at .002 and 216 updates. Dot has 261,246 parameters. Projected hinge adds six. Each of the two layers uses three attention heads. The hinge changes the attention scores after removing the local slope component. Each arm receives the same token budget. The additional memory is a separate resource.
* **Memory.** The frozen bank comes from 644 calibration hosts, separate from training and the Web panel. Match the last two visible token IDs anywhere, using the first occurrence per host with at least two preceding positions. Take the first three distinct hosts in a fixed random priority order or skip. Keep repeated continuations. The control uses only the latest token on exactly the same eligible rows. Training lookup was available at 317,265 positions. The predictions are causal given the fixed tokenization. Token boundaries may depend on later bytes.
* **Evaluation.** All five datasets were examined before this study. Use every target, including the 50,954 positions without a vote. Web has 384 hosts. The technical mean gives equal weight to Godot, OpenTelemetry, Electron and CCOS. Perplexity is the exponential of mean token log loss. Accuracy is the fraction of correct top-one predictions. BPB sums losses in bits and divides by bytes. Contributions on covered and uncovered rows use the same full denominator.
* **Primary decisions.** Compare W training against N given W at test, W against N with memory removed, and W against R training with W at test. For each architecture and family, average six paired starts, bootstrap whole Web hosts or days within each site 30,000 times, and redraw byte totals. Percentile tails .025/12 adjust for 12 contrasts. A gain requires at least .001 BPB, a positive lower endpoint, five positive starts and a positive sign after dropping any one source. Reverse signs for harm. Require both families for a joint claim. The intervals condition on this memory and these starts. All other comparisons are descriptive.

### Check the numbers

In each three-letter arm, the first letter identifies dot (D) or projected hinge (P). The next two identify training and test memory respectively. N means none, W means two tokens and R means the one-token control. For example, DNW trains dot without memory and adds two-token votes at test.

[All scores](summary.csv) · [Individual starts](seeds.csv) · [Primary intervals](contrast.csv) · [Interventions](decomposition.csv) · [Directional measures](means.csv) · [Agreement counts](choices.csv) · [Proof and axiom audit](proof/)

Run `python3 verify.py` in this directory to recompute means and decisions from the released summaries, `python3 plot.py` to draw the chart, and `node test.cjs` in the repository checkout to check the interactive lesson. The proof directory has a separate Lean replay. Aggregate tables do not recreate the models, source resamples or original text.

## A tightly grouped error can still point the wrong way

![Agreement of four diagnostics with the lower loss on covered positions](agreement.svg)

We switched memory on or off in one place at a time. Each of Web and the four-site mean contributes eight readout comparisons and eight training comparisons, from two architectures, two checkpoints (64 and 216) and two settings of the other switch. Average paired starts first. This yields 32 related choices. They reuse the same texts, models and bank. The counts are descriptive.

* At prediction time, adding votes reduced log loss in **16 of 16** comparisons. A Gaussian similarity of the projected error to zero favored leaving memory off in **all 16** at each of two widths. The pair score agreed with log loss 0/16 times at width 1/12 and 8/16 at width 1/3.
* Across the 32 choices, smaller absolute mean projected error agreed with active loss 30 times and smaller mean squared projected error 28 times. The first chose the same side every time as a fixed policy of leaving votes out during training and adding them at prediction. This is no evidence that it can select a useful exception. The pair score agreed 2 and 10 times, respectively. Gaussian similarity to zero agreed twice at either width.
* **Why the disagreement?** Only 3,251 of 16,973 eligible positions had at least one vote for the actual continuation. If all voters miss, increasing the vote pushes the projected error farther from zero. Large, useful changes on hits can receive little weight from a narrow kernel. On Web after ordinary dot training, hits added .000621 to the narrow similarity score and misses cost .024343. Predictions still improved by .010198 BPB. This retrospective split uses the answer. It is never a feature at inference.

See [signed contributions](attribution.csv), [derivative bounds](checks.csv) and [mathematics](direction.md). A direct summation on one checkpoint and start verified the approximation over 183,229,668 ordered cross-source pairs per width. The mean derivative after adding the votes was positive in every one of the 240 individual start, site, model, checkpoint and training combinations. A decreasing derivative bounds the gain from below by this positive endpoint. The experiment tests a particular projection and two scales. It does not rank information-theoretic learning methods in general.

## Does better prediction mean the memory gave us new information?

If both the full visible context and a fixed bank are given, their deterministic vote is already determined. It contributes zero conditional information about the label given those inputs. Yet a limited model can still benefit from having the vote computed for it. Knowing a calculation is possible and being able to perform it with the available weights are separate questions.

For a fixed state Z, evidence V and answer Y the expected log gain decomposes into conditional mutual information **plus** the baseline's average KL error against the true conditional law **minus** the new reader's corresponding error. The [finite-law proof](information/) permits zero state and evidence weights and requires positive conditional answer probabilities. Once a reader compresses the context, evidence could contain information absent from that compressed state. Comparing two different trained readers does not by itself identify that information.
