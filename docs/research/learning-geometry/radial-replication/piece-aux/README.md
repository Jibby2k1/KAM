# A nearly perfect marker detector can still miss the prediction gain

On 2,048 XSum and 2,048 arXiv articles already scored, a learned vector marking when two embeddings were combined cut perplexity by 0.84–1.12% across dot and radial decoders. It passed all eight comparisons with baseline and shuffled input. Training the first block to identify the same event reached 98.7–99.8% probe accuracy and cleared zero of four baseline comparisons on next-token loss. Nine paired starts, 9.83 million training targets per fit. The benefit is shared across architectures.

![Readability and ordinary loss savings](learning.png)

Each dot is one start. Diamonds average separate frozen-probe bounds on the left and paired savings on the right. All models use the spelling rule to combine adjacent pieces. Only the orange model receives an explicit input vector when the rule fires. Green models learn to predict the event during training. On arXiv their probes recover nearly the full empirical entropy of the marker. Their next-token results scatter across zero.

## How large is the effect?

For the dot decoder, marking mixtures reduced perplexity from 158.90 to 157.56 on XSum and 145.68 to 144.04 on arXiv. For radial the corresponding changes were 155.39 to 153.94 and 145.90 to 144.57. Top-one accuracy rose by only 0.019–0.044 percentage points. The improvement is mainly in the probabilities assigned to tokens. We have no evidence here of a broad capability gain.

The auxiliary timing loss passed one of twelve tests, against token priority on radial XSum. None cleared the baseline or shuffled-loss comparison. Wide intervals allow small gains and losses. These are separate tests against controls. They do not establish a direct significant difference between the explicit and training-only treatments. The explicit treatment also carries 192 extra trainable values, matched by the shuffled-input control.

## What does the bit mean?

Imagine seeing a vector representing a word fragment. Was it a single embedding or a sum of two embeddings? The input rule already knew the answer when it built the vector. The decoder has to work with the result. A marker gives it a way to condition its prediction on how the vector was made. Because the input rule is deterministic, the bit adds zero information given the full prefix. A compressed representation may still benefit from exposing it directly.

Take a probe that predicts the bit from the first block. If the bit has entropy 0.98 bits and the probe costs 0.36 bits per label, it has demonstrated a saving of 0.62 bits against a constant predictor using the empirical frequency. The difference between this saving and empirical mutual information is an average KL divergence. A stronger probe can close that gap even when the state itself has stayed fixed. A higher bound alone therefore cannot establish an increase in mutual information. And even a perfectly readable bit may be irrelevant to the next token. [Finite-law proof and examples](information/README.md).

![How the three auxiliary objectives develop over training](trajectory.png)

The upper plots measure accuracy on each objective's own training labels. The lower plots compare the two gradients at the output of the first block. The vertical line marks the second pass. Only the timing objective predicts the real marker among these three. The token-priority and shuffled controls test how much a generic auxiliary task can explain.

## From an angle to an update

The [interactive example](https://www.raulv.dev/KAM/results.html#timing-gradient) shows why an extra gradient pointing partly downhill can look useful at a fixed learning rate. The combined step can be longer. Under a fixed positive diagonal preconditioner, the native direction already maximizes the first-order improvement at equal length measured in the inverse metric. AdamW changes its moments and clips gradients, and the interface is several operations away from the parameters. The [formal result](geometry/README.md) makes no prediction about the ordering after thousands of steps.

![One-update interventions on the same and following training batches](step/steps.png)

[Replay design and measured effects](step/README.md). Points reuse model trajectories and training batches. These checks address the causal effect of one optimizer update conditional on its history.
## Protocol in brief

The model already combines two embeddings when a spelling rule fires. An explicit marker adds a learned vector at those positions. In a training-only alternative, a linear head reads the first block and predicts the marker by binary cross entropy. Its gradient is passed to the decoder during training, but the head and labels are absent from ordinary prediction. All methods retain the same original local mixing operation.

We compare six conditions. B is the original baseline. F adds the explicit marker. S shuffles whole marker patterns between windows. T supervises the true timing state during training only. R asks the same question with the shuffled targets. E asks for a fixed random grouping of current tokens, breaking ties to match the number of positive training labels. Comparing T with R and E helps distinguish learning timing from generic extra supervision.

Every arm has a probe during training. For B, F and S we stop its gradient at the first block. For T, R and E the additional gradient has one tenth the norm of the next-token gradient at the first block output. Probe and language model parameters have separate AdamW state. We clip the decoder gradient after combining objectives. This matches the intended local scale. It does not equalize the AdamW parameter changes.

We trained on the same 32,768 news and medical windows twice in different orders. Each pass gave 4,915,200 next-token targets, or 9,830,400 total exposures per fit. The second pass included a small learning-rate restart. Changing the order, seed and schedule together prevents attributing differences from earlier experiments to the extra pass alone.

Evaluation uses 307,200 targets per source and start on the [previously scored articles](../piece-replication/README.md). Only the training starts are new. The paired percentile intervals use 60,000 draws over training starts and 64 contiguous blocks of 32 documents, with two-sided Bonferroni adjustment over 20 planned contrasts. A pass requires an adjusted lower limit above zero and at least eight of nine positive starts. Estimation is conditional on these sources and training data. The secondary information analysis is descriptive.

[Decision rules](PLAN.md) · [Probe interpretation](information/README.md) · [Step geometry](geometry/README.md) · [Optimizer intervention](step/README.md)

## Explicit input versus baseline and shuffled input

Savings are control minus candidate in millinats per target. Brackets give the adjusted intervals. Each row counts favorable paired starts.

| Decoder | Source | Control | Savings (millinats) | Favorable | Decision |
|---|---|---|---:|---:|---|
| dot | XSum | Baseline | +8.46 [+5.47, +10.79] | 9/9 | pass |
| dot | XSum | Shuffled input | +8.54 [+6.93, +10.23] | 9/9 | pass |
| dot | arXiv | Baseline | +11.27 [+3.83, +20.76] | 9/9 | pass |
| dot | arXiv | Shuffled input | +10.95 [+3.92, +20.50] | 9/9 | pass |
| radial | XSum | Baseline | +9.38 [+5.98, +12.78] | 9/9 | pass |
| radial | XSum | Shuffled input | +9.02 [+4.92, +12.83] | 9/9 | pass |
| radial | arXiv | Baseline | +9.10 [+1.85, +15.99] | 8/9 | pass |
| radial | arXiv | Shuffled input | +8.83 [+2.08, +15.70] | 8/9 | pass |

## Training-only supervision versus baseline and other losses

| Decoder | Source | Control | Savings (millinats) | Favorable | Decision |
|---|---|---|---:|---:|---|
| dot | XSum | Baseline | -1.59 [-9.88, +8.14] | 4/9 | miss |
| dot | XSum | Donor loss | +2.79 [-7.96, +11.64] | 7/9 | miss |
| dot | XSum | Token loss | +11.97 [-0.61, +26.15] | 7/9 | miss |
| dot | arXiv | Baseline | +0.61 [-13.38, +14.26] | 5/9 | miss |
| dot | arXiv | Donor loss | +5.18 [-9.60, +19.56] | 5/9 | miss |
| dot | arXiv | Token loss | +9.78 [-10.46, +24.10] | 7/9 | miss |
| radial | XSum | Baseline | +0.54 [-5.35, +6.78] | 4/9 | miss |
| radial | XSum | Donor loss | +0.05 [-6.56, +6.69] | 4/9 | miss |
| radial | XSum | Token loss | +12.99 [+7.09, +19.83] | 9/9 | pass |
| radial | arXiv | Baseline | +3.19 [-11.20, +17.23] | 5/9 | miss |
| radial | arXiv | Donor loss | +2.85 [-11.66, +16.89] | 5/9 | miss |
| radial | arXiv | Token loss | +8.95 [-10.30, +22.73] | 6/9 | miss |

## Ordinary next-token metrics

NLL is mean negative log likelihood in nats per token. Perplexity is its exponential. Accuracy is the fraction of correct first choices. Both tables use the same baseline.

| Decoder | Source | Model | Pass | NLL | Perplexity | Accuracy |
|---|---|---|---:|---:|---:|---:|
| dot | XSum | Baseline | 1 | 5.11186 | 165.98 | 14.537% |
| dot | XSum | Marked | 1 | 5.10278 | 164.48 | 14.545% |
| dot | XSum | Shuffled input | 1 | 5.11126 | 165.88 | 14.537% |
| dot | XSum | Baseline | 2 | 5.06829 | 158.90 | 15.033% |
| dot | XSum | Marked | 2 | 5.05983 | 157.56 | 15.057% |
| dot | XSum | Shuffled input | 2 | 5.06837 | 158.92 | 15.031% |
| dot | arXiv | Baseline | 1 | 5.03700 | 154.01 | 16.435% |
| dot | arXiv | Marked | 1 | 5.02478 | 152.14 | 16.462% |
| dot | arXiv | Shuffled input | 1 | 5.03634 | 153.91 | 16.436% |
| dot | arXiv | Baseline | 2 | 4.98139 | 145.68 | 16.917% |
| dot | arXiv | Marked | 2 | 4.97012 | 144.04 | 16.940% |
| dot | arXiv | Shuffled input | 2 | 4.98107 | 145.63 | 16.918% |
| radial | XSum | Baseline | 1 | 5.08800 | 162.06 | 14.791% |
| radial | XSum | Marked | 1 | 5.07864 | 160.56 | 14.834% |
| radial | XSum | Shuffled input | 1 | 5.08771 | 162.02 | 14.799% |
| radial | XSum | Baseline | 2 | 5.04593 | 155.39 | 15.339% |
| radial | XSum | Marked | 2 | 5.03656 | 153.94 | 15.358% |
| radial | XSum | Shuffled input | 2 | 5.04558 | 155.33 | 15.339% |
| radial | arXiv | Baseline | 1 | 5.03736 | 154.06 | 16.414% |
| radial | arXiv | Marked | 1 | 5.02728 | 152.52 | 16.472% |
| radial | arXiv | Shuffled input | 1 | 5.03715 | 154.03 | 16.415% |
| radial | arXiv | Baseline | 2 | 4.98289 | 145.90 | 16.931% |
| radial | arXiv | Marked | 2 | 4.97379 | 144.57 | 16.975% |
| radial | arXiv | Shuffled input | 2 | 4.98262 | 145.86 | 16.931% |

| Decoder | Source | Model | Pass | NLL | Perplexity | Accuracy |
|---|---|---|---:|---:|---:|---:|
| dot | XSum | Baseline | 1 | 5.11186 | 165.98 | 14.537% |
| dot | XSum | Token loss | 1 | 5.12608 | 168.36 | 14.458% |
| dot | XSum | Donor loss | 1 | 5.11572 | 166.62 | 14.529% |
| dot | XSum | Timing loss | 1 | 5.11289 | 166.15 | 14.512% |
| dot | XSum | Baseline | 2 | 5.06829 | 158.90 | 15.033% |
| dot | XSum | Token loss | 2 | 5.08185 | 161.07 | 14.976% |
| dot | XSum | Donor loss | 2 | 5.07268 | 159.60 | 15.026% |
| dot | XSum | Timing loss | 2 | 5.06988 | 159.16 | 15.036% |
| dot | arXiv | Baseline | 1 | 5.03700 | 154.01 | 16.435% |
| dot | arXiv | Token loss | 1 | 5.04824 | 155.75 | 16.359% |
| dot | arXiv | Donor loss | 1 | 5.04118 | 154.65 | 16.427% |
| dot | arXiv | Timing loss | 1 | 5.03265 | 153.34 | 16.456% |
| dot | arXiv | Baseline | 2 | 4.98139 | 145.68 | 16.917% |
| dot | arXiv | Token loss | 2 | 4.99055 | 147.02 | 16.818% |
| dot | arXiv | Donor loss | 2 | 4.98595 | 146.34 | 16.908% |
| dot | arXiv | Timing loss | 2 | 4.98077 | 145.59 | 16.917% |
| radial | XSum | Baseline | 1 | 5.08800 | 162.06 | 14.791% |
| radial | XSum | Token loss | 1 | 5.10325 | 164.56 | 14.691% |
| radial | XSum | Donor loss | 1 | 5.08854 | 162.15 | 14.781% |
| radial | XSum | Timing loss | 1 | 5.08904 | 162.23 | 14.774% |
| radial | XSum | Baseline | 2 | 5.04593 | 155.39 | 15.339% |
| radial | XSum | Token loss | 2 | 5.05838 | 157.33 | 15.219% |
| radial | XSum | Donor loss | 2 | 5.04544 | 155.31 | 15.318% |
| radial | XSum | Timing loss | 2 | 5.04539 | 155.30 | 15.310% |
| radial | arXiv | Baseline | 1 | 5.03736 | 154.06 | 16.414% |
| radial | arXiv | Token loss | 1 | 5.04612 | 155.42 | 16.355% |
| radial | arXiv | Donor loss | 1 | 5.03811 | 154.18 | 16.408% |
| radial | arXiv | Timing loss | 1 | 5.03208 | 153.25 | 16.471% |
| radial | arXiv | Baseline | 2 | 4.98289 | 145.90 | 16.931% |
| radial | arXiv | Token loss | 2 | 4.98866 | 146.74 | 16.843% |
| radial | arXiv | Donor loss | 2 | 4.98255 | 145.85 | 16.929% |
| radial | arXiv | Timing loss | 2 | 4.97970 | 145.43 | 16.964% |

# Replay notes

The first GPU attempt used a scalar square-root operation and a rolled previous vector. Its CPU fixture reproduced native logits and gradients. On L4s this mathematically equivalent computation differed from the original forward path by up to 1.53e−5 in the logits at the first checkpoint. All eight first attempts failed the exact forward check and saved zero results. These failed attempts used 125 L4 seconds. The original stage files and accounting are retained privately.

For the corrected run the input construction follows the reference’s gather, conditional sum and tensor normalization in the same order. No threshold or outcome rule changed. Checks require exact native logits on the first evaluation batch in every panel at each measured checkpoint. We test the detached backward pass on CPU against a joint differentiable reference and check initial identity across corresponding branches before analysis. Because this is numerical equivalence under different implementations, no claim about the precise source of the discrepancy follows from the fix.

The optimizer replay had a separate failure in its equal-length comparison. We retained the original tolerance and reran after a precision correction. See the [amendment](step/PLAN.md).

To regenerate the tables and charts from the aggregate CSVs, run `python3 tables.py` and `python3 plot.py aux` with NumPy and Matplotlib. Run `python3 figure.py` inside step for the intervention plot. Training and independent checks require the original data arrays and per-run receipts, which are outside this aggregate release.
