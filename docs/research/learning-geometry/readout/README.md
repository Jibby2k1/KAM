# Can we fix the last layer?

[Try the two-forecast experiment](https://www.raulv.dev/KAM/readout.html) · [Previous chapter](../compensation/) · [Protocol and denominators](METHODS.md) · [Scorecard](../../BENCHMARKS.md)

Giving a small language model three suggestions can improve its predictions. Training it to rely on those suggestions also made the model worse when the suggestions disappeared. Where did the model change? We can replace parts of one trained network with parts of another to find out. Then we can go back to initialization and change the learning rule itself.

## Where did the change matter?

Imagine a reader that often guesses “rain” on a cloudy day and “sun” on a clear one. It could become overly confident about both forecasts. It could start favoring “rain” in both settings. Or it could lose the ability to distinguish the two skies. All three can increase error. Only the first two have simple corrections.

In the small dot-attention reader, input and position embeddings accounted for 62.7% of the squared distance between the two sets of trained parameters. Yet when we made every combination of three parts and averaged their effects over the six swap orders, those embeddings received only about one eighth of the extra prediction loss.

![Parameter distance and attribution of the extra loss on Web and technical text](groups/balance.svg)

The output group took about half the extra loss. It contains three parts. Normalization adjusts the hidden coordinates. A matrix **W** compares those coordinates to a learned vector for each token. A bias gives each token a standing preference, independent of the current passage. We repeated the experiment with those three parts separated.

| Dot reader, extra bits per 1,000 bytes | Web | Technical |
|---|---:|---:|
| Final normalization | 0.60 | 0.17 |
| Vocabulary matrix W | 9.48 [6.22, 13.02] | 9.35 [7.29, 11.49] |
| Vocabulary bias | 0.18 | 0.03 |
| Full output group | 10.26 | 9.55 |
| Cost of inserting the mixed W into the ordinary reader | 14.33 | 13.91 |
| Savings from restoring ordinary W in the mixed reader | 4.56 | 4.71 |

**The same matrix swap has a different effect depending on the network around it.** The matrix accounted for 92.4% and 97.8% of the output allocation. Actually changing it back recovered 22.2% and 26.5% of the entire reader's loss gap. The other components changed how much it mattered. For both architectures and panels, the matrix was the only output component to pass all four tests for a contribution, an excess over uniform weighting, an insertion cost and a restoration gain.

[Whole groups](groups/decisions.csv) · [All head swaps](head/means.csv) · [52 adjusted decisions](head/decisions.csv) · [Order sensitivity](head/ordering.csv)

## What can confidence and bias repair?

Write the log odds of rain versus sun in two contexts as a point in the plane. Adding a bias moves both coordinates equally. Temperature scales them together. A reader giving (+3, +1) can reach (+1, −1) by subtracting two. A reader giving (+3, +3) stays on the diagonal under both operations, so it cannot reach that same point.

This example has an exact extension to thousands of tokens. Subtract each token's mean across contexts and each context's mean across tokens. To recover one reader from the other using a bias per token and one positive global scale, the two remaining tables must be positive scalar multiples, including the case where both vanish. [Derivation and 42 Lean statements](proof/)

![Size, effective rank and spectrum of score differences through training](trajectory/drift.svg)

On 5,258 training prefixes, even the best adjustment left **91.8% of the squared difference** in the dot reader's scores at step 216 on ordinary hidden states. The differences concentrated in relatively few directions at step 64, then spread across more directions by step 216. Uniform weighting showed a similar dip in effective rank. The six starts agreed on the ordering. Three checkpoints cannot establish a unique minimum or a special property of either architecture.

## Did the difference matter for predictions?

We then fit confidence and a separate training-frequency coefficient by log loss on 192 Web hosts disjoint from the evaluation hosts. Both intact readers improved by about 3.09 bits per thousand Web bytes. That left their gap nearly unchanged. Here lower token perplexity is better.

| Dot reader | Web raw | Web adjusted | Technical raw | Technical adjusted |
|---|---:|---:|---:|---:|
| Ordinary | 229.60 | 228.13 | 239.41 | 239.54 |
| Mixed | 239.61 | 238.08 | 248.29 | 248.29 |
| Uniform diagnostic | 229.57 | 228.07 | 239.13 | 239.22 |

We also measured the typical difference for each token on the fitting hosts and removed it as a vector. With the ordinary body, the part that varied with context still cost 14.41 [10.76, 18.39] Web bits per thousand bytes and 14.24 [11.90, 16.69] technical. With the mixed body, the same calculation gave 5.31 [1.97, 8.94] and 5.55 [3.40, 7.88]. The average differences sometimes helped. This calculation leaves open a role for context-dependent confidence. It does not establish that the reader lost a specific semantic concept.

[Prediction scores](calibration/means.csv) · [56 adjusted decisions](calibration/decisions.csv) · [Coefficients](calibration/coefficients.csv)
## What changes when each layer gets a different training signal?

When the correct next token is in the bank, the reader and memory can share credit for getting it right. Let p be the reader's own probability for the target, and c the number of correct suggestions out of three. On covered tokens the mixture assigns probability .85p + .05c. Its loss multiplies the ordinary gradient by

$$w=\frac{17p}{17p+c}.$$

For p = .01 and one correct suggestion, the reader receives only 14.5% of its ordinary gradient. A wrong suggestion leaves the gradient unchanged because −log(.85p) and −log(p) differ by a constant. This lets us ask which parameters need the missing learning signal. The [worked example](example.py) shows how to split those gradients without changing the forward pass.

![Perplexity by the signal sent to the vocabulary matrix and the remaining parameters](network.svg)

**Both parts needed the ordinary signal.** When testing without memory, the vocabulary matrix accounted for 9.58 [6.14, 13.31] extra Web bits per thousand bytes on average across the two choices for the other parameters. Those other parameters accounted for 10.94 [7.85, 14.18] across the two matrix choices. On technical text the values were 8.08 and 9.72. Both costs passed the decision rule in both architectures. Their difference was unresolved.

That explains why the earlier swap result is easy to misread. A matrix can account for nearly all the damage *within the output group* while the rest of the network still accounts for half of the cost of learning with memory. Where an effect is visible and which training signal would have prevented it are separate questions.

With memory attached, assigning the ordinary signal to the rest of the network (R) beat assigning it only to W (C). The savings were 2.88 [0.49, 5.27] Web and 3.76 [2.33, 5.28] technical bits per thousand bytes. R did not establish a benefit over ordinary training. On its own, even the existing halfway objective beat both splits. We retain ordinary training. The projected hinge reader led to the same decision. This study did not test a direct architecture contrast.

[All scores](learning/means.csv) · [80 contrasts](learning/decisions.csv) · [Paired design](METHODS.md)

## Is this just one more loss function?

It is tempting to describe C and R as minimizing a new weighted loss. There is a direct check. Split the parameters into the matrix W and everything else B. Borrow either part from the ordinary reader (0) or its counterpart (1). This gives four models. Walk around the square, using each part's own loss on the two edges along which that part changes. Any common scalar potential must add up to zero on a closed walk. [Derivation and 12 Lean statements](objective/)

Let D be mixture loss minus ordinary loss at each corner. Compute

$$K=D_{11}-D_{10}-D_{01}+D_{00}.$$

K changes sign if we reverse which parameters use which loss. In a binary product model, the proof gives an explicit case where K is nonzero. In the language model we can check the same quantity numerically. On the 128 training windows used for the geometry measurements, 1,473 out of 5,258 targets received suggestions. Only the 304 correct suggestions could contribute. Every other token has a constant D across the four corners.

At update 216, K averaged **+0.494 millinats per byte** in dot when the other corner came from the mixed reader, versus **+0.048** for the uniform-weight control. The [sample results](objective/rectangles.csv) agreed with independent forward computations. Replacing every hit by a miss and using identical endpoints closed the loop numerically.

Then we checked a confound. The mixed reader was about four times farther from ordinary in each group of weights. In a post hoc [distance control](objective/distance.csv), we shortened each move to the smaller distance in that pair of models, separately for W and B. The mixed result became **−0.031**. Its sign reversed in all six starts of both architectures. Both calculations use exactly the same two loss functions. Which corners we choose matters.

This is a check on a small training sample in the saved parameter coordinates. It gives no sign for a performance advantage. A path through four constructed models is different from the sequence of updates during training. The measurements provide no evidence that the optimizer cycles.

## How far does this take us?

The result localizes a failure in small readers trained with a fixed bank. It does not show that more capable language models, other retrieval rules, or new publishers will behave the same way. The strongest practical choice here remains ordinary training with a separately evaluated lookup at inference.

For a local check, run `python3 verify.py` in this folder. It reconstructs the 220 reported contrasts and their decision flags from the aggregate data. The [example](example.py) uses PyTorch on CPU. Run `node test.cjs ../../../demo/readout.html` to test the interactive lab. The two proof folders include replay instructions. [Full methods, codebook and limitations](METHODS.md)
