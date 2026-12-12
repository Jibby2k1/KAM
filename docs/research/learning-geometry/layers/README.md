# Four directions carry both a gain and a cost

**Teaching the decoder whether the next word occurs in memory made it better at predicting that event. It also made the decoder worse at picking the word.** After 32 updates, the Web panel showed that both effects concentrated in the same four-dimensional part of a 192-dimensional hidden state.

With the output map fixed, removing those directions repaired **4.133 millinats** of word-choice cost per target but sacrificed **3.295 millinats** of improvement in predicting membership. The net repair was much smaller, **0.838 [0.558, 1.120] millinats**. These are interventions on saved models. They do not provide a stand-alone method for improving pretraining.

![The final block has the largest ordered contribution. Adding or removing four hidden directions moves the conditional word loss by about 4.13 millinats. Equal-length control movements change it by about 0.007.](layers.png)

## One word, two questions

Imagine the earlier text contained “river” and “bank.” The model has to decide how much probability to give all the words seen there. It must also divide that probability among them. Correctly shifting probability toward old words can still hurt if too much of it goes to “bank” when “river” comes next.

For each prefix let $A$ contain the word identities in the eligible distant memory. The observed word $y$ falls in one of the two classes $C(y)\in\{A,A^c\}$. Every positive forecast $P$ has the exact decomposition

$$
-\log P(y) = -\log P(C(y)) - \log P(y\mid C(y)).
$$

The first loss measures **membership**. The second measures **word choice within the realized class**, including words outside memory. All costs below are differences in these losses per **total** target. A millinat is one thousandth of a natural-log unit.

Two students started from identical decoder and AdamW states at training step 8,832. Both minimized 75% observed next-word loss and 25% cross entropy against a frozen teacher. Student $S$ copied the frozen native teacher $p$. Student $M$ received the memory teacher's class masses $q(C)$ but kept native within-class ratios. Its teacher assigned $q(C(i))p(i)/p(C(i))$ to token $i$. The two students shared the optimizer settings, update batches, and context. We scored their own next-word probabilities without an external readout. The teacher's two factors can be manipulated separately. The student's learned parameters can couple them again.

| Measurement | Sources of uncertainty | Membership cost | Word-choice cost | Net cost |
|---|---|---:|---:|---:|
| Web after 8 updates | 64 hosts, 53,999 targets | −2.620 [−2.825, −2.424] | +2.686 [2.386, 2.979] | +0.066 [−0.193, 0.316] |
| Web after 32 | Same Web panel | −3.403 [−3.696, −3.125] | +4.506 [4.145, 4.876] | +1.102 [0.803, 1.400] |
| APNIC after 32 | 44 dates, 68,510 targets | −3.465 [−3.829, −3.120] | +5.427 [5.081, 5.778] | +1.962 [1.679, 2.232] |
| DataCite after 32 | 31 dates, 36,896 targets | −4.449 [−5.212, −3.865] | +7.058 [6.690, 7.429] | +2.609 [1.947, 3.075] |

Positive cost means higher loss for $M$ than for $S$. The values add before rounding. The Web net cost was uncertain at eight updates. At 32 it corresponds to about **0.11% higher token perplexity**. The large percentages in the plot describe where a small effect occurs.

## A. Which part of the computation changes the score?

Switch from $S$ to $M$ one operation at a time, starting from the input. At each cut, pass the whole sequence of hidden states to the remaining operations. Repeat from the opposite end. There are seven operations including the embedding, four blocks, final normalization, and vocabulary projection. The input and output uses of the same learned table can be switched independently for this intervention. Both ordered sequences telescope to the same loss difference.

For Web at 32 updates, the fourth block contributed 2.850 millinats when switched from the input first and 2.801 when switched from the output first. Its two-order average was **2.825 [2.594, 3.066]** of the 4.506 millinats of word-choice cost. Its share was about 43% at eight updates and 63% at 32. This describes two paths through hybrid models. It cannot determine where the optimizer originally created the change.

We also crossed the hidden states and output maps directly. Let $L_{ab}$ be the within-class loss using all operations through final normalization from student $a$, and the vocabulary map from $b$. The full change is $D=L_{MM}-L_{SS}$. Averaging the two orders gives

$$
H=\tfrac12[(L_{MS}-L_{SS})+(L_{MM}-L_{SM})],\qquad O=D-H.
$$

This assigns half the hidden-by-output interaction to each part. On Web at 32 updates, $H=4.409$ and $O=0.097$ millinats. The hidden computation accounted for 97.8% of this difference. The registered diagnostic required positive $D$ in every seed and a lower endpoint above zero for $H-0.75D$. That contrast was **1.029 [0.947, 1.113]**. The APNIC and DataCite means also passed the same margin. The output table alone did not.

## B. Does the direction of the hidden change matter?

Within each seed and checkpoint, compute $d_i=h_{M,i}-h_{S,i}$ for 109,449 positions across 128 fit hosts. Use only activations. The four leading eigenvectors of the **uncentered** matrix $\sum_i d_i d_i^\top$ form an orthonormal basis $B$. The uncentered choice allows a common shift to dominate. Hold this basis fixed for evaluation. Write $u_i=BB^\top d_i$ for the projected change. Geometry and norms were checked in double precision before scoring at the model's original precision.

Let $L(h)$ use the same fixed output map from $S$ everywhere. We tested both adding the four directions and removing them. In the second contrast a positive number means a repair.

$$
K=L(h_S+u)-L(h_S),\qquad R=L(h_M)-L(h_M-u).
$$

For the control, replace $u$ by a fixed signed permutation of its 192 coordinates within each seed. Score both signs and average the losses. This preserves the length of each intervention. Removing a scrambled vector need not shorten the original hidden difference. Each control is one deterministic orientation per seed.

| Web after 32, fixed map | Word-choice effect | Mean control | Effect above control [paired 95% interval] |
|---|---:|---:|---:|
| Add the four directions | +4.129 | +0.007 | +4.122 [3.782, 4.473] |
| Remove the four directions | +4.133 | −0.007 | +4.140 [3.799, 4.491] |

The reference here is $D_S=L_{MS}-L_{SS}=4.406$ millinats, the cost of changing the **whole** hidden state with the output fixed. This differs slightly from the order average $H$. Adding the four directions recreated 93.7% of $D_S$. The reducer checks positive effects above control and positive raw effects beyond $D_S/2$. Even subtracting both the control and $D_S/2$ gives positive contrasts of 1.919 [1.754, 2.091] for adding and 1.937 [1.772, 2.109] for removing.

## C. Does concentration mean the change is easy to repair?

The fraction of squared change is $\sum_i\|u_i\|^2/\sum_i\|d_i\|^2$, averaged over seeds. On Web after 32 updates it ranged from 68.2% to 76.6%, above the 50% diagnostic threshold in each seed. The last column of the figure instead divides the mean added word-choice cost $K$ by mean $D_S$. These percentages use different denominators. They are descriptive point estimates.

The same four directions also carried the benefit. With the vocabulary map fixed, the full hidden change saved 3.326 millinats of membership loss on Web. Removing the projection gave up 3.295 of those millinats. APNIC gave up 3.344 of 3.387 and DataCite gave up 4.274 of 4.351. This places the two effects in a common four-dimensional space at this resolution. It leaves open whether different directions inside it do different jobs.

The [aggregates](CUTS.json) also describe the shape of the change. If $a_j$ are the eigenvalues normalized to sum to one, the participation ratio is $1/\sum_j a_j^2$ and the normalized fourth-to-fifth gap is $a_4-a_5$. Across Web seeds at 32 updates, these ranged from 2.80 to 4.15 and 0.0025 to 0.0183 respectively. The training subspace and one recomputed descriptively on Web have overlap $\|B^\top B_{\rm Web}\|_F^2/4$ between 0.993 and 0.999. The small gap in one seed cautions against giving individual axes a stable semantic label. Each seed has its own basis. This is evidence about the distribution of differences, without a claim of four specialized neurons or a unique circuit.

## Scope and reproduction

Web at 32 updates was the primary diagnostic. Training used the same first 32 Public Domain Review article batches and 31,081 target positions for both students. The checkpoint replay matched prior decoder and optimizer fingerprints. The earlier training history included repeated windows. Every evaluation source was previously examined. The two other publishers check the signs of the registered contrasts. They cannot establish generalization to a new publisher or a longer run.

Intervals are two-sided percentile summaries from 24,000 paired resamples of whole hosts or dates. Each resample carries the three fixed seeds and both models together and recalculates the target count. The intervals are exploratory and unadjusted. They exclude uncertainty from training on other seeds and possible dependence across dates.

The [protocol](PROTOCOL.md) and [aggregate results](CUTS.json) are included. With NumPy and Matplotlib installed, run the following command from this directory.

```sh
python plot_layers.py
```

The [script](plot_layers.py) checks the recorded layer sums, event and word-choice arithmetic, geometry, decision inequalities and protocol hash, then reproduces the PNG and [vector figure](layers.pdf). This aggregate package contains no individual activations or source text. Rebuilding the training run or bootstrap intervals requires the corresponding separate data.
