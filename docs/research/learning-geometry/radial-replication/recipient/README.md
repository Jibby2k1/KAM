# Which key receives the gradient?

[Sign, magnitude and angle controls](../factor/README.md)

**Radial attention beat dot in all 18 fresh paired starts. Reassigning the first layer's extra gradient hurt predictions in every start, even when each position received a push from the same position in another article.** In the matched rotations, the set of local push sizes is preserved up to numerical precision. The assignment carries useful information in these small models.

![Held loss and training trajectories by gradient intervention](route.png)

## Fresh article prediction

Perplexity is the exponential of mean token loss across nine fits. Lower is better. The final full radial model reduced perplexity by 1.17% on news and 2.35% on PubMed relative to dot.

| Cost gradient | News | PubMed |
|---|---:|---:|
| Dot attention, no key cost | 86.86 | 52.15 |
| Both layers live | **85.85** | **50.92** |
| First only | 86.23 | 51.30 |
| Second only | 86.84 | 51.98 |
| Identity hook | 85.85 | 50.92 |
| Rotate within article, raw coefficients | 86.88 | 51.93 |
| Rotate within article, matched magnitudes | 86.80 | 51.88 |
| Rotate across articles, same position, matched magnitudes | 87.01 | 51.92 |

Rotations finished close to omitting the first layer's extra gradient. Compared with omitting it, the two matched rotations changed loss by −0.43 and +1.99 millinats per token on news, and −2.04 and −1.23 on PubMed. These comparisons are descriptive. A displaced gradient can interfere with learning, so the test does not measure how much information a key encodes.

## Which predictions held up?

All quantities are millinats per target. Each cell gives the **mean** followed by adjusted lower limits over article blocks and over starts, then the number of positive paired starts. Full means radial with both gradients live.

| Contrast | News | PubMed |
|---|---|---|
| Dot − full | **11.73** (10.84, 7.83) · 9/9 | **23.81** (22.57, 19.00) · 9/9 |
| Second only − first only | **7.02** (5.80, 1.74) · 7/9 | **13.25** (11.99, 5.13) · 8/9 |
| 5 + full − first only | **0.53** (−0.31, −5.19) · 5/9 | **−2.40** (−3.28, −8.35) · 3/9 |
| Raw within − full | **11.91** (10.92, 9.35) · 9/9 | **19.65** (18.79, 16.00) · 9/9 |
| Matched within − full | **11.06** (10.13, 8.07) · 9/9 | **18.62** (17.71, 14.80) · 9/9 |
| Matched across − full | **13.48** (12.53, 10.49) · 9/9 | **19.43** (18.53, 16.25) · 9/9 |

The [frozen rule](PLAN.md) required both lower limits above zero and at least eight positive starts per source, plus a mean gain of at least one millinat for superiority. Each bootstrap uses 20,000 draws and a .05/24 lower tail. One resamples 32 contiguous blocks of 64 articles conditional on fits. The other resamples nine starts conditional on articles. Neither measures uncertainty across data orders.

**The first-layer advantage failed the consistency rule on news.** First-only also failed to establish noninferiority to full within five millinats on either source. Keep both gradients. Full beat second-only by 11.49 and 20.66 millinats on average, satisfying the additional directional check for interpreting the matched rotations.

## What changed during training?

Descriptive first-layer diagnostics at step 1,024. Movement is the mean Euclidean distance of a key from its initial vector on the same fixed input. Train loss averages the final 64 batches in nats per token.

| Source and intervention | Train loss | Entropy (nats) | Key movement |
|---|---:|---:|---:|
| News full | 4.322 | 3.315 | 4.66 |
| News matched within | 4.335 | 3.368 | 4.38 |
| News matched across | 4.339 | 3.092 | 5.69 |
| PubMed full | 3.922 | 3.319 | 4.97 |
| PubMed matched within | 3.941 | 3.345 | 4.65 |
| PubMed matched across | 3.941 | 3.328 | 4.66 |

On news the matched rotations moved entropy and key displacement in opposite directions, yet both hurt prediction. On PubMed the across-article rotation left attention entropy close to full while costing 19.43 millinats. Similar average entropy can coexist with different predictive quality.

All 108 identity-hook checkpoint hashes and the corresponding held losses, training losses, diagnostics and gradient norms matched full radial exactly. Eighteen single-L4 tasks used 1,829 allocated GPU seconds for 144 fits including shams. The two fits per identity comparison duplicate a trajectory and count once for inference.

## The geometry of moving one gradient

Let the signed coefficient arriving at the squared length of key $k_i$ be $g_i$. The cost branch contributes $2g_i k_i$. Write $a_i=2g_i\|k_i\|$ for the signed magnitude on the key's own unit axis. In a raw rotation, recipient $i$ gets coefficient $g_{p(i)}$. This changes the magnitudes when keys have different lengths. The adjusted rotation instead uses

$$g'_i=g_{p(i)}\frac{\|k_{p(i)}\|}{\|k_i\|}.$$

The signed push on each axis is now $a_{p(i)}$. This is a permutation in the space of separate key activations. For nonzero lengths, in exact arithmetic,

$$\sum_i (a_i-a_{p(i)})^2=2\left(\sum_i a_i^2-\sum_i a_i a_{p(i)}\right).$$

To see why, expand each square. The sum of squared rotated values equals the original sum because each value appears once. Alignment with the original vector therefore falls by exactly half the squared distance. Equality is possible if the rotation exchanges equal values. [Lean proof](Recipient.lean) · [Axiom audit](Recipient.audit)

This identity concerns the cost branch alone. The implementation clamps lengths below 1e−12 and uses floating point. The full gradient includes a dot-product term. The shared key projection, clipping and AdamW can all change the size and direction of the resulting parameter update. We did not match parameter-step norms. A harmful rotation may inject noise in addition to removing useful information.

## Study design

All arms use the [width 192 decoder and training schedule](../scale/README.md) with 1,711,806 parameters, 4,915,200 targets per fit and one new permutation of the original 32,768 training prefixes per source. Nine new paired initializations use seeds 19101–19109. We screened 2,048 further prefixes per source from the same two training shards for prior article hashes and shared 32-token windows, and verified full-document tokenization. Each panel contains 307,200 prediction targets. Near duplicates remain possible. This tests new articles within domain and uses the same training material.

The first-only and second-only arms differentiate the squared length in just the indicated layer. Both layers still use radial scores. The three rotations alter only the first layer's cost gradient, leaving the second live. Within-sequence shifts preserve head and article. Across-article shifts preserve head and token position. At step j the shift is 1 + ((37j + 13) mod (n − 1)), where n is 150 positions or 32 articles. The identity hook uses zero shift.

[Protocol](PLAN.md) · [Decoder](decoder.py) · [Training](scale.py) · [Gradient fixtures](fixture.py) · [Aggregate arrays](route.npz) · [Analysis](analyze.py) · [Figure](chart.py)

Run `python analyze.py` with NumPy and `python chart.py` with Matplotlib. The loss array x indexes source, start, arm, checkpoint and contiguous 64-article block. Checkpoints are 128, 256, 512, 768 and 1,024 updates. Diagnostic traces include initialization on 32 fixed training prefixes. Training requires the screened tensors and CUDA. No text or article identifiers are included.
