# What a joint state remembers about a shared error

Two competent sources can agree because both inherited the same error. In a controlled sequence task, a 121-parameter reader that carries a joint belief about truth and shared error nearly reached the exact predictor. At the same parameter count, an otherwise identical reader that kept only separate beliefs incurred more log loss. A three-unit GRU trained on the same labels had higher loss. The shared-error structure is built into both filters, and the GRU comparison covers one small budget.

![Held learning curves for the joint model, factorized filter and GRU. A learned trajectory and a frozen state edit show how a source audit changes the truth forecast only when the joint state carries relevant dependence.](../../../docs/demo/media/joint-reliability-learning.png)

## What the third coordinate adds

Represent the truth $T$ and shared source orientation $C$ as signs. A negative orientation means ordinary reports target the inverted truth. The special orientation audit gives evidence about $C$ alone. There are four possible worlds and three independent probability coordinates. We use the means $x=E[T]$, $y=E[C]$ and $z=E[TC]$. The probability of $(T,C)=(+1,+1)$ is $(1+x+y+z)/4$, and the other three follow by changing signs. These coordinates describe a tetrahedron. The product projection replaces $z$ with $xy$ while preserving both means.

An orientation observation with signed likelihood strength $a$ multiplies each cell by $1+aC$ before renormalizing. Its updated truth mean is

$$
x'=\frac{x+az}{1+ay}, \qquad
x'-x=\frac{a(z-xy)}{1+ay}.
$$

For example, keep both marginal means at zero and suppose truth and orientation always agree. A positive orientation audit with $a=1/2$ raises the probability of positive truth from 50% to 75%. The same audit lowers the probability to 25% if truth and orientation always disagree. A reader that stores the two means alone sees the same pre-audit state in both cases. The example follows ordinary Bayesian recursion on a factorial hidden state. [Factorial hidden Markov models](https://papers.neurips.cc/paper_files/paper/1995/hash/4588e674d3f0faf985047d4c3f13ed0d-Abstract.html)

Lean checks a cell-recovery identity, the exact audit effect, zero immediate audit effect after the product projection, the fixed-marginal collision, and covariance decay under the specified transition. Lean 4.23.0 accepts all five statements with warnings treated as errors. The axiom audit lists only `propext`, `Classical.choice` and `Quot.sound`. [Proofs](JointReliability.lean) · [Compiler receipt](lean-verification.txt)

## Exact and learned results

In the nominal exact comparison, the joint two-sign recursion agrees with a separate four-state forward algorithm to within $1.8\times10^{-14}$. The factorized comparator with true generative parameters loses **0.03465 nats per step** relative to the exact joint filter. That gap vanishes numerically when the shared reversal is disabled. [Exact qualification](PROTOCOL.md) · [Exact aggregate](exact.json)

The learning comparison uses five paired seeds, 121 trainable parameters and 589,824 sampled truth targets per fit. The filters share initial weights and differ only in the projection between packets. The likelihood strengths and transition parameters are fitted without orientation labels. Each held panel has an independent 3,072 episodes. The strongest held shift combines the unseen badge pairing with twice the length, a higher common-error rate and a more persistent common error.

| Held panel | Joint regret | Factorized regret | GRU regret | Joint gain over factorized, episode 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Fresh nominal episodes | 0.00183 | 0.01787 | 0.09037 | +0.01605 [0.01531, 0.01679] |
| Unseen badge pair | 0.00216 | 0.01808 | 0.09821 | +0.01592 [0.01523, 0.01661] |
| Unseen pair and persistent error shift | 0.01192 | 0.03604 | 0.17666 | +0.02412 [0.02288, 0.02536] |

Regret is expected binary log loss above the full-information-parameter exact filter, in nats per step. The expectation uses the exact posterior given the same observations. Intervals pair held episodes and average over the five fitted seeds before estimating episode uncertainty. All five seeds benefit on the primary held pairing. Its sampled log losses are **0.33442** for joint, **0.34716** for factorized and **0.43113** for GRU, compared with **0.33270** for the exact filter. The joint filter already holds an architectural advantage at initialization on this panel. Training reduces its own regret from **0.10198** to **0.00216**. The learned factorized filter partly compensates for the forced approximation and scores better than applying that projection with the true generative parameters. [Matched design](LEARNING.md) · [Checkpoint outcomes and calibration](learning.json)

At frozen final weights on the unseen badge pairing, replacing the pre-audit cross moment with the product of its marginals costs **0.01487 [0.01444, 0.01530] nats per step**. Applying the same projection at steps without an orientation audit leaves the immediate prediction unchanged. Restoring the saved cross moment at audit steps recovers the predictions bit for bit. These results identify a functioning pathway in a known observation law. Natural forecast comparisons have yet to establish a predictive role for historical source errors. [ECB inflation negative result](../ecb_inflation_revision_trust/RESULT.md)

## Replay

A second complete fit reproduced all 15 frozen fit receipts and the held scoring file byte for byte on the checked local CPU stack. Run the exact fixture first, then the fits and holdout in order. The archived weight digests verify byte identity on the checked environment, and the regret values support cross-device numerical comparisons.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 exact.py replay-exact.json
for arm in joint factorized gru; do
  for seed in 321 432 543 654 765; do
    python3 learn.py fit replay --arm "$arm" --seed "$seed"
  done
done
python3 learn.py seal replay --receipt replay-seal.json
python3 learn.py held replay --receipt replay-seal.json --output replay-summary.json
cmp exact.json replay-exact.json
cmp fit-seal.json replay-seal.json
cmp learning.json replay-summary.json
```
