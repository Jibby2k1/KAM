# When a useful memory changes the answer the reader learns

A controlled example can separate slow learning from a change in what the training objective rewards. The distinction matters when the model might later lose access to its external memory.

[Plan](PLAN.md) · [Simulator](learn.py) · [Numerical checks](audit.py) · [Training table](fixed.csv) · [Decision checks](decisions.csv) · [Lean proof](Reliability.lean)

## An experiment with known word frequencies

Suppose A appears 55% of the time and B appears 45% of the time. The reader learns a single number, its probability of A. During prediction a memory can contribute 15% of the final probability. We give the reader the entire population on every update. There is no sampling error to blame for a persistent mistake.

![An equal reduction of weights and ordinary training agree in the end, but label-specific weights change the result](training.svg)

The table shows what the reader alone predicts at step 216 over 17 paired starts. Ordinary training scores the reader by itself. Mixed training scores the combined prediction. The halfway objective averages the two **losses**. The rate control gives both answers the same weight, matching the mean learning weight of the mixed run on every step.

| Memory forecast for A | Ordinary | Equal rate | Halfway | Mixed |
|---|---:|---:|---:|---:|
| 55% | 55.00% | 55.00% | 55.00% | 55.00% |
| 100% | 55.00% | 55.00% | 51.61% | 47.06% |
| 0% | 55.00% | 55.00% | 58.99% | 64.71% |

A reader trained with unanimous A votes compensates by assigning A only 8/17. In combination it predicts A with probability 55%. Remove memory and its top choice reverses. Swapping the votes to B drives the reader in the other direction. The rate control and ordinary training reach the same destination. Restoring each outcome’s ordinary gradient reproduced the entire ordinary trajectory to within 3.34 × 10⁻¹⁶ probability, including the initial state and all 8,192 updates.

At unanimous A, the excess losses in nats per answer were as follows. Each pair is measured relative to a predictor that knows the true law.

| Training | Reader alone | Combined |
|---|---:|---:|
| Ordinary | 0 | .009465 |
| Halfway | .002307 | .003063 |
| Mixed | .012631 | 0 |

Splitting the loss fixes the top choice in this example, but neither prediction is fully calibrated. Keeping the bank available is a different objective from training a good independent reader.

## Training longer can increase the cost of removal

Suppose A appears only 10% of the time, while memory always votes for A. Its 15% weight sets a floor that the combined system cannot go below. The reader’s optimal standalone probability under mixed training is zero on the closed probability interval. The finite-logit reader approaches it slowly. At steps 216, 1,024 and 8,192 the model’s own predictions were 1.318%, 0.329% and 0.045%. The excess standalone loss rose from .120 to .250 to .447 nats, while the combined excess loss fell from .0156 to .0120 to .0110. All 17 starts showed the same direction. At exactly 15% truth the effect also occurred, with a slower approach to the boundary. This is an explicit case where fitting the requested objective better worsens the reader without memory.

## Hold the frequencies fixed and change what memory tells us

Let $q$ be the fraction of A answers. A binary memory vote $V$ equals one for A, zero for B, and has probability $q$ of being one. With probability $\rho$ use its answer, otherwise independently draw A with probability $q$. Then

$$\Pr(A\mid V)=q+\rho(V-q).$$

A and its vote keep the same marginal frequencies for every $\rho$. The vote changes the conditional chance of A by exactly $\rho$ when it switches from B to A. At $\rho=0$ it gives no information. A calibrated oracle uses the correct weight $\rho$ and the base forecast $q$.

![The shared reader moves through the correct marginal probability as reliability increases. A reader that sees the vote can learn to oppose it](reliability.svg)

Use $q=.80$ and the same fixed mixture share $a=.15$ as before. We trained one base reader that cannot see the current vote, and a second with a separate parameter for each vote. Both systems add the vote to the base prediction. Below are their **base** probabilities after 8,192 steps of mixed training. The first two prediction columns hold the reader’s available information fixed. The last two show how letting the base see the vote changes its behavior.

| Reliability | One shared probability | Shared with halfway loss | Separate after B | Separate after A |
|---|---:|---:|---:|---:|
| 0% | 78.99% | 79.55% | 94.12% | 76.47% |
| 15% | 80.00% | 80.00% | 80.00% | 80.00% |
| 30% | 81.13% | 80.47% | 65.88% | 83.53% |

An uninformative vote produces a striking behavior in the second reader. It predicts A **more** often after B than after A. This cancels the imposed vote, leaving the combined prediction at 80% in either case. At 15% reliability the reader can ignore the vote and the combined system is optimal. At 30% it learns to reinforce the vote. Averaging the separate reader’s two forecasts over votes yields 80% in all three cases. An aggregate calibration check alone would miss the change.

An information-theoretic consequence appears at 15% reliability. The base that sees the vote has the information to predict 68% after B and 83% after A. Using that information would reduce its ordinary expected loss from .500402 to .490083 nats. Under mixed training it learns 80% either way. All .010320 nats of mutual information between vote and answer are unused in its **base prediction**, while the combined model uses the entire amount. In the shared case the same base prediction makes optimal use of its more limited inputs. Here identical probabilities conceal different opportunities to learn.

[Shared-reader scores](hidden.csv) · [Separate-reader scores](visible.csv) · [Branch optima and entropies](targets.csv)

## Why the direction changes

The vote-conditioned base can supply the required correction directly whenever the result lies in the probability interval. Solving $(1-a)p_v+av=q+\rho(v-q)$ gives

$$p_v=q+\frac{\rho-a}{1-a}(v-q).$$

The slope against the vote changes sign exactly at $\rho=a$. Outside the feasible range the optimal base is clipped to the nearest endpoint.

The reader with just one logit has to compromise. Let $r_v=(1-a)q+av$, evaluated at the base probability $p=q$, and $B(x)=x(1-x)$. For fixed $0<a,q<1$, the derivative of expected mixed log loss with respect to the shared **probability** at $p=q$ equals

$$L'(q)=\frac{(1-a)^2aB(q)}{B(r_0)B(r_1)}(a-\rho)(2q-1).$$

The first factor is positive. For $q>1/2$ the derivative is positive when memory is overweighted and negative when underweighted. Each conditional loss has second derivative $(1-a)^2[y/r^2+(1-y)/(1-r)^2]$ for conditional truth $y$ and current combined forecast $r$. It is positive, so the optimum moves opposite to the derivative. At $q=1/2$ the shared reader stays at one half. At $q=.20$ the displacement reverses relative to $q=.80$. A halfway objective moves the optimum strictly between those for ordinary and mixed training whenever they differ in the interior.

The [Lean file](Reliability.lean) establishes the marginal, vote-response contrast, feasible correction algebra, derivatives and positive slope factor. Strict convexity, the interpretation of mutual information and the observed optimizer trajectories are separate calculations. Run `bash proof.sh` with Lean 4.23.0 and Mathlib on the import path. The [audit](reliability.log) checks all seven statements with warnings as errors and standard axioms only.

## Reproduction and limits

The simulator used Python 3.12.14 with NumPy 2.3.5, CPU double precision and 17 paired starts. Run `bash reproduce.sh` in this folder with that Python on the path. The script verifies the frozen design and code, runs training and an independent scalar audit, and compares six output tables byte for byte. Run `python3 plot.py` to regenerate both figures.

* All 38 predeclared numerical and directional checks passed. There were 2,175 aggregate trajectory rows. The [audit log](audit.log) records 82 high-precision roots, 615 finite differences and an independent scalar replay of probabilities and losses. The [clean replay](replay.log) reproduced the six tables.
* The direct learner is the exact frequency conditional on the information given to the reader. In each trajectory table, p averages predicted probability, dp is mean absolute distance to that frequency, dt is mean distance to the objective’s reference, and predicted is mean combined probability. The visible rows average the two conditional branches by their population masses. The two regret columns subtract the entropy conditional on each forecast’s available information. The zero-based steps are pre-update states. The maximum errors cover all branches and starts. Numerical roundoff may produce tiny negative regrets near zero.
* Full restoration cancels the known multiplier before averaging. The scalar control matches total population weight per logit and step, not gradient norm. Starts measure sensitivity to initial conditions on the same law. They are not independent datasets. The two visibility choices differ in capacity. These examples establish what can happen under exact binary laws. They do not show how much of a language model’s behavior is due to compensation, how the same dynamics unfold under Adam, or whether a change would improve ordinary pretraining.
