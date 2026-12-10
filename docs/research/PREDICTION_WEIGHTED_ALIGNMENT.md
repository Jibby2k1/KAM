# Does matching predictive directions improve token loss?

A rank-eight map fitted to a prediction-weighted state error brings the
transplanted output closer to the broader-data model’s probabilities.
The observed next-token loss gate still misses. The exact decomposition
shows where the improvement goes.

| Weighted map minus same-rank Euclidean map | Change in bits per byte | Simultaneous 95% interval |
| --- | ---: | ---: |
| Divergence from the broader model | −0.00840 | [−0.01035, −0.00641] |
| Signed target residual | +0.00933 | [+0.00441, +0.01408] |
| Observed next-token loss | +0.00093 | [−0.00296, +0.00487] |

The weighted map lowers the mean centered logit variance from 0.30186
to 0.27503. Its ordinary hidden-state RMSE is higher, 0.67179 versus
0.65188. Both maps fit the same paired states on 48 training hosts.
The evaluation uses 48 other hosts from the original training corpus.
The wrong-pair rank-eight control does worse. The preregistered gate
also required improvement over the Euclidean map. The three previously
opened panels remained untouched.

## An exact decomposition

Write z for the teacher logits, q for the transplanted logits and
p for the teacher probabilities. For an observed target y, the change
in negative log likelihood is

`KL(teacher || transplant) + sum_v p[v] (q[v] − z[v]) − (q[y] − z[y])`.

The second and third terms form the signed target residual. The
prediction-weighted regression approximates a local metric of the
teacher divergence through the centered variance of logit changes.
Lean verifies the centered variance, its common-shift invariance,
nonnegativity and the exact target-loss accounting. The implementation
checks the identity directly on every audit token against double
precision logits. [Lean source](PredictiveVariance.lean) · [Axiom audit](PredictiveVariance.audit)

## Does training on the actual tokens repair the gap?

We initialized two equal-rank readouts from the same Euclidean map.
One fit the broader model's probability distribution and one fit
the actual target tokens. A third fit shuffled target assignments.
All used the same 32 update steps with the same frozen feature
space and output table. The audited 64 hosts are disjoint from
the previous 48-host fit and 48-host audit sets.

| Control | Gain from fitting observed tokens (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Unchanged map | +0.00107 | [−0.00146, +0.00416] |
| Teacher-distribution fit | +0.00223 | [−0.00168, +0.00640] |
| Shuffled targets | +0.43958 | [+0.40751, +0.47686] |

The direct objective passes the shuffled control and misses the
joint advancement rule. Both fits test interface behavior on
training-corpus hosts. Generalization to a new publisher remains
open. HPG jobs 55045689, 55048174 and 55052060 completed, and an
independent bootstrap reproduced all six reported intervals.
[Aggregate measurements](output-objective-comparison-aggregate.json)

![Teacher divergence, target residual and observed loss under matched readouts](../demo/output-objective-comparison.png)

OpenAI's sparse-autoencoder evaluation similarly measures teacher
divergence and target cross entropy after an activation replacement.
Here the exact residual quantifies the difference between these two
objectives in a frozen output-interface test.
[Scaling and evaluating sparse autoencoders, section 4.1](https://cdn.openai.com/papers/sparse-autoencoders.pdf#page=6)
