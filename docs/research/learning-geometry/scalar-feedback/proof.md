# A scalar reduction that includes feedback

The earlier [moment calculation](../history-learning/README.md) took the gradient sequence as given. That left a question. If the scalar trains its own decoder, why should the next gradient agree? In exact arithmetic, agreement follows by induction under explicit assumptions.

## The state the decoder sees

Write $w$ for the helper's weights and $c$ for a fixed vector with strictly positive entries. The decoder sees the scalar $y = \sum_j c_j w_j$. At step $t$ a shared rule reads $y$ and the remaining state $X$. It returns the scalar loss derivative $g$ and the next state. The state can include the entire decoder, its optimizer and the random tape. Both systems must use the same rule and data at each step. For example, a group of logits can all receive the same shift. Then the derivative with respect to that shift is the predicted probability of the group minus whether the target belongs to it.

Each weight's derivative is $c_jg$ by the chain rule. With zero initialization, the first moment of weight $j$ is $c_j$ times the scalar first moment. Its second moment is $c_j^2$ times the scalar second moment. Scalar bias corrections preserve these relations. Consequently the corrected root second moment is multiplied by $c_j$.

## The actual update

Let $m$ denote the bias-corrected first moment and $r$ the root of the bias-corrected second moment. Let $a$ be the learning rate, $d$ the multiplicative weight-decay factor and $\epsilon>0$. Each normalized coordinate update simplifies as follows.

$$
\frac{c_j m}{c_j r + \epsilon}
= \frac{m}{r+\epsilon/c_j}.
$$

The one-weight implementation therefore takes the following step.

$$
y' = d y - a m \sum_j \frac{c_j}{r+\epsilon/c_j}.
$$

Its state contains one weight and two scalar moments. The constants remain fixed. The formula also works at zero second moment because epsilon is positive. Replacing every adjusted denominator with $r+\epsilon$ yields a simpler multiplier, which is generally an approximation.

## Why the next example can depend on this update

At initialization the projected weight, scaled moments and remaining state agree. If they agree before one step, the shared transition sees identical inputs. It returns the same derivative and next state. The moment identities and projection formula then restore the invariant for the next step. This proves the result for every finite number of steps even if the decoder's future gradients depend on its current helper.

In [Feedback.lean](Feedback.lean), `oneStep` checks this invariant and `allSteps` inducts over time. `Params.u` and `Params.t` are common correction multipliers, and `body` holds the other state. The proof allows time-varying hyperparameters shared by both runs. It assumes the factorized gradients and the shared transition. It does not prove a derivative of the implemented loss or that either model predicts well. Joint gradient clipping that depends on the helper's coordinate norm could violate the shared-transition assumption. The experiments clip the backbone separately.

[Audit of six theorems](Feedback.log) · [Verification script](verify.sh). Run with Lean 4.23.0 and the corresponding Mathlib on the import path. Real equality need not survive floating-point summation or kernel ordering. That is why the empirical test uses independent training and an explicit loss margin.
