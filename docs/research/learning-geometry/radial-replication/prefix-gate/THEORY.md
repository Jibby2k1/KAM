# How much drift can a gate survive?

Suppose the neural predictor assigns the correct word probability 0.75 in group A and 0.25 in group B. The count table has the reverse pattern. A gate must recognize the group before seeing the next word. Give the network 60% of the vote on A and 40% on B. Both groups now give the right word probability 0.55.

![A lower bound can expire before the benefit disappears](certificate.png)

If A has share w, a constant neural weight x gives correct probabilities 0.25 + 0.5x in A and 0.75 − 0.5x in B. Differentiating the weighted log loss gives optimal x = 2w − 0.5 clipped to [0,1]. The green curve compares this best fixed choice with the frozen gate. The orange curve applies the [transfer proof](shift/README.md) using source groups of equal size, the reference weight 0.5 and an allowed slope error of 0.02. We checked the analytic optimum against 2,001 candidate weights at 301 shifts.

The certificate expires after a shift of about four percentage points and the true gain turns negative just beyond 21 points. This is a constructed illustration. The empirical gate uses three predictive features. The proof supplies no estimate of their forecasting accuracy, and we have no independently established slope-error budget on the real panels.
