# What survives shuffling the targets?

Fix a position, one vocabulary entry and one readout coordinate. Across donor windows let $y$ be the indicator that the entry is correct, $q$ its predicted probability and $h$ the coordinate of the augmented hidden state. The negative gradient of the mean softmax loss in this coordinate is $F=\overline{(y-q)h}$. Hold $q$ and $h$ fixed while assigning targets to windows.

## Three contributions

Use the population covariance, dividing by the number of windows. Expanding the centered products gives

$$
F=\underbrace{(\bar y-\bar q)\bar h}_{M}
+\underbrace{\operatorname{cov}(y,h)}_{Y}
-\underbrace{\operatorname{cov}(q,h)}_{Q}.
$$

The bias coordinate has $h=1$, so both covariances vanish. Compute the three terms separately at each position and then average. Pooling windows across positions before centering could introduce between-position effects.

## Why a shuffled gradient can point somewhere

At each fixed window, the uniform average over all assignments gives target $\bar y$. To see this, pair each permutation with the permutation obtained by swapping two input indices. Those two positions have identical average target, and every permutation preserves the global mean. All cyclic shifts, **including the identity**, give the same average because each index visits each target exactly once. Therefore both exhaustive averages of the raw gradient give

$$
U=\overline{(\bar y-q)h}=M-Q,\qquad F-U=Y.
$$

For two windows take $h=(1,-1)$, $y=(1,0)$ and $q=(0.75,0.25)$. The histogram mismatch is zero, yet $Y=0.5$ and $Q=0.25$. Correct pairing gives $F=0.25$. Swapping gives $-0.75$. The average is $-0.25$ because the prediction still varies with the state.

[Covariance.lean](Covariance.lean) verifies the algebra starting from the negative-gradient formula, including both exhaustive averages. The [Lean audit](covariance.log) covers 13 statements. A single shift can differ from the average. Normalizing after averaging can also differ from averaging normalized gradients. Neither the direction of transfer nor the response to retraining follows from the identities.
