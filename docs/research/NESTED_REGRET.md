# When does a better prediction reveal new information?

[Lean proof](NestedRegret.lean) · [Compiler and axiom audit](NestedRegret.audit) · [Finite examples](NESTED_FIXTURE.json) · [Calculation](nested_fixture.py) · [Plot code](nested_plot.py)

[Try a reversed clue](https://www.raulv.dev/KAM/clue.html) · [A signed model at equal capacity](SIGNED_ODDS.md) · [What transferred to a new publisher](MEMBERSHIP_CONFIRM.md)

A memory reader predicts whether the next token is among the words it can retrieve. Suppose all contexts have a 50% chance of a hit. A reader that raises its forecast from 25% to 50% saves 143.84 millinats per prediction, even if its new feature is useless. Now split the contexts equally between 20% and 80% hit rates. The same feature can help by 185.74 millinats or hurt by 473.42, depending on which group the reader trusts.

![A binary hit forecast gains or loses predictive accuracy as the reader changes its use of the same feature. A separate calibration example improves with zero new information.](nested-regret.png)

These constructed examples use known probabilities. No training data or evaluation text enters the calculation.

## Exactly what changes

Let $H$ be the hit indicator. Each fine feature cell $i=(Z,W)$ has probability $w_i$ and hit rate $p_i$. The coarse reader sees only $z(i)=Z$. For a cell $a$ of positive probability, its best population forecast is the weighted average

$$
c_a=\frac{\sum_{z(i)=a} w_i p_i}{\sum_{z(i)=a} w_i}.
$$

Set $c_a=0$ in empty cells, which have zero weight. Write $q_a$ for the fitted coarse forecast, $r_i$ for the fitted fine forecast, and $D$ for Bernoulli KL divergence in nats. For a forecast $f$, $L(f)$ is expected negative log probability of the realized hit or miss. Grouping terms by coarse cell and subtracting the two oracle losses gives

$$
\begin{aligned}
G &= L(q)-L(r) = I + R_{\rm old}-R_{\rm new},\\
I &= H(H\mid Z)-H(H\mid Z,W)=\mathbb E_i D(p_i\Vert c_{z(i)}),\\
R_{\rm old}&=\mathbb E_i D(c_{z(i)}\Vert q_{z(i)}),\qquad
R_{\rm new}=\mathbb E_i D(p_i\Vert r_i).
\end{aligned}
$$

Here $I=I(H;W\mid Z)$ is conditional mutual information. It vanishes exactly when $p_i=c_{z(i)}$ for every positive-weight cell. Each regret measures how far a fitted predictor falls short of its own oracle. The proof also shows how information losses add under successive feature compressions, provided each step uses the correct induced weights.

If independent arguments give $R_{\rm old}\le A$ and $R_{\rm new}\le B$, then $G-A\le I\le G+B$. An exact coarse oracle makes $G$ a lower bound. An ordinary learned baseline can be wrong within its own cells, so its comparison with a richer reader alone cannot measure $I$.

## A second check using squared probability error

Under the binary Brier convention $\mathbb E[(H-f)^2]$, the same decomposition holds with squared differences in place of KL. The oracle gain becomes $V=\mathbb E_i (p_i-c_{z(i)})^2$. The checked inequalities give

$$
V\le I\le \mathbb E_i\frac{(p_i-c_{z(i)})^2}{c_{z(i)}(1-c_{z(i)})}.
$$

The lower bound uses a conservative square-root distance argument. The upper bound follows from the tangent inequality for the logarithm. It can be loose when the coarse forecast is nearly certain. Exactly deterministic cells contribute zero on both sides because all their positive-weight refinements agree.

## What the derivative check establishes

For separate parameters and fixed inputs, write the loss along any two parameter paths as $b(x)+t(y)$. Changing $x$ has the same loss effect at every $y$, even for finite steps. If the single-path derivatives exist, both orders of mixed derivative vanish. A gradient stop in an implementation can still allow shared features to change on the next forward pass. Applying this argument requires actual functional separation over the parameter changes being compared.

## Scope and reproduction

The 26 Lean statements cover finite laws, allowing zero-weight cells and deterministic outcomes. Use total mass one for the expectation interpretation. Each forecast must assign positive probability to each possible outcome on its active cells. Algebraic equalities using Lean's total real logarithm have their probabilistic meaning only on this support. The proof supplies no sampling interval or claim that a fitted network attains either oracle.

Use Lean 4.23.0 and Mathlib v4.23.0 with `lake env lean -DwarningAsError=true NestedRegret.lean`. The audit records the source digest and assumptions for every theorem. Run `python3 nested_fixture.py` to enumerate all outcomes with rational masses, exact Brier arithmetic, and 72-digit decimal logarithms. The fourth law exercises deterministic and zero-mass cells. A separate negative check rejects a support violation. Run `python3 nested_plot.py` with NumPy and Matplotlib to draw the figure.
