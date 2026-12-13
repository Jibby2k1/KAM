# Which training variation survives averaging?

Suppose a training start changes the radial advantage by the same amount under all four orders. That shift appears four times in the table, but resampling the six starts gives it only six independent chances to vary. The same logic applies to the orders. An interaction is the remainder that cannot be explained by either axis alone.

## A rectangular table

Let $x_{ij}$ be dot loss minus radial loss for start $i$ and minibatch order $j$ on a fixed evaluation panel. The same calculation applies to log rank. For $m$ starts and $n$ orders write the grand mean as $g$. Define

$$
s_i=\bar x_{i\cdot}-g,\qquad o_j=\bar x_{\cdot j}-g,\qquad
r_{ij}=x_{ij}-g-s_i-o_j.
$$

Both main effects sum to zero on their own axis. The residual sums to zero along every row and column. When we square and sum, all three cross terms vanish. The [Lean proof](Order.lean) gives

$$
\sum_{ij}(x_{ij}-g)^2=n\sum_i s_i^2 + m\sum_j o_j^2 +\sum_{ij}r_{ij}^2.
$$

Dividing by $mn$ yields the average squared components $V_s,V_o,V_r$. These use the full number of entries in each average. They describe the observed table.

## What crossed resampling changes

A crossed draw uses the same row frequencies $u_i$ for every column and the same column frequencies $v_j$ for every row. Each vector sums to one. The draw's deviation from the grand mean is exactly

$$
\sum_i u_i s_i + \sum_j v_j o_j + \sum_{ij}u_i v_j r_{ij}.
$$

For independent draws of the two frequency vectors, the mean square of this deviation is

$$
a V_s + b V_o + ab V_r,
$$

when the starts and orders are each drawn independently and uniformly with replacement. Here $a$ and $b$ are the reciprocals of the numbers of starts and orders drawn. With six independent uniform start draws and four independent uniform order draws, all with replacement, the coefficients are $1/6$, $1/4$ and $1/24$. Treating all 24 cells as independent would give each component weight $1/24$ and miss the repeated effects.

To see the one-axis identity, square the mean of $k$ independent uniform draws of a function $f$. Its $k$ diagonal terms have expectation $\overline{f^2}$, while its $k(k-1)$ off-diagonal terms have expectation $\bar f^2$. Dividing by $k^2$ gives $\overline{f^2}/k+(1-1/k)\bar f^2$. Lean proves this one-axis formula by induction on the number of draws.

## Formal scope

`sum_squares` and `square_mean` hold for every nonempty finite rectangle of real scores. `crossed_draw` assumes normalized weights. `crossed_second_moment` proves the weighted mean-square identity assuming the two one-axis moment formulas, with independence represented by a product of weights. The theorem `iid_moment` discharges that premise. Each equally likely ordered sample of length $k$ is a function from draw positions to a finite index set, so the same index can appear repeatedly. The theorem `uniform_step` splits the sample into a first draw and a shorter sample. The proofs `total_first` and `total_second` then compute the moments of the sum. Finally `iid_crossed` gives the full mean-square formula for any positive draw counts with no extra moment assumptions. The proof does not check the random generator, floating-point calculations, percentile coverage or generalization to other training conditions.

Run `lake env lean -DwarningAsError=true Order.lean` with Lean and Mathlib 4.23.0. The [audit](audit.log) lists the axioms used by every theorem.
