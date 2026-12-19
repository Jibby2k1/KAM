# A bound on the best possible vocabulary bias

How well could a frozen model predict the very data used to choose a vocabulary bias, even with full knowledge of the outcomes? A table with the right row and column sums gives a lower bound on its best possible loss. Any candidate scored on the observed vocabulary gives an upper bound. These bounds concern the same finite sample. They carry no guarantee about future predictions.

## Lower bound

Let $z_i(v)$ be fixed real logits, $y_i$ the observed continuation at each row, and $b_v$ any shared vocabulary bias. Write $q_{i,b}$ for the softmax of $z_i+b$. The total negative log likelihood in nats is

$$
L(b)=\sum_i\left[\log\sum_v \exp(z_i(v)+b_v)-z_i(y_i)-b_{y_i}\right].
$$

Choose a nonnegative table $r_i(v)$ with each row summing to one and each column summing to the number of observations of that token. Define $H(r_i)=-\sum_v r_i(v)\log r_i(v)$ with the zero contribution interpreted as zero. Then

$$
B(r)=\sum_i H(r_i)+\sum_{i,v}r_i(v)z_i(v)-\sum_i z_i(y_i),
$$

$$
L(b)-B(r)=\sum_i D_{\rm KL}(r_i\Vert q_{i,b})\ge 0.
$$

Expanding the KL gives each row's log normalizer. The coefficient of $b_v$ in the total difference outside the KL term is the column sum of $r$ minus the observed count. Exact balance cancels it. With only approximate column balance that residual must be retained. A small count error can be multiplied by an arbitrarily large bias.

The bound is tight for a finite $b$ exactly when every proposed row equals the corresponding fitted softmax. With at least one row, an unobserved token makes the inequality strict at every finite bias. This statement alone gives no strictly positive bound on the limiting gap.

## Upper bound with zero-count tokens

Keep any vocabulary subset $S$ containing every observed target. Write $L_S(b)$ for the loss with each normalizer restricted to $S$. Dropping positive terms lowers the loss at a fixed bias. For the converse, add $\log a$ to biases outside $S$ for $a>0$ and leave the others unchanged. Call the new bias $b^{(a)}$. Let $Z_{i,S}$ and $Z_{i,S^c}$ be the two parts of the original normalizer. Since $\log(1+x)\le x$ for $x\ge0$,

$$
L(b^{(a)}) \le L_S(b)+a\sum_i Z_{i,S^c}/Z_{i,S}.
$$

The coefficient of $a$ is finite. Thus any lower bound valid for every full bias also holds for each restricted candidate. In particular,

$$
B(r)\ \le\ \inf_c L(c)=\inf_c L_S(c)\ \le\ L_S(b).
$$

This explains why a feasible restricted candidate gives an upper bound on the full infimum even though its value can be strictly below the full loss at the same bias.

## What Lean checks

* [GibbsRow.lean](GibbsRow.lean) proves the row decomposition, KL nonnegativity and its equality condition, including zero cells.
* [Certificate.lean](Certificate.lean) proves the column residual, exact gap, bound, equality criterion and strictness with absent labels.
* [Restriction.lean](Restriction.lean) proves the finite approximation, equality of infima and two-sided enclosure. Its final theorem converts nonnegative integer entries into a feasible witness when every row sums to the same positive integer $M$ and every column sums to $M$ times its observed count. Divide each entry by $M$.

The premises are exact. These theorems do not verify numerical logits, count checks in an external program, rounding of entropy or log normalizers, or convergence of any fitting routine. An implementation must validate those points separately. Totals use natural logarithms. Divide both endpoints by the same positive byte count and by $\log 2$ to compare in bits per byte.

## Reproduction

Use Lean 4.23.0 with built Mathlib v4.23.0 and dependencies on LEAN_PATH. Run **bash proof.sh** here, or run the script from a compatible Lake environment. LEAN_BIN may point to the Lean executable. The script treats warnings as errors, checks all 32 theorem names against their printed axiom lists and permits only propext, Classical.choice and Quot.sound.
