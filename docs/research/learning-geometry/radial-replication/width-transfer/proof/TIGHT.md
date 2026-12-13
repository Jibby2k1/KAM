# How much can the predictive distribution change?

Suppose every logit changes by an amount between $a$ and $b$. Write $d=b-a$, let $P,Q$ denote the softmax distributions before and after the change, and use natural logarithms. The [first stability bound](README.md) gives a quadratic estimate for their symmetric relative entropy. The [sharper proof](Tight.lean) gives

$$
J=D(P\Vert Q)+D(Q\Vert P)\le \frac{d^2}{4}.
$$

The factor $1/4$ is optimal among uniform quadratic bounds. If the logit changes range from 4.99 to 5.01, the total symmetric divergence is at most 0.0001 nats. The large common shift drops out. A particular next token can still experience a loss change as large as the linear bound of 0.02 permits.

## Why the midpoint matters

Write $\delta_i$ for the change of logit $i$. Define $h_i=(a+b)/2-\delta_i$, so $|h_i|\le d/2$. The log probability ratio $\log(P_i/Q_i)$ differs from $h_i$ by a constant across the vocabulary. That constant vanishes in the sum because $\sum_i(P_i-Q_i)=0$. Hence

$$
J=\sum_i (P_i-Q_i)\log(P_i/Q_i)
 =\sum_i (P_i-Q_i)h_i.
$$

For a single token write $p=P_i$, $q=Q_i$, $r=p-q$, $s=p+q$. Both probabilities are positive. The elementary log inequality

$$
2r^2\le sr\log(p/q)
$$

and the nonnegative square $(2r-sh_i)^2$ give

$$
4rh_i \le 4r^2/s + sh_i^2
\le 2r\log(p/q)+s d^2/4.
$$

Sum over tokens. The left side becomes $4J$ and the right side becomes $2J+d^2/2$, giving the result.

Lean verifies the log inequality without a calculus assumption. For $t\ge0$, put $R(t)=2(1-e^{-t})/(1+e^{-t})$. The inequality $e^{-t}\ge1-t$ yields $R(t)\le t+t^2$. Direct algebra gives $R(2t)\le2R(t)$. Halving the argument repeatedly gives $R(t)\le t+t^2/2^n$ for every natural number $n$, hence $R(t)\le t$. Apply this with $t=|\log p-\log q|$.

## Why no smaller quadratic constant works

Swap two logits from $(t,0)$ to $(0,t)$ for $t>0$. Then $d=2t$ and

$$
J=2t\frac{e^t-1}{e^t+1}
\ge \frac{t^2}{1+t/2}.
$$

The lower bound follows from $e^t\ge1+t$. Thus $J/d^2$ approaches $1/4$ as $t$ decreases to zero. The theorem `quarter_optimal` supplies an explicit counterexample to every proposed constant $k<1/4$ by choosing $t=1-4k$. This establishes the best uniform coefficient. It does not claim equality at every fixed positive range.

## Returning to the attention head

Let $p$ now denote the effective signed weight on the current token, $x$ its value, and $y$ the earlier conditional mean. Clamping the weight to zero when negative moves the head by $\max(0,-p)\|x-y\|$. If every readout logit changes by at most $L$ times this distance after subtracting a common shift, the theorem `clamp_quarter` gives

$$
J\le \left(L\max(0,-p)\|x-y\|\right)^2.
$$

This is a conditional statement for a fixed computation and one head output. The sharper bound concerns a distributional change. It does not determine which model predicts the true next token better, estimate $L$ in a trained network, or prove that the effect survives a width change.

## Verification

[Tight.lean](Tight.lean) imports [Stability.lean](Stability.lean). In a Lean and Mathlib 4.23.0 environment, run the following commands from this directory.

```sh
lake env lean -DwarningAsError=true --root=. -o Stability.olean Stability.lean
lake env sh -c 'LEAN_PATH="$PWD:$LEAN_PATH" lean -DwarningAsError=true Tight.lean'
```

The [additional axiom audit](tight.log) covers 14 theorems. Only `propext`, `Classical.choice` and `Quot.sound` appear.
