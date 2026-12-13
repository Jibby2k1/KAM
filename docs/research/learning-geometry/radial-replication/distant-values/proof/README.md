# When a harmful swap can hide a helpful deletion

Take one query of one plain attention head. Recent keys include the current token and up to two predecessors. Let $b_j$ denote the recipient's nonnegative attention weight on each distant key and $m=\sum_j b_j$ the total distant mass. Write $h$ and $r$ for the recent and distant value means after normalizing each group separately. Then the intact output is $o=(1-m)h+mr$.

## Two interventions move the output in different directions

**Exchange** keeps the receiving query and keys fixed. Each distant value $v_j$ is replaced with the same-position donor value $d_j$. If $m>0$, let $r'$ be the donor mean computed with the recipient's conditional weights. For any bound $R$ on the individual differences,

$$
o_{\rm swap}-o=\sum_j b_j(d_j-v_j)=m(r'-r),
\qquad
\|o_{\rm swap}-o\|\le mR,\qquad R\ge\max_j\|d_j-v_j\|.
$$

Nonnegative weights and the triangle inequality give the bound. It is sharp when every donor value differs by the same vector of length $R$. Differences can also cancel. Thus a head's mass alone cannot rank its sensitivity.

**Suppression** removes the distant keys and recomputes the softmax over recent keys. Dividing their original weights by $1-m$ gives exactly this softmax. For positive mass on both groups,

$$
o_{\rm suppress}-o=m(h-r),\qquad
\|o_{\rm suppress}-o\|=m\|h-r\|.
$$

At the first three queries there are no distant keys, so both interventions leave this head unchanged.

## A verified counterexample

Pair two four-position prefixes with opposite binary labels $y=+1,-1$. Each has three recent values $2y$ carrying weight $1/6$ apiece and one distant value $y$ carrying weight $1/2$. Swapping distant values gives each prefix the other prefix's $-y$. The fixed decoder uses the head output $z$ as the binary logit difference, with target loss $\log(1+e^{-yz})$.

| Condition | Output | Correct-label margin | Loss in nats |
|---|---:|---:|---:|
| Exchange | $y/2$ | 0.5 | 0.4741 |
| Intact | $3y/2$ | 1.5 | 0.2014 |
| Suppression | $2y$ | 2 | 0.1269 |

Both prefixes have the same ordering. The original distant value points toward the right label, yet it dilutes a stronger recent prediction. Swapping hurts and suppression helps.

## Scope

The bound is on the head output before concatenation and the output projection, for fixed recipient attention weights during exchange. It places no direct bound on downstream token losses. The [experiment](../distant.py) exchanges values in one head and suppresses distant keys in all heads of one layer. Downstream operations are recomputed. Recent states in a later layer may already carry distant information.

[Distant.lean](Distant.lean) proves the identities and strict loss ordering in exact real arithmetic. The table shows rounded evaluations. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib available on the Lean path. The [audit](audit.log) lists 17 theorems checked with warnings treated as errors.
