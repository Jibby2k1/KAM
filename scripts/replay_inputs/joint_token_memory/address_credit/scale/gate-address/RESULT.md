# Finding the target and giving it weight are separate effects

After 8.39 million training targets, correct address supervision improves the intact model by **0.03574 nats/token** over NLL-only dot. In a frozen replay, **0.03445** nats/token of that difference is allocated to the contextual decoder and lexical cache together. The learned gate contributes **−0.00037** on average, even though changing the gate helps on tokens the lexical cache misses. The geometric vote contributes **+0.00166**, with a paired interval that includes zero. Compared with age-shifted labels, the vote contribution is positive with a resolved interval.

## Matched results

All intervals are joint 95% bootstrap intervals over **1,389 source hosts and three paired training seeds**. Positive numbers favor correct address labels. Every seed scores the same 196,608 previously opened FineWeb-Edu targets in 1,536 windows. Eligible targets are the 87,792 positions where the correct token exists earlier in the geometric pool and is absent from the fixed lexical shortlist. The other 108,816 positions are their complement.

| Targets and comparison | Intact gain | Base and lexical | Gate | Selected vote |
| --- | ---: | ---: | ---: | ---: |
| All, vs. NLL-only dot | +0.03574 [0.01471, 0.07198] | +0.03445 [0.01475, 0.06899] | −0.00037 [−0.00061, −0.00012] | +0.00166 [−0.00080, 0.00412] |
| Eligible, vs. NLL-only dot | +0.04123 [0.00623, 0.10154] | +0.03322 [0.00148, 0.09004] | +0.00521 [0.00446, 0.00595] | +0.00280 [−0.00251, 0.00806] |
| Other, vs. NLL-only dot | +0.03130 [0.02047, 0.04793] | +0.03544 [0.02464, 0.05179] | −0.00488 [−0.00522, −0.00450] | +0.00074 [0.00037, 0.00115] |
| All, vs. age-shifted labels | +0.05550 [0.03514, 0.08486] | +0.04671 [0.02664, 0.07423] | −0.00033 [−0.00058, −0.00006] | +0.00911 [0.00662, 0.01160] |
| Eligible, vs. age-shifted labels | +0.07770 [0.04792, 0.11715] | +0.04901 [0.01920, 0.08479] | +0.01019 [0.00900, 0.01117] | +0.01850 [0.01304, 0.02393] |
| Other, vs. age-shifted labels | +0.03759 [0.02436, 0.05815] | +0.04486 [0.03205, 0.06540] | −0.00881 [−0.00946, −0.00803] | +0.00154 [0.00129, 0.00181] |

On eligible positions, correct supervision converts 16.40% of all positions from a dot miss to a hit and loses 8.94% in the other direction, a net 7.46-point recovery gain. Compared with dot, the gate opens and the correct vote rises on 24.11% of eligible targets, while the gate also opens and the vote falls on 13.72%. The signs show why a more open gate and more recovered hits alone give an incomplete account of likelihood. [Learning curves and gate–vote quadrants](https://www.raulv.dev/KAM/research-archive.html#gate-address-credit)

## A worked mixture

Write the probability of the correct token as $s(g,v)=(1-g)\ell+gv$. Here $\ell$ is the lexical mixture and $v$ is the geometric branch. Use an illustrative lexical probability $\ell=0.02$ and improve $v$ from $0.01$ to $0.05$. At gate $g=0.10$, the whole model's probability rises from $0.019$ to $0.023$, a gain of $0.191$ nats. At $g=0.80$, it rises from $0.012$ to $0.044$, a gain of $1.299$ nats. The larger gate magnifies the improvement while reducing the starting probability in this example.

The cross products explain the ordering. For fixed positive $\ell$,
$$
s(g_1,v_1)s(g_0,v_0)-s(g_1,v_0)s(g_0,v_1)=\ell(g_1-g_0)(v_1-v_0).
$$
With positive mixture probabilities, taking logs yields the increasing difference. This holds even if both values of $v$ are below $\ell$. [Lean proof and exact allocation](GateAddressCredit.lean) · [Axiom audit](GateAddressCredit.audit)

## Replay and scope

The geometric branch evaluates $(1-L)p+Lm$, with shared fixed dose $L$, contextual probability $p$, and actual correct vote mass $m$ from the selected locations. At each identical text position we cross the pair $(p,\ell)$, the gate, and $m$, each taken from either checkpoint. The two intact corners reproduce the original held score, within $1.14\times10^{-7}$ nats/token at the largest host-wise discrepancy. Averaging each component's change over the six insertion orders gives three terms that sum exactly to the intact difference. Initial effects are zero. The intermediate checkpoint uses 2.10 million targets.

The selected-vote term jointly includes selection and weighting. The base-and-lexical term includes the trained lexical mixture, so it differs from the earlier fully bypassed decoder comparison. The scalar swaps describe how these frozen checkpoints use evidence on the opened panel. The separate gradient-routing intervention is the evidence about training routes. [Earlier decomposition and causal value edits](../RESULT.md) · [Gradient-route comparison](../gradient-routes/RESULT.md)

All three HiPerGator replay tasks completed. [Aggregate scores and intervals](summary.json) · [Figure script](plot.py)
