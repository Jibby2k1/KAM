# Do two representatives per group fix compressed attention routing?

**Two representatives reproduce archive routing more closely and modestly improve prediction over the previous compact summary. Both tested designs still trail 64 exact records at the same storage ceiling.** On the two opened panels, the symmetric method reduces divergence from the exact routing distribution by about **32%** at the scored positions, and recovers only about **9%** of the ordinary prediction gain available from the exact-routing intervention. [Cluster-routing intervention](KV_CLUSTER_ROUTING.md)

![Routing agreement by depth and paired prediction loss versus 64 exact older records](../demo/kv-two-prototypes.png)

| Comparison | Web all tokens | Web older-absent | Scotland all tokens | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Symmetric pairs vs earlier rank-one summary | +0.00148 [0.00043, 0.00263] | +0.00058 [−0.00102, 0.00225] | +0.00413 [0.00127, 0.00701] | +0.00165 [−0.00262, 0.00603] |
| Symmetric pairs vs 64 exact records | −0.01321 [−0.01880, −0.00810] | −0.00736 [−0.01337, −0.00173] | −0.03673 [−0.05694, −0.02327] | −0.00801 [−0.01720, 0.00146] |
| Unequal pairs vs 64 exact records | −0.01367 [−0.01941, −0.00862] | −0.00790 [−0.01409, −0.00243] | −0.03914 [−0.06015, −0.02484] | −0.00798 [−0.01993, 0.00445] |

The table reports paired reductions in next-token loss in nats/token with simultaneous intervals. The unchanged web panel contains **23,680 / 9,391** ordinary and older-absent targets across 160 host groups. The Scottish audit panel contains **8,192 / 2,263** across eight council pairs. The ordinary perplexities of the symmetric method, its variant using its own estimated older attention share, 64 exact records, and the archive-routing control are **9.902, 9.876, 9.772, 9.763** on web and **13.523, 13.441, 13.035, 12.998** on Scotland. Neither pair passes the registered web comparison with the exact bank.

## Geometry and matched edits

Each layer groups 767 older records into the same 32 groups as the prior experiment, including a pinned singleton. The symmetric encoder represents each other group as two equal-weight records along its leading key-variance direction. Its values come from the linear relation between key displacement and value displacement. The unequal alternative splits each group along the direction and keeps both subgroup means and counts. Across twelve later layers the old-state cost is **5.91 MiB** for symmetric pairs and **5.95 MiB** for unequal pairs, versus **6.00 MiB** for exact64. Packing uses the original prefix. Each compact reader subsequently consumes just the stored packet.

The symmetric pair improves ordinary loss over both the routing-offset shuffle and the norm-matched value-direction shuffle on both panels. On web these gains are **0.00126 [0.00003, 0.00262]** and **0.00275 [0.00153, 0.00415]**. Routing correction alone trails the combined symmetric read. Allowing the symmetric packet to change its total older attention share adds **0.00270 [0.00152, 0.00393] / 0.00611 [0.00316, 0.00833]** ordinary nats/token against the fixed-share arm.

At fixed native queries, the symmetric pair reduces mean routing divergence from **0.191 to 0.131** on web and **0.235 to 0.159** on Scotland. Top-group agreement goes from **95.16% to 95.66%** and **92.89% to 93.69%**, respectively. These averages can miss the particular queries and value differences that matter for prediction. The three fixed-share comparisons against exact records in the figure test that distinction directly.

## What two points preserve

If a group really has two equal-weight score modes at the mean plus or minus displacement $x$, its total unnormalized attention mass is the mean-score mass times $\cosh(x)$. The conditional read is its mean value plus $	anh(x)$ times the value displacement. Lean verifies the two-point formulas and that the signed multiplier has magnitude at most one.

Lean also checks a limit of moment matching. Four pairs with scores at $\pm x$ have the same size, mean and variance as a group with six zeros and one pair at $\pm 2x$. The latter has strictly larger exponential mass for any nonzero $x$. This example explains how a summary can preserve the leading variance and still give the wrong weight to a group. [Lean proof](TwoPrototype.lean) · [Axiom audit](TwoPrototype.audit)

HiPerGator array **55151686** completed both deterministic replays outside Bala. The CPU fixture verifies the two-point partition, the normalized read, fixed-share equivalence and extreme logits. All five common per-window reference scores match the archived replays exactly. Both evaluated text panels had already been opened. [Web audit and head geometry](kv-two-web.json) · [Scottish audit and head geometry](kv-two-scot.json)
