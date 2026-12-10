# What does compact attention memory lose?

**Restoring what comes back from older text helps much more than restoring how much attention it gets.** The result holds on both opened panels, including for tokens absent from the older text. Restoring both components improves ordinary prediction beyond the sum of the individual repairs. These interventions use the full older archive as a diagnostic. [Compressed-memory experiment](KV_MOMENT_GEOMETRY.md)

![Paired prediction gains from restoring older attention mass or value, and the low older-attention mass of the two biggest final-layer geometric outliers](../demo/kv-mass-value.png)

| Repair compared with the compressed packet | Web all tokens | Web older-absent | Scotland all tokens | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Exact older attention share | +0.00161 [−0.00202, 0.00547] | −0.00036 [−0.00493, 0.00461] | +0.00242 [−0.00538, 0.01028] | −0.00588 [−0.01893, 0.00392] |
| Exact older value read | +0.03307 [0.02693, 0.04022] | +0.01868 [0.01430, 0.02313] | +0.11122 [0.07336, 0.15909] | +0.02174 [0.01521, 0.02818] |
| Both exact | +0.05666 [0.04482, 0.07059] | +0.02829 [0.01973, 0.03746] | +0.23374 [0.14741, 0.33857] | +0.02940 [0.01097, 0.04900] |

Values are reductions in next-token loss in nats/token. Intervals are simultaneous within each panel, paired by 160 web host groups and eight Scottish council pairs. The panels have 23,680 and 8,192 ordinary targets, and 9,391 and 2,263 older-absent targets. The exact-value arm still uses the approximate share of attention on older text. It improves over the 64-record exact shortlist by **0.01836 [0.01324, 0.02432]** and **0.06986 [0.04073, 0.11562]** on ordinary prediction. Ordinary perplexity for compressed, exact-share, exact-value and both-exact is **9.917, 9.901, 9.595 and 9.371** on web and **13.586, 13.553, 12.156 and 10.754** on Scotland.

## How the mechanisms separate

Attending over recent and older tokens gives a mixture of the normalized reads from each block. The intervention keeps the native recent read and causal mask inside each layer. It independently takes the older share and older normalized value read from the compressed packet or an archive-exact calculation. Whole-stack interventions can change queries downstream. In a single layer at a fixed query, the interaction term is exactly the change in older share times the change in the older read. When comparing two older reads at fixed share, the local change is attenuated by that share.

The compressed scheme uses the cluster's mean logit plus log count. In exact real arithmetic, the exponential of a mean logit times count is at most the sum of exponentiated logits. On scored positions the observed mean older attention share is **34.8% versus 38.8%** native on web and **33.2% versus 38.3%** native on Scotland. Correcting that scalar alone leaves the normalized older read approximate. At fixed dense queries, errors in routing among old clusters account for **65% / 60%** of pooled squared older-read error, within-cluster values account for **33% / 39%**, and the signed cross term supplies the remainder. These geometric shares measure reconstruction error. The direct value repair corrects both sources of that read error. [Lean proofs and audit](AttentionMassValue.lean) · [Axiom audit](AttentionMassValue.audit)

## A geometric outlier can have a small causal effect

Final-layer heads 10 and 15 had the two largest additions to pooled read error on the web panel. At the scored queries they allocate just **0.068%** and **0.389%** of their native attention to older text on average. Dropping either correction or both left ordinary prediction effects unresolved on both panels. The paired intervention against a same-head norm-preserving rotation also missed the replicated direction-specific criterion. The nearest comparison heads still had substantially higher older mass, which limits across-head interpretation. The paired comparison within the same heads avoids that mismatch.

HPG array **55149550** completed both primary replays. In the deterministic replication **55150444**, the value-only advantage over mass-only remains resolved on both metrics and panels. Some smaller conditional interaction and rotation contrasts change their intervals or signs. The both-exact endpoint is within **0.00051 nats/token** of the original packed-dense reference across both outcomes and both implementations. The compact baseline shows up to **0.00229 nats/token** drift versus its earlier archived implementation, with each causal contrast paired within its own replay. [Web audit and head data](kv-crossover-web.json) · [Scottish audit and head data](kv-crossover-scot.json) · [Deterministic sensitivity](kv-crossover-deterministic.json)
