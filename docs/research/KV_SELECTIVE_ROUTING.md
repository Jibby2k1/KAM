# Can the compressed state identify routing errors that matter?

**Exact archive information localizes useful routing repairs to a quarter of the attention heads per query. The compact packet's own signal does not reliably identify those heads.** At the same 25% repair rate, ranking heads by the archive's change to their read recovers **71%** of the full ordinary prediction gain on web text and **74%** on Scottish audit reports. A ranking calculated from the compact packet recovers **42% / 41%**. Its advantage over same-rate and attention-mass-matched controls does not replicate across both panels. [Previous two-prototype experiment](KV_TWO_PROTOTYPES.md)

![The archive-guided repair selects more of the local edit energy and recovers more of the full gain. The largest feature values often coincide with larger prediction gains.](../demo/kv-selective-routing.png)

| Routing replacement vs no replacement | Web all targets | Web older-absent | Scotland all targets | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| All 32 heads | +0.00584 [0.00424, 0.00753] | +0.00410 [0.00178, 0.00642] | +0.01553 [0.00997, 0.02072] | +0.00481 [0.00120, 0.00897] |
| Eight heads, archive displacement | +0.00417 [0.00269, 0.00558] | +0.00266 [0.00066, 0.00461] | +0.01146 [0.00588, 0.01619] | +0.00345 [−0.00104, 0.00746] |
| Eight heads, packet displacement | +0.00243 [0.00107, 0.00371] | +0.00111 [−0.00099, 0.00303] | +0.00633 [0.00251, 0.01071] | +0.00242 [−0.00136, 0.00592] |
| Eight heads, rotate selection across heads | +0.00195 [0.00088, 0.00297] | +0.00131 [−0.00031, 0.00290] | +0.00408 [0.00219, 0.00699] | +0.00134 [−0.00278, 0.00543] |

These are paired next-token loss reductions in nats/token with simultaneous intervals. There are **23,680 / 9,391** ordinary and older-absent targets on web across 160 host groups and **8,192 / 2,263** on Scottish text across eight council pairs. Ordinary perplexity for the unrepaired, packet-selected, archive-selected and full-repair arms is **9.876, 9.852, 9.835 and 9.818** on web, and **13.441, 13.356, 13.288 and 13.234** on Scotland.

## The repair and the selection are separate

At each later layer of frozen SmolLM2-1.7B, the symmetric two-prototype packet supplies the total attention on older text and its approximate value read within each of 32 older groups. The intervention substitutes only the normalized probabilities across the older groups at selected heads. Earlier and later queries use the resulting trajectory. Even when the selection is calculated from the compact packet, the repair itself needs the original older keys and group assignments. The packet uses **5.91 MiB** of persistent older state. The archived keys and group assignments add about **36.02 MiB** during the diagnostic.

Archive displacement ranks heads by the attention-weighted norm of the change from exact group routing. The compact signal makes an analogous comparison between one and two representatives per group. On average the archive rule selects about **74% / 74%** of squared local repair energy, the packet rule selects **57% / 55%**, and the cyclic rule selects about **25% / 25%**. Lean verifies that selecting the largest head scores maximizes the sum of those scores at fixed cardinality. Joint residual projections and downstream layers can change how that local energy affects token loss. [Lean proof](ThresholdSelection.lean) · [Axiom audit](ThresholdSelection.audit)

## Where the useful errors occur

Selecting two heads from each within-query older-attention quartile leaves the archive-informed result visible. Its ordinary gain over a cyclic rule with the same quartile quotas is **+0.00208 [0.00079, 0.00337]** on web and **+0.00710 [0.00466, 0.01053]** on Scotland. The equivalent packet comparison is **+0.00119 [0.00004, 0.00231]** and **+0.00189 [−0.00086, 0.00577]**. Thus the packet feature misses the registered replicated selection criterion.

For positions in the highest web-defined bin of packet displacement, full repair gains **0.01466** ordinary nats/token on web and **0.03117** on Scotland, versus overall gains of **0.00584 / 0.01553**. The bin contains 2,368 web and 1,933 Scottish targets. This is a descriptive signal about which token positions benefit from editing all heads. It leaves open whether the feature can identify the useful head within each position.

HiPerGator array **55152324** completed both deterministic replays outside Bala. Both replays verify exactly 8/32 selected heads per query in the limited arms, 2/8 in each older-attention quartile for stratified arms, and bitwise per-window loss parity for the packed reference. Both text panels had already been opened. [Web audit and deciles](kv-selective-routing-web.json) · [Scottish audit and deciles](kv-selective-routing-scot.json)
