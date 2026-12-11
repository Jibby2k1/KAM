# How many older keys preserve the context benefit?

We previously found that restoring the first older key eliminates
almost all of a layer-mask failure. With that key protected,
the remaining older tokens still improve next-token prediction.
Here we test how many exact older content keys the decoder
needs at a time. [Protected context paths](KV_CONTEXT_ACCESS.md)

## Matched exact-key rollouts

Hold the frozen 320-token decoder input, positions, first old
key, and recent keys fixed. For each recent query and head,
allow four or sixteen of the remaining 63 older keys. Recompute
the network along each intervention and preserve exact contextual
K/V. Compare native query–key score, raw token embedding dot
score, a predecessor-similarity heuristic, and age-stratified
random selection. Use the full-vocabulary next-token loss at
128 fixed positions and paired intervals over web hosts or
reports. The protected first-key-only branch is the reference.

Each native shortlist uses contextual states from its own
rollout and examines all 63 keys before selection. Keys can differ
across heads, positions, and layers. The experiment measures the
sparsity of the read and leaves cache requirements and efficiency
as separate quantities. An exact fixed-position fixture matched
both endpoints and verified key counts. Swapping the blocked
content with the first key held fixed had zero effect in the
fixture. The fully open held rollouts also reproduced prior
reference scores exactly.

## Four native keys retain most of the gain

Numbers are millinats per observed token. Loss gains compare with
the first-key-only reference, with paired 95% intervals. Retained
gain is the ratio of the four-key and full-access point estimates.

| Source | Full older content | Native four-key gain | Native four vs same-budget random | Full gain retained |
| --- | ---: | ---: | ---: | ---: |
| Held web | +45.11 [30.40, 67.30] | +42.87 [28.40, 64.93] | +68.81 [38.59, 112.10] | 95.0% |
| New Zealand | +67.02 [50.68, 86.32] | +65.14 [48.36, 84.49] | +64.92 [48.29, 82.51] | 97.2% |
| USDA | +50.66 [34.81, 68.05] | +48.22 [32.61, 65.10] | +46.60 [31.97, 62.25] | 95.2% |
| UK National Audit Office | +68.79 [51.63, 86.54] | +66.45 [49.27, 84.11] | +149.33 [59.83, 257.41] | 96.6% |

The native four-key rule passes the predeclared gain and random
comparisons on every source. It still falls short of full access
on web and UK reports. The New Zealand and USDA differences are
unresolved. Its centered candidate log-odds change aligns strongly
with the full correction, with pooled cosines of **0.958–0.963**.
Gains remain positive on tokens absent from the older prefix, at
15.13–30.91 millinats per token across the four sources.

Raw embedding similarity worsens predictions at both budgets.
Predecessor similarity at four keys improves New Zealand and UK
predictions, with unresolved web and USDA effects. Increasing
random coverage to sixteen keys worsens predictions on all four
panels. Contextual selection matters even though all arms read
the same kind of exact contextual value.
[Budget curves and repeat-stratified metrics](kv-context-content-keys.json)

![Old-context gain retained with four or sixteen native keys and paired losses for alternative four-key selectors](../demo/kv-context-content-keys.png)

## Attention mass and value direction

At a frozen query, adding a key shifts the scalar read by its
renormalized mass times its value difference from the current
read. Reaching a target requires the key's weighted signed margin
to cover the current deficit. Lean proves both identities and
constructs a bounded example where the lighter key is closer
to the full read. Attention mass alone cannot order actual read
error in general. [Lean proof](ContentKeyValue.lean) ·
[Axiom audit](ContentKeyValue.audit)

The same frozen-query assumptions let us compare pooled and
independent selection. Headwise maximizers capture at least as
much total mass as any selection shared across heads at the
same per-head budget. With two normalized heads that strongly
prefer different singleton keys, sharing provably loses mass.
These claims refer to local reads. The experiment measures how
they relate to final prediction after all decoder layers.
[Lean proof](SharedContentBudget.lean) · [Axiom audit](SharedContentBudget.audit)

## Matching the local read improves geometry first

At the same four-key budget, compare native attention-score
ranking with a one-step value projection and greedy selection
to reduce squared error to the local full head output. The full
read is computed from the current rollout's query and keys.
These are dense reference selectors. The greedy one-key
choice matched exhaustive evaluation on the fixture.

Greedy selection reduces mean immediate squared head-output
error by **15.7–17.0%** and raises pooled cosine with the full
candidate log-odds correction to **0.972–0.975**. It retains
slightly less attention mass than native ranking. The ordinary
loss gains over native four are **+0.30 [−0.54, 1.13]** on web,
**+0.89 [−0.47, 2.46]** on New Zealand, **+0.86 [−0.96, 2.63]**
on USDA, and **+0.95 [−0.35, 2.36]** on UK reports. All intervals
include zero. The one-step projected selector shows a loss on
USDA and unresolved differences on the other panels.
[Value reconstruction and held paired loss](kv-context-content-value.json)

## A four-key read and a four-key memory have different budgets

Count the union of old content positions selected by the heads,
with the first key excluded. Headwise top four uses **31.3–32.2**
distinct positions per query and **62.1–62.7** per layer across
the window. Sharing a four-key shortlist across all heads brings
the first count to **4**, with **37.7–40.8** positions visited
across the window as the shortlist changes.

| Four-key policy | Held web | New Zealand | USDA | UK NAO |
| --- | ---: | ---: | ---: | ---: |
| Native, independently per head | +42.87 | +65.14 | +48.22 | +66.45 |
| Pooled within groups of four heads | +41.64 | +62.71 | +47.05 | +64.72 |
| One changing shortlist across all heads | +39.89 | +58.45 | +44.50 | +61.75 |
| One shortlist fixed from the first recent query | +20.25 | +14.58 | +10.91 | +19.48 |

All values are millinats per token over first-key-only. The
changing all-head shortlist retains **87–90%** of the full gain and
improves on first-key-only on every source. It trails native
headwise allocation by 2.98–6.69 millinats, with all paired
intervals below zero. The fixed four-key shortlist retains
**22–45%** of the full gain and trails the changing shortlist
on every source. At sixteen keys, all-head sharing captures
**97–100%** of the full gain and its differences from native
headwise sixteen are unresolved on all four sources.

This identifies a small per-query read with a larger long-lived
set of possible keys. The current selector still needs the
original contextual key bank to compute its ranking.
[Shared, headwise, and fixed selection](kv-context-content-sharing.json)

![Distinct keys by layer, held gains under shared selection, and differences for value-aware alternatives](../demo/kv-context-content-geometry.png)

In the first panel, solid lines count distinct content keys per
query, and dotted lines count all content keys visited over the
window in that layer.

## Reproduction record

HiPerGator jobs 55179380, 55179381 and 55179560 run the matched
fixture, four panels, and grouped key-budget summary. Jobs
55179722 and 55179870 compare exact local value reconstruction.
Jobs 55179860 and 55179871 determine shared budgets and the true
union count. The headwise replay reproduces the original scores
exactly. Jobs 55179913 and 55180212 render the figures. Lean
4.23.0 checks the seven identities and inequalities with warnings
treated as errors and only standard axioms.

[Exact selection and exhaustive-value fixture](../../scripts/replay_inputs/kv_content_keys/fixture_value.py)

[Learned low-rank routing and independent NASA transfer](KV_ROUTING_RANK.md)
