# Blocks 9–12 carry part of the WikiSQL evidence effect

On a third source-disjoint panel of **48 WikiSQL table families**, cutting direct evidence reads in blocks **9–12** leaves **20 of 144** correct fact swaps, compared with **101** after a matched rotated cut. Keeping the readings in those four blocks recovers **56 of 144**, against **6** for rotated add-back. The margin effects are positive in all three fixed Llama fits and clear both registered simultaneous bounds. Keeping the broader eight-block band recovers **70 of 144**, and stock full Flash recovers **105**. [Frozen confirmation](../../scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation/CONFIRMATION_PROTOCOL.md) · [Exact aggregate](../../scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation/held-half-confirmation.safe.json)

## Compare the four-block and eight-block bands on the same tables

| Read policy | Blocks 9–12 | Blocks 9–16 |
| --- | ---: | ---: |
| Band cut | 20/144 | 10/144 |
| Rotated cut | 101/144 | 104/144 |
| Band retained | 56/144 | 70/144 |
| Rotated add-back | 6/144 | 6/144 |

| Gold-oriented margin contrast | Blocks 9–12 | Blocks 9–16 |
| --- | ---: | ---: |
| Rotated cut minus band cut | +1.670 [1.407, 1.933] logits | +1.746 [1.469, 2.023] logits |
| Band retained minus rotated add-back | +0.985 [0.722, 1.248] logits | +1.567 [1.289, 1.844] logits |

Strict fact following requires correct answers in both factual worlds and both option orders. The 144 opportunities are 48 families through three fixed fits. Intervals adjust for the two registered primary comparisons within each band and resample complete families, keeping both worlds, both orders, and all three fits together. The all-layer cut also passes its gate, scoring **8/144** against **105/144** for rotation. Its matched margin loss is **1.807 [1.536, 2.078] logits**.

## How much does the smaller band recover?

The smaller band’s retained reader gets **14 fewer** strict swaps than the broader band. The paired gap is **−9.72 [−18.06, −2.78] percentage points** and **−0.546 [−0.665, −0.432] logits**. It recovers 48 more correct swaps than the all-layer cut while trailing stock by **34.03 [22.22, 45.83] percentage points**. The broader band also misses both near-stock bounds. A large loss when cutting the four-block band coexists with incomplete recovery when only it remains. The test localizes part of the full Flash reader’s direct influence. Head-level cooperation and the fact content of the local write require separate interventions. [Mechanistic distinction and donor experiment](WIKISQL_LAYER_BAND_IDENTIFICATION.md)

![Matched cut and retention effects and strict fact-swap counts on the independent cohort.](../demo/media/wikisql-held-half-confirmation.png)

[Vector figure](../demo/media/wikisql-held-half-confirmation.pdf) · [Figure reproduction](../../scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation/plot_half_confirmation.py)

HPG GPU canary `54099440`, worker array `54099441` and owner grader `54102680` all completed without new Bala GPU reservations. All twelve worker page hashes were checked before loading the separate owner answer orientation. Stock, all-layer removal, the parent band and the nominated half passed in that order. The original hooked/unhooked stock words, same-value replay and registered intervention schedule authenticated. The other half was outside the frozen confirmation. [Custody and replay](../../scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation/README.md)
