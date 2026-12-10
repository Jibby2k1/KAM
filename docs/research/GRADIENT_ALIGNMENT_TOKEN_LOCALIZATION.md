# Where the first-update alignment gain comes from

The gradient-alignment pilot uses 48 calibration hosts and 48 different audit hosts within the fit partition. An exact scan finds no audit window sharing a normalized 64-byte span with the calibration windows. The learned span's high overall audit gradient coverage is concentrated in frequent tokens under this word-boundary tokenizer.

The top 16 token IDs by fit-target frequency account for 46.9% of target occurrences. The standalone ASCII space token accounts for 33.6%. When the 16 rows are removed from the gradient, 22.17% of squared input gradient and 7.81% of squared output gradient remain. Restricting and reorthonormalizing the original aligned span captures 4.99% and 5.83% of those respective tails. The frequency-shuffled controls capture 2.59% and 1.93% on the same tails. Thus the whole-table energy statistic substantially overstates the coverage outside the frequent rows.

The path intervention independently replays the trained one-step model for each seed and removes rows from the input and output corrections at evaluation. The shared table, directions and other model weights remain frozen.

| Frozen first-step correction | Audit loss increase vs. native | Simultaneous interval |
| --- | ---: | ---: |
| Keep the 16 frequent rows | +0.00011 | [+0.00009, +0.00013] |
| Keep the other rows | +0.01104 | [+0.01048, +0.01166] |
| Remove every correction row | +0.01115 | [+0.01059, +0.01176] |

All losses are bits per raw byte. On this fit-only audit and at this checkpoint, almost all measured dependence on the learned correction is carried by those 16 token rows. This is a frozen removal diagnostic. Training a model restricted to the same rows remains an independent experiment.

The one-token replay separates the standalone space row from every other row. With only the space correction retained on both sides, loss increases by 0.000102 [0.000030, 0.000188] bits per byte relative to native. Keeping all nonspace rows instead raises loss by 0.011044 [0.010474, 0.011687]. Removing all correction rows raises it by 0.011147. These are secondary, paired interventions on the same trained first-update models, with intervals simultaneous over the three rows of this one-token comparison. The space row alone retains about 99% of the correction benefit measured by complete removal on the fit-only audit. Its role over longer training is a separate question.

Separating the input and output contributions of that space row shows the output correction dominates the first-update effect. Removing only the output space row costs 0.010871 [0.010292, 0.011530] bits per byte. Removing only the input space row costs 0.000172 [0.000143, 0.000202]. Removing both costs 0.011044. The intervention keeps all other rows and weights fixed.

[How much a constant space logit explains](GRADIENT_ALIGNED_SPACE_BIAS.md)
