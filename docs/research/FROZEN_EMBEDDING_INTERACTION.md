# Frozen replay of input correction and radial key energy

On the opened Federal Register and UK statutory-instrument panels, remove the input correction and radial key energy individually and together from trained input-correction models. Keep all other weights fixed. This is a secondary causal diagnostic of the trained computation. The separate trained tied, untied and matched-dot comparisons supply the predictive controls.

The trained models become more dependent on the input correction even as the advantage over separately trained tied models fades. In dot models, removing it costs 0.144–0.162 bits per byte at step 256 and 0.679–0.693 at step 2,048. At the final checkpoint, key energy helps the radial-trained models with the correction present on both sources. Once the correction is removed, the point estimates reverse and uncertainty includes zero. The difference in key-energy benefit clears the simultaneous interval on the Federal Register and is unresolved on the UK panel.

Positive values favor enabling the named component. The interaction compares the benefit of key energy with and without the correction. The simultaneous intervals cover both sources, both ages and all six contrasts using paired source groups and seeds.

## Federal Register

32 groups and 65,536 target bytes per seed.

| Contrast | Bits per byte | Simultaneous interval |
| --- | ---: | ---: |
| 2048/dot_correction_gain | +0.69337 | [+0.60291, +0.84056] |
| 2048/energy_by_correction_interaction | +0.11937 | [+0.04711, +0.19409] |
| 2048/energy_gain_with_correction | +0.09297 | [+0.06865, +0.13381] |
| 2048/energy_gain_without_correction | -0.02640 | [-0.11260, +0.02736] |
| 2048/radial_with_energy_correction_gain | +0.64020 | [+0.55282, +0.79071] |
| 2048/radial_without_energy_correction_gain | +0.52083 | [+0.44128, +0.60054] |
| 256/dot_correction_gain | +0.16236 | [+0.12585, +0.19494] |
| 256/energy_by_correction_interaction | -0.00106 | [-0.04441, +0.04413] |
| 256/energy_gain_with_correction | +0.02845 | [-0.00367, +0.09157] |
| 256/energy_gain_without_correction | +0.02951 | [-0.04121, +0.13299] |
| 256/radial_with_energy_correction_gain | +0.16840 | [+0.12970, +0.21269] |
| 256/radial_without_energy_correction_gain | +0.16945 | [+0.15681, +0.18339] |

## UK statutory instruments

32 groups and 65,527 target bytes per seed.

| Contrast | Bits per byte | Simultaneous interval |
| --- | ---: | ---: |
| 2048/dot_correction_gain | +0.67887 | [+0.56571, +0.84312] |
| 2048/energy_by_correction_interaction | +0.09169 | [-0.01200, +0.18320] |
| 2048/energy_gain_with_correction | +0.06345 | [+0.02852, +0.11932] |
| 2048/energy_gain_without_correction | -0.02824 | [-0.13456, +0.04564] |
| 2048/radial_with_energy_correction_gain | +0.59415 | [+0.48502, +0.75577] |
| 2048/radial_without_energy_correction_gain | +0.50246 | [+0.40917, +0.57701] |
| 256/dot_correction_gain | +0.14383 | [+0.10212, +0.18307] |
| 256/energy_by_correction_interaction | +0.00114 | [-0.04963, +0.05745] |
| 256/energy_gain_with_correction | +0.02611 | [-0.00493, +0.08121] |
| 256/energy_gain_without_correction | +0.02497 | [-0.04837, +0.12918] |
| 256/radial_with_energy_correction_gain | +0.15121 | [+0.10558, +0.20881] |
| 256/radial_without_energy_correction_gain | +0.15007 | [+0.13544, +0.16422] |

HPG replay 55024589 completed. All native final grouped losses matched the sealed fresh evaluation within the prespecified tolerance.
