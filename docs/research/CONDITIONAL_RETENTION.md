# Preserving conditional predictions while training the decoder

Extra supervision for KAM's standalone decoder improved prediction with memory off and hurt the combined system on independent EIA prose. The earlier head swap recovered about half of that loss. We tested whether the remainder could be reduced by preserving the teacher's token probabilities within the two classes defined by the memory's copy support. [Earlier EIA experiment](NATIVE_CREDIT_TRAINING.md#independent-eia-result)

## What the loss preserves

The combined predictor answers two questions. Is the next token in the set the memory can copy? Given either answer, which token is it? The joint prediction is the probability of the class multiplied by the probability of the token given that class. Taking the log of the old-to-new probability ratio makes the two changes additive. Summing with the teacher's probabilities gives the class-mass KL plus the teacher-weighted sum of conditional KLs.

For example, let the teacher put 60% mass on copyable tokens and split that mass 3:1 between two tokens. A student that puts 40% mass in the class while keeping both within-class allocations pays about 0.0811 nats of full KL and zero conditional KL. If it also changes the copyable split to 1:1, it pays another 0.0785 nats of conditional KL. The conditional loss lets the student change how much it trusts memory while preserving the teacher's relative probabilities within each class. [Lean chain rule for positive distributions](ConditionalRetentionKL.lean) · [Compiler and axiom audit](conditional-retention-lean.txt)

## Matched development comparison

Five training arms shared each seed's initialization, optimizer state, ordered target stream, tokenizer and frozen-teacher forward. Uniform native credit was the shared starting objective for the three retention arms. The penalty weights were matched by initial gradient size, selected on opened development, and confirmed after 512 updates and 1,048,576 target bytes per cell. All 15 final GPU tasks finished. The endpoint comparison uses 220,621 development targets per seed from 256 hosts. The smaller recurring monitor has 3,783 targets and 32 hosts at updates 0, 64, 128 and 256.

![Early development learning curves for memory-on and memory-off gain. The shaded regions span the three seed values.](../demo/conditional-retention-trajectory.png)

On the full development panel, conditional KL improved over ordinary training by 2.426 [2.189, 2.659] millinats per target with memory on and 5.507 [5.174, 5.840] with memory off. Full KL improved by 2.263 and 5.632. Membership-only KL improved by 0.496 and 4.569. All three retention arms passed the frozen development gate. The learning-curve panel and the final panel use separate denominators.

## Independent Richmond Fed transfer

The publisher panel was qualified without model predictions. Its 35,666 targets came from 26 articles on 26 publication dates. The overlap audit screened 175,169 historical windows across 32 roles. The same three seeds scored every arm. Intervals resample publication dates as paired blocks. A second analysis resamples 20 article families.

| Training objective | Memory-on perplexity | Memory-off perplexity | Memory-on gain | Memory-off gain |
| --- | ---: | ---: | ---: | ---: |
| Ordinary joint training | 26.5499 | 38.7645 | Reference | Reference |
| Uniform native credit | 26.6024 | 38.6985 | −1.975 [−2.436, −1.509] | +1.706 [0.994, 2.443] |
| Full KL | 26.5060 | 38.5569 | +1.655 [1.108, 2.208] | +5.372 [4.311, 6.502] |
| Conditional KL | 26.4952 | 38.5451 | +2.060 [1.484, 2.636] | +5.677 [4.571, 6.839] |
| Membership KL | 26.5744 | 38.6595 | −0.922 [−1.298, −0.554] | +2.714 [1.986, 3.480] |

Gains are millinats per target over ordinary training. The prespecified conditional arm passes the held memory-off improvement and memory-on noninferiority rules. The family-block intervals are [1.532, 2.829] with memory on and [4.305, 7.571] with memory off. One of the three memory-on seeds is effectively flat at −0.021. Conditional gains over full KL are small, and one of the three seeds favors full KL in each mode.

![Full and conditional KL improve average memory-on and memory-off loss. The conditional arm's memory-off loss increases when the target is absent from memory.](../demo/richmond-retention.png)

With the same frozen ordinary support head attached to both decoders, conditional retention still improves memory-on loss by 2.186 [1.577, 2.795] millinats per target over the ordinary decoder. The measured improvement therefore survives fixing the support head. The standalone gain is concentrated on the 25,087 copy-hit targets, where it is +9.607 [8.467, 10.780]. On the 10,579 copy misses, the standalone change is −3.641 [−5.051, −2.211], while the combined prediction improves by +2.297 [0.958, 3.670]. The conditional token component on those misses improves by +5.560 [4.114, 7.068]. This documents a mechanism and a remaining limitation in one KAM configuration and one held publisher.

### Which part of the standalone prediction lost ground?

On a copy miss, the copy branch supplies zero probability to every token outside its support. The combined predictor multiplies the native probabilities by one common factor on that set. Conditioning on the set divides by its total mass and cancels the factor. Thus the memory-on and memory-off predictors share the same conditional token probabilities on misses. Any difference in their log loss on misses comes from the probability assigned to the set itself.

The opened Richmond breakdown attributes the standalone regression to the probability assigned to the entire copy-miss class. That term loses **9.200 [8.722, 9.665]** millinats per target, offset by an improvement of **5.560 [4.114, 7.068]** in selecting the token within the class. The mass term worsens in every seed. We compute its interval from the paired per-date differences. The algebra is checked in Lean, and an explicit CPU reconstruction over 283 archived misses per seed matches the two conditional losses to 1.8e-15. The production scorer reproduces that conditional loss within 1.4e-6 nats per target. [Paired mass and conditional breakdown](CONDITIONAL_RETENTION_RESULTS.json) · [Exact complement identities](ConditionalRetentionKL.lean)

The three non-Bala GPU arrays were 55243607 for training, 55244351 for the held scores, and 55244377 for the archived head crossover. The initial scorer stopped on floating-point reduction differences around 2e-12. The successful audit checks exact native and conditional invariance per target before GPU accumulation and uses a 2e-10 bound for aggregated differences. No checkpoint, target, metric or decision rule changed.

[Development and held aggregate results with checkpoint hashes](CONDITIONAL_RETENTION_RESULTS.json) · [Richmond Fed Regional Matters archive](https://www.richmondfed.org/region_communities/regional_data_analysis/regional_matters/archive)
