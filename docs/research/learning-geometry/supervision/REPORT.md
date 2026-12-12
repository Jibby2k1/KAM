# Balanced supervision shrank token preferences without teaching the rule

[Frozen design](PROTOCOL.md) · [Paired contrasts](paired.csv) · [Background on the edits](../binding/README.md)

![Both queries lose ordinary prediction quality under direct and nearby supervision.](effects.svg)

Both bare decoders failed the registered acquisition test in both seeds. Each got **zero complete quartets** among 8,192 directly supervised training examples per seed, 811 Web examples and 1,626 JOSS examples. The failure was already visible on the examples used for fitting. These are constructed sign tests on opened panels. Only ordinary next-token loss measures prediction of observed text.

| Web, two-seed average | Dot | Norm-restored SiLU |
|---|---:|---:|
| Ordinary training, nats/token | 3.7689 | 3.7733 |
| Nearby sham supervision | 4.3130 | 4.3190 |
| Direct supervision | 4.3116 | 4.3195 |
| Direct cost over ordinary, 95% host interval | +0.5427 [0.5346, 0.5508] | +0.5463 [0.5382, 0.5543] |
| Direct raw interaction D | +0.000009 | −0.000034 |
| Direct sham-corrected E | +0.000002 | −0.000124 |
| Direct E minus ordinary E | −0.000023 | −0.000074 |
| Direct E minus sham-trained E | +0.000046 | −0.000020 |

The direct and sham loss rankings switched across seeds. Both E contrasts include zero in their paired host intervals for both queries. JOSS costs were +0.5277 and +0.5344 nats/token. The intervals resample whole hosts or papers 4,000 times with the two seeds fixed. They do not measure uncertainty over new seeds. See [paired effects](paired.csv) and [figure](effects.svg).

## Why the auxiliary score can mislead

For logit gap z and constructed sign s, the binary loss equals log(2 cosh(z/2)) − sz/2. The four-view mean of sz equals D. In a post hoc [exact decomposition](decomposition.csv), Web pair loss fell by 0.484816 and 0.491636 nats against ordinary training. Smaller absolute gaps accounted for 0.484817 and 0.491638. The interaction contribution was slightly negative in each. Even after subtracting each quartet's common preference, both direct models completed zero Web quartets. This subtraction uses all four views and is diagnostic only.

## Scope and controls

Each 631,038-parameter model saw the same 2,097,152 ordinary predictions over 512 updates. T added the mean signed logistic loss over 16 balanced quartets per update. S forced the reversal on a nearby exchange two positions earlier, with identical weights, exposure and signs. The exchanges can also change incidental cues. N used ordinary training alone. No added addresses or external vote entered these models. The ordinary control matches native targets and steps. The two additional objectives each consume 32,768 pairwise decisions per seed, with extra computation. Separately, in one CPU seed, both decoders learned a fixed-position, fixed-symbol XOR on fresh random fillers, from 0/64 to 64/64 by step 64 with pair-only training. This demonstrates learning under scaffolding. Positions, vocabulary, repetition and objective all changed together. The study cannot isolate which constraint prevented acquisition or rule out other training regimes.

The first eligible prefix and salted alternate yielded 9,066/16,384 fit windows, 1,436 nonspace. Each seed saw a different permutation truncated to 8,192. Web covered 811/1,536 windows from 362/384 hosts and JOSS 1,626/2,567 from 227/227 papers. Nonspace counts were 154 and 246, with zero direct completions. Web nonspace E averaged +0.000041 and +0.000019. The response falls far short of the registered 0.01 improvement and 5% complete criteria.

[Estimates](estimates.csv) include both recency slices, individual views, single-view sign fraction, strict completion, centered completion, mean absolute common preference, pair loss and ordinary loss. Fit groups are window indices. Evaluation groups are hosts or papers. Arm 0 is initialization. D uses +−−+ over original, value, cue and joint swaps. H replaces cue swaps with nearby swaps. E equals D minus H. [Training](training.csv) compares the first and last 32 updates. No follow-up fit or architecture ranking.

## Checks after the pilot

[An oracle decision boundary](../preference/README.md) rarely recovered even one complete quartet. A [second control seed](../factors/REPORT.md) needed more than 64 updates on the simplified task, so the control criterion at both checkpoints failed.
