# When does learning on one source help another?

At 2,048 updates, a small vocabulary-layer step on correctly paired text saved about twice as much loss on new windows from the same source as a step with shuffled targets. Across sources the ordering reversed on average for both dot and radial models. This exploratory result held across nine paired starts. Giving each donor gradient equal weight beat simple pooling only on Reuters with raw gradients. Neither balancing rule passed the transfer test.

![Transfer by training checkpoint and source pair](map.png)

## Follow one update

At the last checkpoint, a dot decoder step toward Reuters examples saved 4.659 millinats per target on other Reuters windows. That same step saved 0.228 on XSum and cost 0.087 on arXiv. Reversing the roles of Reuters and arXiv saved 0.086 on Reuters. The two measurements use different donor and evaluation samples and normalize the donor directions separately. They need not be symmetric.

At initialization, all 20 cross-source pairs had positive mean savings in each architecture. At the last checkpoint, 16 did for dot and 15 for radial. The same-source advantage grew as training proceeded, with a particularly large change by step 32. There was already a same-source advantage at initialization, so part of this separation precedes parameter learning.

## What happened when we broke the token pairing?

We paired the hidden states from each donor window with the next window’s targets at the same positions. Every target token still appeared exactly as often. The gradient changed, and we again normalized it to length 0.01. Evaluation always used correct pairings. The table compares actual decreases in loss on separate windows at update 2,048. Positive differences favor correct pairing.

| Decoder | Evaluation | Correct | Cyclic shift | Difference and exploratory interval |
|---|---|---:|---:|---:|
| Dot | Same source | 2.331 | 1.155 | +1.176 [1.025, 1.330] |
| Dot | Other sources | 0.186 | 0.296 | −0.110 [−0.158, −0.061] |
| Radial | Same source | 2.323 | 1.144 | +1.179 [1.029, 1.332] |
| Radial | Other sources | 0.170 | 0.288 | −0.118 [−0.166, −0.069] |

The reversal appeared in all nine starts for both models. It also survived [dropping each source](deletion.csv) from both axes. The [exploratory intervals](sham.csv) resample starts and target blocks, preserving the shared evaluation windows across donors. They adjust for six contrasts chosen after inspecting the maps. They condition on the donor examples, these five sources and one cyclic shift.

One explanation is that matching tokens to context adds a source-specific component to the gradient. Another is that the shift changes how errors and hidden states combine, including the gradient norm before normalization. This study does not distinguish them. A single temporary step gives no evidence that training on shuffled text would improve a language model.

## Decision on balancing

When Reuters was held out, giving each donor direction equal weight improved over pooling by 0.0130 millinats for dot and 0.0113 for radial. The other four comparisons with raw gradients were unresolved. With Adam second-moment scaling none of the ten balancing comparisons passed. Scaling itself reduced the pooled step’s saving on Reuters and reviews in both architectures. We cannot infer an optimizer ranking or a radial advantage from this probe.

## What moved?

A training example can suggest changing which tokens the decoder prefers even when attention stays fixed. We isolate that effect at the final vocabulary matrix and bias. We freeze the rest of the network, make a temporary update, evaluate new windows, and discard the change. We never feed a probe update back into training.

At each checkpoint the first 128 windows from each panel supply update directions. The last 256 supply evaluation positions. Each window contributes the same eight positions. Each donor therefore supplies 1,024 targets and each evaluation panel 2,048. The five panels were opened in earlier studies. The probes compare ordinary next-token loss without readout corrections or temperature fitting. They use the earlier C decoders, which received an auxiliary count-based objective for their first 1,024 training updates. At 2,048 updates each had seen 9,830,400 target presentations over two passes.

The raw step follows the negative gradient of the donor's mean loss. The scaled step divides each coordinate by the square root of its bias-corrected AdamW second moment plus epsilon, then normalizes. At initialization it uses the raw direction. Every step has Euclidean length 0.01 across the combined weight and bias entries. We do not apply momentum or weight decay to the probe. This is a comparison of directions, not a comparison of complete optimizers.

For cross-source pooling, take 32 windows from each of the other four panels. The pooled direction averages the four gradients. The balanced direction first normalizes each gradient to length one. Both use exactly the same windows and normalize the final update to the same length. When using Adam scaling we apply that diagonal transformation before normalizing any direction.

## Check the geometry against actual predictions

For an evaluation target, let $d$ be the change in its vocabulary logits, $p$ the probability distribution before the step and $q$ the distribution after it. The exact log loss saved in nats is

$$
d_y-\sum_i p_i d_i - D_{\mathrm{KL}}(p\Vert q).
$$

The first two terms are the downhill slope times step length. The divergence charges for the size of the distribution change. It cannot be negative. We compute actual savings from the changed logits in both directions. The [worked example and Lean proof](proof.md) show why even a correctly oriented step can be too large.

To split the slope, condition on the group containing the true token. The expected shift inside that group minus the overall expected shift is the group contribution. The true shift minus the group expectation is the within-group contribution. Their sum recovers the slope. The rare group contains 208 vocabulary entries with fewer than ten training targets. Reuters and reviews have no rare targets in these sampled positions. Their group term can still measure changes in the predicted probability of a common token. The two plotted contributions are derivatives, not finite-step savings.

The shuffled control rotates targets by one window within a source at the same positions. It preserves the target histogram and breaks the original pairing. The control has its own matched-length gradient. A difference from it does not isolate attention or prove context dependence by itself.

## Scope and uncertainty

Only the five final-step contrasts per target and architecture were decision tests. For each paired contrast, 180,000 draws resample the nine starts and eight blocks of 32 evaluation windows. The two-sided percentile intervals adjust for all 50 comparisons by Bonferroni. A win needs a positive lower bound and at least eight favorable starts. Reverse both conditions for a loss. The donor examples are fixed. The earlier checkpoints and individual source pairs describe these samples. They do not establish transfer to new domains or cumulative training gains.

The initial submission stopped before scoring because it loaded the wrong mask table. After switching to the previously used two-column mask, we checked all source masks against their archives and compared sampled states and targets before resubmitting. The [design](PLAN.md) remained unchanged. Exact reproduction requires the private input archives.

[Baseline loss and perplexity](baseline.csv) · [All directions and derivative terms](effects.csv) · [Averages](summary.csv) · [Adjusted intervals](tests.csv) · [Independent checks](independent.log)

## Paired savings at 2,048 updates

Millinats per target. Positive values favor the first method. Brackets give adjusted intervals.

| Model | Target | Balanced vs pooled, raw | Balanced vs pooled, scaled | Scaled vs raw, pooled | Scaled vs raw, balanced | Pooled raw vs no step |
|---|---|---:|---:|---:|---:|---:|
| dot | Reuters | 0.0130 [0.0078, 0.0174] | 0.0018 [-0.0174, 0.0221] | -0.4712 [-0.6138, -0.3420] | -0.4824 [-0.6255, -0.3499] | 0.4712 [0.3420, 0.6139] |
| dot | Reviews | 0.0056 [-0.0013, 0.0119] | -0.0100 [-0.0357, 0.0164] | -0.1858 [-0.3588, -0.0597] | -0.2015 [-0.3663, -0.0838] | 0.1858 [0.0596, 0.3588] |
| dot | XSum | -0.0037 [-0.0191, 0.0087] | -0.0108 [-0.0919, 0.0621] | 0.0283 [-0.1816, 0.2529] | 0.0212 [-0.1191, 0.1732] | 0.0823 [-0.0506, 0.2335] |
| dot | arXiv | 0.0025 [-0.0044, 0.0095] | 0.0344 [-0.0435, 0.1114] | -0.0946 [-0.4384, 0.2273] | -0.0627 [-0.3536, 0.2396] | 0.0946 [-0.2273, 0.4384] |
| dot | C4 | 0.0009 [-0.0082, 0.0147] | -0.0484 [-0.1961, 0.0411] | -0.0688 [-0.2781, 0.2054] | -0.1181 [-0.2472, 0.0101] | 0.2358 [0.0505, 0.4605] |
| radial | Reuters | 0.0113 [0.0058, 0.0156] | 0.0027 [-0.0176, 0.0244] | -0.4319 [-0.5696, -0.2912] | -0.4405 [-0.5787, -0.2896] | 0.4320 [0.2912, 0.5697] |
| radial | Reviews | 0.0051 [-0.0021, 0.0122] | -0.0096 [-0.0376, 0.0182] | -0.1723 [-0.3451, -0.0399] | -0.1871 [-0.3508, -0.0618] | 0.1723 [0.0397, 0.3452] |
| radial | XSum | -0.0032 [-0.0194, 0.0105] | -0.0166 [-0.0933, 0.0565] | 0.0470 [-0.1668, 0.2608] | 0.0336 [-0.1062, 0.1778] | 0.0690 [-0.0617, 0.2276] |
| radial | arXiv | 0.0030 [-0.0037, 0.0092] | 0.0329 [-0.0450, 0.1095] | -0.0948 [-0.4302, 0.2176] | -0.0649 [-0.3539, 0.2279] | 0.0948 [-0.2176, 0.4303] |
| radial | C4 | 0.0018 [-0.0070, 0.0158] | -0.0556 [-0.2076, 0.0340] | -0.0461 [-0.2560, 0.2341] | -0.1034 [-0.2275, 0.0261] | 0.2095 [0.0272, 0.4286] |
