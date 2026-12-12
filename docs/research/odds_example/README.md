# A visible signal that an additive reader cannot use

[Interactive reversal](https://www.raulv.dev/KAM/clue.html) · [Membership test rules](../MEMBERSHIP_PROTOCOL.md) · [Product test rules](../PRODUCT_CREDIT_PROTOCOL.md)

Imagine two readers looking at the same clue. One reader can change how much it trusts the clue. The other can also reverse the clue’s meaning depending on the context. Can that one change matter if both readers have the same number of fitted weights?

![Four pairs of hit rates before and after reversal, with fitted gains on four laws](signed-odds.png)

On a deliberately constructed example the second reader captures almost the whole available gain. Reverse the meaning of the clue, and a frozen reader pays a much larger penalty. The available information stays constant. This distinction motivates a separate experiment on text.

## Run the generated experiment locally

From this directory, install the three dependencies into an isolated Python environment and run the study.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py --out replay
```

The replay runs on CPU with no network, dataset or pretrained checkpoint after installation. It fits all three seed pairs, evaluates all 32 states on four probability laws, checks two implementations and writes `replay/report.json` and `replay/signed-odds.png`. The reference run used Python 3.11, PyTorch 2.10.0, NumPy 2.4.6 and Matplotlib 3.11.2. Small floating-point differences are expected. The checks compare the risks to numerical tolerances.

## How the clue enters the model

The binary variable $H$ says whether the next token falls within a known set of remembered tokens. Give the stock copier log odds $Z$ in $\{-2,-1,1,2\}$ and the native decoder log odds $N=Z+0.75W$, where $W$ is an independent fair sign. The pair $N,Z$ reveals the clue $W$. The true chance of a hit is

$$
\Pr(H=1\mid Z,W)=\sigma\big(Z+1.3\,\operatorname{sign}(Z) W\big).
$$

The two models use the same calibrated spline of $Z$ and five additional distribution features. An independent four-valued variable $U$ controls probability shapes, giving $4\times2\times4=32$ prefix states. Only one column differs.

| Model | Column | What the head can learn |
|---|---|---|
| Additive | $N$ | One common slope for the clue |
| Signed product | $\operatorname{sign}(Z)(N-Z)$ | Opposite slopes on either side of even odds |

Each regression has 14 fitted coefficients including the intercept. The product is hand-designed for this law. Equal coefficient counts leave that advantage intact.

### Why the additive model is stuck

Fix $|Z|$ and $U$. In the two rows for positive and negative $Z$, the hit probabilities for the two values of $W$ are $(a,b)$ and $(1-a,1-b)$. Set $r=(a+b)/2$. Binary cross entropy with true probability $p$ and predicted log odds $t$ equals $\log(1+e^t)-pt$.

For the four additive predictions $A+c,A-c,B+c,B-c$, replace the probabilities by their row averages $r,r,1-r,1-r$. The change in the sum of losses is proportional to

$$
(a-b)c + (b-a)c=0.
$$

Thus the best additive predictor cannot beat the row averages, even if its row intercepts are free. Using $\operatorname{sign}(Z) W$ instead allows opposite slopes in the two rows and attains the true log odds for this law. Equal weights on each sign within each magnitude are essential for exact cancellation. The replay also verifies the residual clipping bound is inactive on the generated additive rows.

### What the numbers measure

The information column is the exact entropy reduction $I(H;W\mid Z)$ under each specified law. The gain column subtracts the **fitted** product risk from the fitted additive risk. Both are in millinats per prediction. We average the fitted gains over three seeds.

| Evaluation law | Information | Fitted gain |
|---|---:|---:|
| Original probabilities | 112.486 | +112.511 |
| Changed proportions of the four odds | 130.528 | +130.555 |
| Clue loses its effect | 0.000 | −113.990 |
| Clue reverses its effect | 112.486 | −392.038 |

The fitted gain can exceed the information by a small amount because the fitted additive model incurs excess loss relative to the optimum that ignores the bit. On the original law, the product improves on that optimum by 112.422 millinats. Averaging the original and reversed laws makes the bit useless. Any frozen predictor saving $g$ against the row-average optimum on the original law must therefore lose at least $g$ against it after reversal.

See the [four-context proof and its limits](../SIGNED_ODDS.md) for the formal statement.

## Reproduction map

- [Generated source and exact risks](calibration_source.py) use 32,768 independent fit labels and 8,192 independent calibration labels per seed. The test sums over the full probability space and samples no test labels.
- [Original calibration heads](membership.py) and [signed variants](products.py) use the same [Newton solver](solver.py) with ridge regularization. A second implementation checks 24 paired risks, spanning two arms, four sources and three seeds.
- [Token distributions](token_law.py) keep the within-memory and outside-memory conditional distributions fixed. The new binary probability is their mixture weight. Changing it changes expected token loss by exactly the binary loss difference.
- [Distribution tests](test_distributions.py) cover all 1,538 support and outcome combinations through vocabulary size seven, including empty and complete support. They also perturb present and future token IDs at 3,968 prediction positions to check the hash control.
- [Streaming test](test_stream.py) exercises grouped aggregation on 1,712 generated targets in uneven batches and resamples whole groups. These mock observations are kept separate from the reported text results.

## What the text comparison checks

The natural comparison fits a new residual on previously opened text, keeping all token conditionals fixed. The sharper test keeps $N$ and adds the product as a fifteenth coefficient. It compares against an additive head, a matched pseudo-random partition of visible prefixes, a matched spline and a sign flip at inference. A separately fitted opposite sign can be absorbed by an opposite coefficient, so that refit serves as a numerical check.

### The transfer result

![The fitted geometry head versus odds-only controls with calibration curves](membership.png)

The useful change on text was predicting how much probability to put in memory from the distribution’s shape. Fit the residual on 128 web hosts, select its multiplier on 64 separate hosts and use the remaining 64 only as a diagnostic. The signs and scope of the effects matter. The [membership study](../MEMBERSHIP_RESULTS.json) improved binary log loss and Brier score on both publishers. Its 10-bin calibration error on APNIC was 0.01490, slightly higher than the odds-only spline’s 0.01305.

| Opened text | Tokens per seed | Original combined perplexity | Additive geometry | Signed substitution | Both features |
|---|---:|---:|---:|---:|---:|
| Web diagnostic | 53,999 | 26.0589 | 25.4901 | 25.4907 | 25.4906 |
| APNIC | 68,510 | 27.4725 | 26.8268 | 26.8280 | 26.8278 |
| DataCite | 36,896 | 26.6419 | 25.7398 | 25.7419 | 25.7413 |

The additive forecast gained 23.782 and 34.445 millinats per token over the original combined reader on APNIC and DataCite. It passed all 18 comparisons across the two publishers. The term “additive” refers to a linear combination of descriptors in the logit. Those descriptors include nonlinear functions of the prefix, including entropy.

![Paired comparisons of replacing or adding the signed odds feature on three opened panels](product-credit.png)

Neither signed variant met the [product study](../PRODUCT_CREDIT_RESULTS.json) advance rule. In millinats per total token, the signed substitution relative to additive gave −0.043 [−0.074, −0.013] on APNIC and −0.083 [−0.207, +0.013] on DataCite. Keeping both features gave −0.035 [−0.067, −0.004] and −0.058 [−0.133, +0.012]. On each publisher every seed had to gain 1 millinat over each fitted control and the sign-flipped replay, plus 5 over the original combined reader. Every lower 95% endpoint also had to exceed zero. Intervals resample publication dates 4,000 times while holding seed triples together. They cover variation over those dates.

The split by original odds helps explain the result. On APNIC the signed substitution gained 0.038 millinats per total token on positive-odds prefixes and lost 0.081 on negative-odds prefixes. On DataCite the corresponding contributions were +0.111 and −0.194. The smaller low-odds group outweighed the larger high-odds group. The numerical controls were stable. No evaluated residual reached the clipping threshold, and refitting with the opposite product sign changed forecasts by less than 1e−14 log-odds units.

This result bounds the value of one chosen interaction for these fitted readers. The exact cancellation in the generated problem depends on a frequency and label symmetry that real text need not satisfy. The same information-theoretic distinction remains useful when planning a new intervention.

### Check the published aggregates

From this directory, pass the two published JSON files to the replay.

```sh
.venv/bin/python replay.py --out replay --membership ../MEMBERSHIP_RESULTS.json --credit ../PRODUCT_CREDIT_RESULTS.json
```

The [aggregate audit](check_aggregates.py) checks likelihood accounting, calibration bins, seed margins and interval decision rules. It also checks that clipped references agree across experiments and redraws both text figures. Recomputing predictions from the original runs requires the input tapes and checkpoints. The CPU package fully regenerates the constructed experiment and provides the calibration algorithms and scoring checks for text. It cannot independently establish transfer to a new publisher or improvement in the underlying decoder.
