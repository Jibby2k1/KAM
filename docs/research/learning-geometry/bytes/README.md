# Is the next byte part of a token we already started?

[Interactive lesson](../../../demo/bytes.html) · [Worked example and runnable tests](EXAMPLE.md) · [Model and tokenizer results](tokenizers.csv) · [Prefix forecasts](forecast.csv)

A tokenizer trained on whole passages may turn a short prefix into different tokens when more text arrives. A model asked to predict after the fragment `ca` could start a new token, finish `cat`, or finish another token that began earlier. We can score these possibilities using the same weights. On small models, explicitly considering unfinished tokens more than doubled next-byte accuracy across the three text sources in the dot-attention comparison. The largest gains came from cases where the full passage changed the prefix encoding.

![Next-byte accuracy and log loss for two segmentations](effect.svg)

## Which problem are we scoring?

1. **Complete text.** Given one byte of context, encode all 64 target bytes at once. Sum the surprises of the tokenizer's chosen tokens and divide by 64. This is the coding cost of that one sequence. It can depend on future bytes through the segmentation.
2. **Visible prefix.** Reveal the next bytes only up to a sampled position. Retokenize just those visible bytes, form a forecast over 256 possible next bytes, then score the actual next byte. A multi-byte token contributes probability to its first byte in a boundary-only forecast. At a fixed token history, this grouping removes exactly the remaining surprise of choosing the token given that first byte. [Lean derivation](Bucket.lean)

These questions have different conditioning and denominators. The results concern short text fragments. Neither measurement estimates factual reasoning or open-ended generation quality.

## How we formed the forecast

With a visible prefix $x$ of length $n$, consider each cut $j$ from 0 through $n$. Let $h_j$ be the deterministic encoding of the first $j$ bytes. A single fixed anchor byte precedes every history. A token $t$ can cover the next byte if its spelling starts with the remaining visible suffix $x[j:]$ and extends beyond that suffix. For each such pair assign

$$m(j,t)=P(h_j\mid\text{anchor})\,P(t\mid\text{anchor},h_j).$$

The vote goes to the byte at offset $n-j$ in $t$, indexed from zero. Sum masses per byte and normalize. The history probability is the product of the completed token probabilities without an end symbol. At $j=n$ every token qualifies. At smaller cuts the visible text ends inside the token.

**Why no double counting?** Every compatible stream of nonempty tokens has a unique token that covers the next byte. Two different crossing histories cannot both start the same stream. We keep just the tokenizer's preferred completed history per cut. Other segmentations of the completed bytes can have positive model probability. This restriction can omit entire possible answers. In the [example](EXAMPLE.md), 0.56 of 0.76 compatible probability mass is retained. The omitted 0.20 is the only mass predicting one of the bytes.

For retained fraction $\rho>0$, the complete forecast $P$ is a mixture of the retained and omitted forecasts, $Q$ and $R$.

$$P=\rho Q+(1-\rho)R,\quad |P(b)-Q(b)|\le 1-\rho.$$

A small omitted mass limits the absolute error in a byte's probability. It gives no finite upper bound on the extra log loss of the restricted reader even if that reader gives the target positive mass. [Proof of partition and bounds](Crossing.lean)

Phan and colleagues studied [tokenization bias](https://arxiv.org/abs/2406.16829) and [exact byte probabilities using covering encodings](https://arxiv.org/abs/2410.09303). We use a restricted mixture over canonical completed histories in a learned token process. We neither enforce full tokenizer validity of each extended sequence nor enumerate every possible completed token history. The contribution here is a controlled diagnostic of what changes in these small models. We make no novelty claim for byte marginalization or claim of exact full-text likelihood.

## Models, text and controls

We trained 36 models from scratch. We paired six initializations (7311–7316), two tokenization rules and three attention choices. Split separates ASCII whitespace runs. Join moves one final literal space into the following non-whitespace run when there is one. Both byte-pair vocabularies contain the 256 singleton bytes and 1,790 distinct learned merges. The different rules change the learned dictionary as well as its boundaries.

Each model has two decoder blocks, three heads per block, width 48 and 128 positions. D uses ordinary dot attention (261,246 parameters). T learns a temperature per head. P learns a centered hinge with the local temperature component projected out. T and P each have 261,252 parameters. All shared weights started equal by numerical ID within each seed. Merged token meanings can differ. Training used AdamW at 0.002 with 216 updates over the same 3,526,144 target bytes in 27,548 blocks of 128 bytes, from 3,243 Web hosts. Both halves of a window stayed together. Loss was summed over real tokens and divided by bytes. Dense batch shapes were matched. The active label totals were 1,651,797 for Split and 1,161,289 for Join.

All evaluation panels had been examined in previous studies. Evaluation used Web (1,536 windows, 384 hosts), Godot (500 windows, 138 publication days) and OpenTelemetry (416 windows, 108 days). We recovered 64 target bytes and a singleton anchor from every window. No complete 64-byte target duplicated another evaluation target or any contiguous 64-byte span of a training or calibration target. Shorter matches and related content remain possible. The separate calibration set comprised 2,610 Web windows from 644 other hosts. These numbers describe development experiments without a new publisher holdout.

The 156,928 target bytes yield 19,616 prefix probes per model. For source-local window $i$ and stratum $j=0,\dots,7$, the target offset is $8j+((i+3j)\bmod 8)$, starting at zero. Each reader uses the same frozen checkpoint at update 216. Source-level means average the scores over six starts. Predictions are never ensembled.

| Reader | What changes |
|---|---|
| N | Assume a boundary at the end of the visible input. Sum next-token probabilities by first byte. |
| M | Use every compatible cut with one completed history per cut, as derived above. |
| F | Use the same unfinished and boundary distributions but give the former a constant weight fitted on calibration by log loss. |
| C | Keep each cut's weight. Within an unfinished cut choose compatible tokens in proportion to training counts plus 0.5. |
| K | Keep only cuts whose completed history is an initial segment of the canonical encoding of the visible prefix. |

K is descriptive. F tests the value of varying the weight, and C tests the context-dependent choice among compatible tokens at a fixed cut. Both controls retain information from the model. Computing M generally requires evaluating more histories than N. [Work counts](work.csv)

## What improved?

![Canonical coding and first-byte prediction by tokenizer](cost.svg)

**Training intervention.** Joining spaces saved 0.176, 0.132 and 0.130 bit per byte respectively in full-window coding under D. For the boundary-only prefix forecast, savings were 0.054, 0.004 and 0.023 bit per probe. Only Web passed the prefix rule. Across both segmentations P's largest absolute mean difference against D or T was 0.000306 bit per byte. None met the required 0.002. The copy-gate effect also lacked a consistent cross-source result. [All 39 contrasts](tokenizer-contrasts.csv)

**Readout intervention.** M improved on N by 1.650–1.864 bits per probe, on F by 0.248–0.321 and on C by 0.080–0.146 across the 18 combinations of attention, tokenizer and source. All six starts favored M in each of the 54 comparisons. K cost an extra 0.043–0.081 bit compared with M. Changing how the existing forecasts were combined produced this gain with frozen weights. Dot, temperature and hinge all benefited. [All 54 contrasts](readout-contrasts.csv)

**Where it cost something.** After scoring, we checked whether the visible prefix encoding stayed exactly intact as an initial token sequence of the full passage. On stable prefixes, M cost 0.181–0.348 bit per probe. On unstable prefixes, it saved 2.905–3.474. The weighted contributions add to the overall gain. This label requires future text. It was never a reader input. [Breakdown](boundaries.csv)

Paired 95% percentile intervals use 30,000 draws of hosts or publication days after averaging starts. Each family uses its own Bonferroni adjustment. A directional result required its minimum gain, a positive adjusted lower limit, five or more favorable starts, and positive savings after omitting any single group. The tokenizer study required 0.01 bit for coding and first-byte prediction, 2 millibits for the change in copy benefit and 0.002 bit for attention comparisons. The readout study required 0.02 bit against N and 0.002 against F or C. These intervals condition on the six fits. They do not cover variation across new publishers or new training budgets.

## Reproduction and units

Run the [reference example](EXAMPLE.md) from this folder. For the formal statements, use Lean 4.23.0 with Mathlib v4.23.0 and run `lake env bash proof.sh` from a configured project using the script's path. All 44 statements were checked with warnings as errors and standard axioms only. The formal claims concern grouping and restricted probabilities. They do not certify trained models or experimental outputs.

The CSV files contain aggregate results. They support [numerical checks](check.py) with `python3 -B check.py`. The original source texts, per-example outputs and checkpoints are outside this release. A separate implementation checked both D segmentations at start 7311 on every probe, including all five predictions' scores. A second analysis reproduced all 93 decisions from saved outputs. This is a narrower audit than independently retraining the 36 models.

* In [tokenizers.csv](tokenizers.csv), bpb1, bpb64 and bpb measure complete-window coding after 1, 64 and 216 steps. Native, fixed and fit are prefix scores with no copy, 25% copy, and a calibrated two-rate copy rule. For probes from offset 16, each identical token at least five positions earlier votes for its successor's first byte. The anchor is excluded. Other probes stay native. Rates were fitted separately on pure whitespace and other tokens. Gains there are millibits per probe. Complete and prefix describe the fraction of exact eight-byte continuations and mean number of initial bytes correct from a 32-byte prefix, using greedy N.
* In [forecast.csv](forecast.csv), bits and saved are per probed byte. Accuracy is a fraction. Brier sums squared error across all 256 outcomes. The final distribution's order-two Rényi entropy in bits is the negative base-two log of the sum of its squared probabilities. It measures concentration. It does not tell us whether the answer was correct.

## A stronger local reference

We also asked how much these models learn beyond the last few bytes. Train a byte count table on the same 3,526,144 targets, resetting at each block and keeping the singleton as context. For each history, let $N$ be the total number of observed successors and $T$ the number of different successor bytes. Starting with a uniform forecast on 256 bytes, update from shorter to longer seen histories with interpolated Witten–Bell smoothing. The new probability for a byte with count $c$ is $(c+T p)/(N+T)$ where $p$ is the shorter-history forecast.

We selected the maximum length from 0 to 16 by log loss on the same 20,880 calibration probes. The selected length was five. A second reference used the longest seen context up to three bytes and added 0.01 per byte, selected from depths 0 to 3 and five smoothing constants. Both references were fixed before evaluating these comparisons. They use no evaluation counts to update the tables.

| Text | Joined dot M, bits | Witten–Bell, bits | Count savings, adjusted interval | Accuracy of M / counts |
|---|---:|---:|---:|---:|
| Web | 2.660 | 2.251 | 0.409 [0.347, 0.467] | 47.96% / 56.43% |
| Godot | 2.748 | 2.523 | 0.225 [0.101, 0.348] | 47.60% / 55.50% |
| OpenTelemetry | 2.813 | 2.536 | 0.277 [0.138, 0.409] | 46.92% / 55.74% |

The count study used a separate family of 18 paired contrasts, including accuracy and Brier score. Log loss was primary, with a required 0.02 bit improvement, six paired neural starts and the same group resampling and robustness checks. Both readers saw the same bytes. The count table has 619,834 observed context-successor pairs at depth five alone, plus shorter histories. Its resource budget differs from the neural model's 261,246 trainable parameters. The result establishes a strong reference on these sources at this training scale. It does not imply the same ordering for larger models, longer training or other sources. [Count scores](count-scores.csv) · [Paired results](count-contrasts.csv)
