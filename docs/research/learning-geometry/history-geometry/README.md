# How much of repetition can the decoder learn?

[Independent replication on 114 additional Reuters stories](wire.md)

[Try the geometric example](https://www.raulv.dev/KAM/results.html#history-geometry) · [Derivation and 17 Lean theorems](proof.md) · [Earlier group calibration study](../group-odds/README.md)

## One prediction, two questions

Suppose the next token is “blue” and it already occurred earlier. A model must assign enough probability to the group of familiar tokens, then choose “blue” among those tokens. If those two probabilities are 0.4 and 0.25, the model gives “blue” 0.10. Increasing the group probability to 0.5 helps only if the share assigned to “blue” stays above 0.20.

This split gives a way to test what an edit really does. Adding a fixed amount to every new token’s logit changes the odds of a repeat while preserving all ratios inside each group. An edit to a hidden state can also change those ratios. A third possibility is to let the model learn how often to repeat while it learns which token comes next.

## What information matters?

We start from the original decoder with global temperature calibration. A logistic predictor uses its new-token log odds, position, observed history and training counts to estimate the probability of a new ID. We keep the decoder's preferences within each group. Removing a feature group and refitting measures how much the other features can compensate for its absence.

![Removal and attribution of visible history features](visible.png)

Across six combinations of attention and training, removing observed history cost at least 36.21 millinats per prediction. Removing just the current ID’s frequency, first occurrence and immediate repetition cost at least 12.82. Removing the diversity features instead cost at least 3.16. These effects overlap. Adding them would double count some information. Unigram features also passed the requirement of a one-millinat minimum and positive adjusted tests in all six settings. The full count block, position alone and the predecessor-specific count features did not. An unresolved removal penalty can reflect overlap between features or uncertainty.

We used dot and radial attention with hard labels (H), unigram smoothing (G) or transition smoothing (S). The 256 previously examined papers were split into 128 fitting and 128 diagnostic papers, each with 150 targets. All predictors use standardized covariates and a squared slope penalty of 0.005. The number of coefficients varies with the subset. D uses fitted decoder odds alone. P adds prefix length features, R denotes history and diversity, C denotes training counts, O includes everything and V omits decoder odds. The order-average decomposition averages the incremental contribution across all six orders of adding P, R and C to D.

[Scores](visible-scores.csv) · [72 contrasts](visible-tests.csv) · [Removal decisions](visible-gate.csv) · [Attribution](visible-contributions.csv)

## Can we improve the direction of an edit?

A direction trained to read the hidden state need not be efficient at changing its output. We compared three directions. Z is the logistic probe that reads the state. G here denotes the shortest vector with unit mean response. Q is the vector minimizing within-group Fisher energy plus a small squared-length penalty at that same mean response.

![Constrained edit and exact output controls](constraint.png)

On opened diagnostic papers, Q saved 5.94–6.97 millinats per target over Z and 4.58–5.28 over G across H and S with both attention rules. The comparisons passed for local energy, finite conditional KL, empirical conditional cost and total loss. Yet Q still cost 65.37–67.11 millinats more than applying the fitted offset directly. Matching Q’s actual group odds with a pure logit adjustment also beat Q under S. Under H that difference was uncertain.

We fit a single direction per start on the first 128 papers. For finite edits on the other 128, we matched each direction’s local Fisher length to Z at each prefix, capped at 0.10. The sign moves toward the fitted offset to first order. Equal length does not enforce equal changes in group probability. Each intervention has its own exact group-only control M. The theorem concerns a fixed mean response on fitting data. It does not imply improved finite predictions.

[Scores](constrained-scores.csv) · [52 contrasts](constrained-tests.csv) · [Energy](constrained-geometry.csv) · [Decisions](constrained-gate.csv)

## Joint pretraining versus correcting the output afterward

We added nine parameters to the language model. At each prediction the head takes a constant and eight quantities from the visible prefix. They are the number of distinct IDs divided by 150, the fraction of distinct IDs, scaled log frequency of the current ID, whether it is new, whether it repeats the immediately preceding input and new-ID rates over the last 4, 16 and 32 positions. The output adds one scalar to all logits for IDs absent from the prefix. This preserves ratios inside each group for a fixed backbone.

R trains this head along with the decoder. A learns the same head on the same batches but its loss cannot change the decoder. P trains jointly using only a constant and eight cosine functions of position. B is the original decoder. H uses hard targets and S uses transition smoothing. We use 512 updates with 32 windows of 150 targets each, identical streams and 16 paired starts for each attention rule. The zero-initialized heads use AdamW with the backbone schedule and separate parameters. The training loss still propagates through the original token logits in R and P.

We then removed the online head and separately fit the same DR procedure on each frozen backbone. This uses a global multiplier and then a logistic predictor on decoder odds and token history. BDR, RDR and PDR refer to the starting backbone. The coefficients can differ. R0 and P0 denote head removal without refitting. The 128 fitting papers are disjoint from the 128 opened diagnostic papers.

![Training advantage before and after refitting, using different horizontal scales](history-geometry.png)

Joint training improved on uncorrected B by 76.10–78.07 millinats per token. It also improved on A by 22.67–24.29 and P by 19.27–20.73. But R still lost to BDR by 117.53–154.03. The direct recommendation required beating all four controls, so it failed.

The paired RDR versus BDR comparison asks a different question. After giving both backbones the same opportunity to calibrate, does the training change still help?

| Labels | Dot savings | Radial savings |
|---|---:|---:|
| H | 3.73 [1.05, 6.28] | 5.02 [2.33, 7.72] |
| S | 6.17 [3.47, 8.80] | 6.41 [3.71, 9.08] |

All 16 starts agreed in each setting. PDR was also close to RDR on this panel. Their difference was not among the 36 registered tests. Some residual gain may reflect joint training with any correction head. This experiment cannot attribute the entire residual to history, establish a radial advantage or predict performance at scale.

[All 36 contrasts](joint-tests.csv) · [Scores and perplexities](joint-scores.csv) · [Mean weights through training](joint-weights.csv)

### Reading the intervals

For the visible inputs, constrained edits and joint training diagnostics above we resampled both 16 starts and 128 whole scoring papers in 100,000 paired draws. Each family used 0.025 divided by its number of contrasts in each tail. We also required 13 agreeing starts and agreement across all single-paper deletions. Intervals condition on the fitting papers. These comparisons reuse a known source and do not constitute independent replications. Counts of novel targets were verified exactly in the constrained edit study after GPU fractions differed from CPU fractions by up to 1.11 × 10⁻¹⁶.

## What happened when the text changed?

We froze Q and G and measured their within-group energy on 256 previously examined windows from each of news, books and bills. A smaller energy means less local change to the probabilities inside the two groups. It does not measure whether the decoder moves closer to the answer. Each row covers two attention rules, two training objectives and 16 starts. These are paired descriptions of the same sources, not 64 independent datasets.

![Energy ordering and prediction reversals across sources](drift.png)

| Source | Fixed energy favors Q | Calibrated loss saving of Q over G, millinats per target | Reversals in calibrated prediction versus abstracts |
|---|---:|---:|---:|
| News | 64/64 | −4.12 to −3.23 | 64/64 |
| Books | 64/64 | +1.04 to +2.54 | 4/64 |
| Bills | 64/64 | −4.27 to −4.02 | 64/64 |

Ranges cover four setting means. Both halves of each source agreed in mean direction. The conservative bound using the observed drift of the two fixed energies was sufficient on books and inconclusive on news and bills. The observed energy ordering nevertheless held everywhere. This is a check after seeing each new covariance, not a prediction of its value.

The finite interventions have the same per-prefix Fisher length and are directed toward a calibrated offset. We also scored those same hidden movements through the unscaled output. On bills, the raw comparison favored Q by 0.28–0.50 millinats across the four means. Thus even the output scale matters when we interpret a fixed movement. We made no independent transfer decision on these opened sources.

[Energy and loss gaps](drift.csv) · [Half checks](halves.csv) · [Raw and calibrated scores](drift-scores.csv)

## Does the compact predictor travel?

DR combines the decoder’s calibrated odds and eight history features. It needs no training-count lookup at inference. Distinct count and distinct fraction can implicitly encode length. O uses the full predictor including explicit length and training counts. I adds a fitted constant to the original calibrated log odds. Each method keeps the decoder’s conditional probabilities fixed. DRU adds the unigram features to DR.

On the same three previously examined genres we saw a consistent advantage over O in all 12 means, but DR beat I only on books. These are descriptive scores for H and S with both attention rules.

![Loss differences for compact versus offset and full predictors](shift.png)

| Source | Millinats saved over I | Millinats saved over O |
|---|---:|---:|
| News | −17.64 to −13.55 | 4.95 to 6.42 |
| Books | 9.71 to 10.46 | 0.13 to 0.30 |
| Bills | −39.14 to −37.86 | 3.33 to 3.99 |

[Scores](shift-scores.csv) · [Comparisons](shift-tests.csv)

The first 16 GPU jobs for this comparison stopped before panel scoring. A variable for validation scores overwrote the device selector. We renamed that variable, exercised the panel-loading path including a single-row final batch and reran the same protocol. No scores or hypotheses were selected from the failed jobs. The fix was also applied to the independent evaluation before the panel was available.

## What did the nine weights learn?

We evaluated each learned correction at four training checkpoints on all 19,200 diagnostic prefixes. This descriptive follow-up uses only the visible inputs to the small head. The correction is an additive change to the log odds of a token absent from the prefix. Its mean measures an overall adjustment. Subtracting the mean leaves the pattern of larger and smaller changes across prefixes.

![Mean log odds and variation across prefixes at four checkpoints](paths.png)

At update 512, the mean centered correlation between the dot and radial corrections was above 0.9999 under both H and S. This holds for joint training and for heads trained separately. It concerns the nine-parameter correction on these prefixes, not the attention maps, full logits or state representations. The heads have the same feature map and see the same batches. Comparing different initializations by cyclically shifting the start index also produced small differences.

Within a given backbone type, the joint and detached corrections had centered correlations of 0.988–0.989. Their means differed noticeably. Joint training reduced average log odds by 0.652–0.670, compared with 0.417–0.425 for the detached head. Correlation alone does not determine the loss from substituting one correction for the other.

[Checkpoint metrics](paths.csv). Each row averages 16 within-start comparisons. The cyclic reference pairs each start with the preceding one modulo 16. The bands in the figure span the observed starts. There is no temporal convergence claim.

## Did the backbone gain come from history specifically?

We replayed all six training configurations per attention rule, removed their online heads, and applied the same DR fitting procedure separately to the original, history-trained and position-trained decoders. We froze those fits before scoring the three previously examined sources. Positive values favor the history-trained backbone.

| Opened source | Millinats saved over BDR | Millinats saved over PDR | Both comparisons pass in all four settings? |
|---|---:|---:|---|
| News | 7.92 to 9.50 | 3.61 to 3.79 | Yes |
| Books | −2.50 to 0.07 | 0.29 to 1.88 | No |
| Bills | 5.56 to 7.70 | 0.13 to 0.50 | No |

![Common readout comparison by source and target category](backbone.png)

On news, the history advantage over both controls also cleared the threshold after excluding immediate repeats and for the contribution of new-token targets alone. These are contributions per original prediction. A new-token target can benefit from better odds of novelty, even with no change to which new ID is favored. Against the position control, the binary decision accounted for 2.80–3.07 millinats of the 3.61–3.79 total, depending on the setting. This result is compatible with the simple offset beating DR on the original news backbone. That earlier comparison changed the readout while keeping the backbone fixed. Here we changed the backbone under one readout procedure.

On books, H with dot attention was worse than BDR by 2.50 millinats. The other BDR comparisons on books were inconclusive. Bills illustrate why a position control matters. The gains over the original model did not clearly exceed those from training with only position.

We used 100,000 paired resamples of starts and works, keeping connected bill groups intact. Tails were 0.025/120 per comparison, with 13 agreeing starts, every cluster deletion and the equal-cluster sign required. No fresh source was scored in this comparison. The coefficients control reuses the original standardization and slopes. The odds control holds the original group probabilities fixed and compares only conditional identity costs.

[Scores](backbone-scores.csv) · [120 tests](backbone-tests.csv) · [Decisions](backbone-gate.csv) · [Controls](backbone-gains.csv) · [Half checks](backbone-halves.csv)

## Independent transfer to journal abstracts

**On 292 new papers from 56 journals, the compact predictor reduced perplexity about 3.3% versus a fitted offset.** The full predictor retained a small, consistent advantage. This test used the original frozen decoders. It did not score jointly pretrained backbones.

The study fixed 135 January–March 2025 journal-month requests before accessing Europe PMC. The preliminary screen used archived identifiers. Of 134 responses, 65 were empty. One request failed after three attempts. No substitutions. We screened 1,504 records for language, CC BY metadata, article and journal identities, bylines, text quality and overlap. We excluded prior candidate author and journal keys, including the earlier failed NAACL source, and checked 354,248 previous sequences for matching 16-piece spans. Each new journal supplied at most eight works. One central 151-piece crop per work supplied 43,800 predictions. Journal and month were confounded. The screen cannot rule out all shared publishers or identity errors.

We froze the 128-paper fitting split, tokenizer, transformations and parameters before scoring. No inference count mixture was used. H denotes hard targets and S denotes transition smoothing. History is DR and offset is I. NLL is in nats per target. Perplexity is the exponential of pooled NLL. Top-1, mean reciprocal rank and multiclass Brier are for DR.

| Attention | Labels | Offset PPL | History PPL | History NLL | Top-1 | MRR | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| dot | H | 151.41 | 146.40 | 4.98633 | 13.75% | 0.2237 | 0.9416 |
| dot | S | 149.19 | 144.34 | 4.97218 | 13.81% | 0.2245 | 0.9418 |
| radial | H | 151.49 | 146.45 | 4.98666 | 13.74% | 0.2237 | 0.9416 |
| radial | S | 148.97 | 144.12 | 4.97063 | 13.80% | 0.2246 | 0.9418 |

![Predicted and observed new-token frequencies](calibration.png)

Across the four settings DR saved 33.07–33.85 millinats per token over I and 32.83–33.23 over D, which learns both the slope and intercept of the decoder odds. It also beat V by 10.02–10.10. Adding unigram features to DR saved another 1.21–1.22. O outperformed DR by 1.59–1.93. DR changes only the group probability, so its savings over I equal the reduction in binary log loss exactly. No improvement in ordering tokens inside either group follows.

We resampled 16 paired starts and intact journal clusters in 100,000 draws. Estimates weight works equally. The adjusted tails were 0.025/20. We required 13 agreeing starts, every journal deletion and the equal-journal estimate in the same direction. DR passed the transfer rule of beating I and D in every setting by at least five millinats with clear intervals. It failed the separate requirement for replacing O, which required a lower savings bound and all deletion estimates above −1 millinat in every setting.

[All 24 score rows](transfer-scores.csv) · [20 paired intervals](transfer-tests.csv) · [Decisions](transfer-gate.csv) · [Calibration bins](transfer-reliability.csv)

## Was it just a shift in average confidence?

We held the jointly trained decoder fixed. We split each head’s output into its average over the fitting prefixes and the remaining variation, then swapped the components. Every average was frozen before diagnostic scoring. This preserves the conditional probabilities exactly on that decoder.

![Head transplants on a fixed decoder](mean.png)

Replacing A with R saved 12.87–13.47 millinats per target on that same decoder. Averaging the two possible replacement orders assigned a saving of 14.32–15.05 to the change in mean and a **cost** of 1.45–1.59 to the change in variation. The contributions have opposite signs, so the mean contribution can exceed the net gain.

Using R’s mean with A’s variation actually beat R by 1.34–1.47 millinats. We had required this transplant to be equivalent to R within one millinat as well as the mean accounting for over 80% of the gain. Equivalence failed in every setting, in the direction of an improvement. The combined rule therefore failed. These tests use the same opened papers with 0.025/44 in each tail. They do not explain the complete gain when both the decoder and its head change.

[Scores](mean-scores.csv) · [44 contrasts](mean-tests.csv) · [Decision](mean-gate.csv) · [Cross-backbone decomposition](mean-native.csv)
