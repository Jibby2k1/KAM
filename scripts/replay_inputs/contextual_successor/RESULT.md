# Can contextual states pick a better memory continuation?

The frozen contextual ranker improved likelihood on fresh Bank of England minutes relative to the prefix-only score. A ranker trained with edited historical prefixes matched that gain. The pooled book interval included zero. The transfer experiment therefore did not clear its registered gate.

## Frozen transfer on fresh text

We froze the four fitted score vectors before computing any fresh model predictions. The 61,952 next-token targets span eight [Bank of England meetings in 2023](https://www.bankofengland.co.uk/news/2022/september/monetary-policy-committee-dates-for-2023), 72 intact blocks from [The Voyage of the Beagle](https://www.gutenberg.org/ebooks/944), and 25 from [Autobiography](https://www.gutenberg.org/ebooks/10378). The source audit checked 317,620 causal stored successors and 420 brute-prefix plus future-edit comparisons, with zero exact window overlaps against the screened roles. [Frozen transfer protocol](fresh/PROTOCOL.md) · [Fit lock](fresh/fit-lock.json) · [Source receipt](fresh/landmark-receipt.json)

| Fresh source | Subwords | Plain PPL | Original memory PPL | Prefix-score PPL | Contextual PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bank of England 2023 | 12,288 | 37.90081 | 31.92939 | 31.91278 | 31.89522 |
| Darwin | 36,864 | 59.21290 | 55.46999 | 55.46947 | 55.47282 |
| Mill | 12,800 | 59.48429 | 58.42863 | 58.42748 | 58.42586 |

On the minutes the full context gains **+0.000551 [0.000266, 0.000865]** nats/subword over the prefix score and **+0.000551 [0.000253, 0.000884]** over the shuffled-context fit. Against the edited-context fit the effect is **−0.000085 [−0.000477, +0.000309]**, which fails the required positive point estimate. The books gain **−0.000038 [−0.000235, +0.000141]** relative to the prefix score. Paired intervals resample meetings or whole book blocks, stratifying pooled draws by title. The result establishes a narrow comparison from a frozen backbone and a repeated institutional genre to the two chosen books. [Fresh grouped scores and calibration](fresh/results.json)

## What the experiment tests

If every candidate starts with the observed token, the model has to decide which of them to trust. The context-free comparison already sees age, matching depth, longer lexical overlap and pooled token embeddings. The context arm also sees how closely the two *pre-emission* contextual states align at three layers of the frozen decoder. It uses the last query token and the last historical token before the shared first token. The model never receives either of the pair's value tokens in these two representations. Plain predictions, cache gate, compatibility mask and candidate lists are shared.

A first control reassigns contextual scores among the same compatible records. A second recomputes historical states after replacing the oldest 26 tokens with another compatible record's prefix, preserving the immediately preceding six tokens and the genuine record's stored values and lexical features. Outer editing therefore tests a change to the information used by the read. The fits are independently estimated but get identical data, parameter width and penalties. In the separate CPU causal fixture, changing tokens *after* the state landmark causes exactly zero movement in all four audited layers.

## Opened commissioning results

| Cohort | Context gain over prefix score | Gain over shuffled context | Gain over edited context |
| --- | ---: | ---: | ---: |
| OpenStax, leave one chapter out | +0.000501 [+0.000272, +0.000738] | +0.000480 | +0.000319 |
| UK minutes 2025, opened | +0.000452 [+0.000258, +0.000623] | +0.000414 | +0.000275 |
| Two earlier books | +0.000008 [−0.000129, +0.000145] | −0.000001 | −0.000021 |

Gains are whole-panel nats per subword. The declared commissioning gate required a positive point estimate on opened books and stronger group inference on dev. All criteria passed. Book uncertainty motivated a separate predeclared holdout gate, with the same four score vectors transferred without any new fitting. The contextual layer-4 feature has the largest full-dev cosine coefficient, 0.938 versus 0.213 and 0.162 at layers 2 and 6. A descriptive, outcome-conditioned check holds lexical depth and the age octave the same. On 420 textbook queries the cosine mean margin at layer 4 was +0.01474 [0.00968, 0.01980]. On 148 opened UK minutes queries it was +0.01510 [0.00477, 0.02465]. On the two opened books the matched layer-4 intervals cross zero. The raw directional check was performed after commissioning and did not select features.

## What the same fitted score actually uses

A post-hold intervention applies the full-context fit to every version of the features, with no refitting. On the 2023 minutes, permuting context among candidates increases NLL by **0.001602 [0.000953, 0.002307]** relative to the unchanged inputs. Zeroing only the layer-4 cosine increases NLL by **0.000587 [0.000287, 0.000932]**. Replacing the older part of each historical prefix while preserving the immediate six tokens has an unresolved effect, **−0.000152 [−0.000585, +0.000299]**. The tested scorer uses how layer-4 features are assigned to specific candidates. These checks leave undecided whether information unique to the older original passage drives the assignment. The edit uses context from a different compatible occurrence in the same list, which can retain topic and style. The conclusions apply to the cache's cosine feature and do not establish a causal role for layer 4 in standalone DistilGPT-2 predictions. [Fixed-weight intervention data](fresh/fixed-interventions.json)

## Why compare within a record list?

With original positive weights $w_i$ and learned residuals $s_i$, the normalized odds between two compatible records are $(w_i/w_j)\exp(s_i-s_j)$. If both get the same residual, their relative odds stay fixed. For example, starting at 1:1, a residual gap of $\log 2$ doubles the odds to 2:1, so the first record receives $2/3$ of the pair's mass. The Lean proof checks the identity in cross-multiplied form and the invariance to a common additive log-score shift. This concerns the final residual scores; subtracting a feature mean before a nonlinear fitted map is a modeling choice. The cosine and margin calculations use the full frozen states, with no geometric conclusion drawn from a low-dimensional projection.

## How much evidence would a short prefix need to distinguish?

An answer-aware diagnostic varies the number of earlier tokens available to the scorer. Records sharing the same last $k$ history tokens must receive the same score adjustment, even if their age or original prior weights differ. The maximum correct-successor mass is attained by boosting groups whose correct fraction exceeds the final aggregate and suppressing groups whose fraction falls below it. Sorting by the fraction and checking each boundary gives the exact cap-constrained maximum. Lean checks the single-group improvement inequality behind the threshold rule. An 84-case exhaustive corner check agrees with the implementation. [Lean proof](fresh/SignatureCeiling.lean) · [Numerical audit](fresh/signature-ceiling.json)

| Earlier tokens allowed | UK minutes | Darwin | Mill |
| ---: | ---: | ---: | ---: |
| 2 | 0.006100 | 0.005198 | 0.000825 |
| 4 | 0.009083 | 0.006292 | 0.001024 |
| 6 | 0.009795 | 0.006371 | 0.001049 |
| 32 | 0.010256 | 0.006373 | 0.001076 |

Values are oracle NLL gains in nats/subword under the same two-nat cap. The six-token signatures retain **95.5–100.0%** of the measured 32-token ceiling. This means they distinguish almost all record groups that matter to this hindsight calculation. The diagnostic uses the answer to choose a group every time, so the numbers do not establish that a learned six-token scorer can recognize those choices. [Verified oracle output](fresh/signature-ceiling.json)

A later fixed-weight study shortened historical and query inputs separately and together, and replaced older historical text without changing the immediate prefix. Masking the historical side raised minutes loss, while a replacement with text from another genre had no resolved cost. [Context-length dose analysis](history_dose/RESULT.md)

## Reproduction

The opened stage reuses the exact tapes, source text, frozen next-token probabilities and model checkpoint described in the [prior replay package](../conditional_successor/RESULT.md). Include that replay package and its documented dependencies on the Python module path, as well as the current directory. With the opened target groups and source roles reconstructed, run the following from this directory. Set the numerical thread counts from the prior replay instructions.

```bash
export PYTHONPATH=".:../conditional_successor:../gate_factorial:../common_pretrained_identity:../retained_joint:../retained_cross:../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross"
python context_preflight.py "$prior_root" "$open_run/context-preflight.json"
python prepare_states.py "$prior_root" "$open_run"
for panel in dev england vanloon washington; do
  python capture_states.py "$open_run" "$model" "$panel" --device cuda
done
python score_states.py "$prior_root" "$open_run" "$open_run/results.json"
python margin_audit.py "$prior_root" "$open_run"
```

For fresh evaluation, copy the registered fresh protocol, scorer lock and capture code into a new run directory. Fetch official raw sources into its raw directory with the manifest filenames and check the hashes. Keep the same earlier runs and tokenizer as for opened preparation. The capture workers use the pinned DistilGPT-2 files and one L4 per domain. Both CPU scorecard replays from the original captures were byte-identical. All seven capture tasks completed on non-Bala HiPerGator L4s. [Opened jobs](job-receipt.txt) · [Fresh jobs](fresh/job-receipt.txt) · [Opened replay](cpu-replay.txt) · [Fresh replay](fresh/cpu-replay.txt) · [Course figure](https://www.raulv.dev/KAM/research-archive.html#contextual-successor-transfer)

```bash
python fresh/prepare_fresh.py "$prior_root" "$fresh_run"
for panel in minutes2023 darwin mill; do
  python fresh/fresh_capture.py "$fresh_run" "$model" "$panel" --device cuda
done
python fresh/score_fresh.py "$prior_root" "$fresh_run" "$fresh_run/results.json"
python fresh/signature_ceiling.py "$fresh_run" "$fresh_run/signature-ceiling.json"
python fresh/fixed_intervention.py "$prior_root" "$fresh_run" "$fresh_run/fixed-interventions.json"
python plot_states.py "$open_run/results.json" contextual-successor.png --fresh "$fresh_run/results.json"
```
