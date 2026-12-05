# Local context turns candidate detection into two-field lookup

A learned adjacent-token projection raises exact retrieval from **24.96% to 99.73%** and both-correct answers from **30.19% to 99.97%** in the supervised widened-dot comparison. The same correction works in identity KAM and SiLU Q/K KAM, and fits trained only on answer labels also reach near-perfect answers at 64 tokens. In a fresh rotation panel the pointer moves with the matching record. Targeted removal of the local contribution at the correct record largely eliminates the gain.

![Learning curves, matched record moves, and targeted state removal](../../../docs/demo/media/local-token-binding.png)

## What changed

The input remains a raw token stream. Each embedding receives a learned linear projection of the two preceding token embeddings. For the distant control the same projection receives the fifth and sixth preceding embeddings. Both start with the contribution at zero, reproducing the old logits exactly, and both add 2,048 trainable weights. In symbolic terms, add $W_1 e_{t-1}+W_2 e_{t-2}$ at every token, with the two indices changed in the control. At a value token or the final query marker, lags 1 and 2 carry both relevant fields. The program supplies neither field boundaries nor candidate positions to the model. All cells see the exact previous independent-label sequences across 4,096 updates and 262,144 answer targets per fit. There are **36 fits** crossing three score maps, the two mixers, answer-only and position supervision, and three paired seeds. [Registered comparison](PROTOCOL.md)

## What the models learned

| Width 64 | Adjacent exact token | Distant exact token | Adjacent both answers | Distant both answers |
| --- | ---: | ---: | ---: | ---: |
| Widened dot, answer only | 93.63% | 25.02% | 99.89% | 30.05% |
| Widened dot, with position loss | 99.73% | 24.96% | 99.97% | 30.19% |
| Identity KAM, answer only | 96.93% | 25.02% | 99.89% | 25.63% |
| Identity KAM, with position loss | 99.30% | 25.03% | 99.98% | 35.79% |
| SiLU Q/K KAM, answer only | 98.50% | 24.99% | 99.58% | 22.66% |
| SiLU Q/K KAM, with position loss | 100.00% | 25.04% | 100.00% | 29.72% |

Per-world accuracy for the primary widened-dot contrast is **99.98% vs. 49.89%**. Both-correct in the distant model is accompanied by **30.40% both-wrong**. For the preregistered primary contrast, adjacent minus distant improves exact address by **+74.77 [74.26, 75.28] points** and both-correct by **+69.78 [53.52, 86.03] points**. On a new layout draw at the same width and held field role, the primary adjacent fit reaches **99.81%** address and **99.95%** paired answers. Adjacent widened dot without address labels reaches **99.90%** paired answers on that panel. Supervised dot with local mixing reaches **71.79%** exact address at update 256 versus **36.17%** with answer labels alone. Both exceed **99.5%** paired answers by update 1,024. These are finite checkpoint measurements, and all intervals are paired t intervals over three seeds. [All held outcomes and seed deltas](summary.safe.json)

KAM’s nonlinear score has no clear paired-answer advantage. With the local mixer and position loss, SiLU changes both-correct by **+0.016 [−0.054, +0.086] points** versus identity at 64 tokens. On the nine-record 128-token shift, the local identity and SiLU KAM arms give **85.58%** and **85.14%** paired answers with position supervision. Under answer-only training they give **90.80%** and **88.56%**, respectively. Report that auxiliary panel as a joint width, record-count and label shift. The comparison has no separate test of natural-text prediction.

## The geometry and the causal check

The rotation holds the full query and the labeled record fixed and moves each intact record through all four physical slots. For supervised dot, mean diagonal attention among the four value slots rises from **0.2500** with distant taps to **0.9911** with adjacent taps in the fresh movement panel. Correct-token top-1 is **99.70%**. A model that merely recognized value-token type behaved like the distant control. Contrast this with the earlier raw result, where even sharply concentrated attention failed to favor the query-matching record. [Raw-token attention and exact orbit reference](../raw_label_support/RESULT.md)

Erasing just the learned adjacent-token contribution from the final query marker drops paired answers to **34.05%**, versus **99.97%** after the nearby filler sham. Erasing it at the correct value token drops paired answers to **22.82%**, versus **99.20%** at the matched wrong value. Both-endpoint position recovery follows the same pattern. The tests intervene on an embedding contribution in a trained computation. They show where that contribution matters in this experiment. The query sham is nearby and has a different token role. The value sham uses the same record-token type.

The strong discriminating signal came from changing the information available in a token’s local state. Plain dot-product scoring was sufficient for this task once the model could form that state. The actual learned projection is quite small. This makes it a direct architecture experiment in representation and learning, with generalization evidence on new generated layouts, an additional record-count shift, and causal state removal. Treat broader pretraining as a separate endpoint.

A frozen follow-up changes the order and spacing of the fields while preserving each record’s answer. It identifies a strong dependence on the relative placement of the two fields. [Format transfer, forced gold reads, and figures](LAYOUT_RESULT.md)

## Reproduction

Use the pinned package tree from `644062e1`, the original helper files from sibling [raw_label_support](../raw_label_support), and the new files listed in `SOURCE.sha256` at the root of a fresh run directory. Check the hash manifest before running. Run `python -B local_bind.py fixture NEW_OUTPUT 881431 local` and repeat with a fresh output path and `delayed` for the second CPU fixture. The symbolic lookup, initial-logit equality and causality tests are part of the fixture.

HPG arrays **54309240**, **54309241**, and **54309242** completed with exit code 0:0 on UF DSI L4s. No additional Bala GPUs were reserved. To reproduce the summary run `python -B report.py rows.safe.json.gz ../raw_label_support/rows.safe.json.gz reconstructed.json`. Use `python -B plot.py rows.safe.json.gz FILE.png` to reproduce the figure. The compressed receipt contains the held and validation measurements and each data and initialization hash.
