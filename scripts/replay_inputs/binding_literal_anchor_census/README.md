# Locate the visible role and title anchors before scoring text binding

This training-only census uses the original **768** fitting quartets with authored role-assignment notes and publisher-train HotpotQA passages. Each decision receives only the request, the note, and two displayed candidate titles. The parser locates unique literal titles and one role word shared by the request and note, outside both title spans. It then compares nearest title with a clause-first rule that uses punctuation and falls back to distance. The rules are deterministic and use no trained parameters or annotations during prediction. Store a commitment to all predictions before comparing with the original training labels. [Frozen visibility and source scope](protocol.json)

| Rule | Four views parsed | Four determinate decisions | Four correct decisions | Correct individual choices, of 3,072 |
| --- | ---: | ---: | ---: | ---: |
| Nearest title | 768 | 576 | 192 | 1,920 |
| Clause then nearest | 768 | 578 | 575 | 2,686 |

All **3,072** reversed candidate presentations reproduce the decisions after relabeling. Every view abstains if its note is removed. Literal cue detection succeeds everywhere. The clause-first rule reaches **74.87%** strict groups and misses the registered **85%** training-only strict floor. Avoid using these results to estimate independent grammar or natural-language transfer. The underlying relation must still be assembled reliably from its local text. [Count-only replay result](../../../results/general_benchmarks_evidence_loss/ld-binding-literal-anchor-train-census.json)

The source fitting file is identified by the exact train digest in the original manifest. Keep source rows local. The generated preflight includes a case where globally nearest and nearest within the clause disagree. Separate Python hash seeds reproduce the aggregate byte for byte. [Original training and split protocol](../../../docs/research/NONLINEAR_QK_EVIDENCE_BINDING.md)

~~~sh
python3.11 -B scripts/replay_inputs/binding_literal_anchor_census/run.py "$PINNED_TRAIN_JSON" "$OUTPUT"
~~~
