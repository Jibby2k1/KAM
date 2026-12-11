# Do two science facts improve predictions jointly?

We supplied two human-annotated science facts to a frozen Mistral-7B-Instruct-v0.3
reader and changed which facts were visible while keeping the prompt
length and slot positions fixed. On 96 QASC validation
questions with disjoint annotated facts, the four-condition experiment
misses its combined interaction-and-accuracy gate.

![QASC multiple-choice accuracy by evidence condition and the log-odds interaction against sham](../demo/qasc-evidence-interaction.png)

| Evidence condition | Correct out of eight options |
| --- | ---: |
| Neither annotated fact | 63/96 (65.6%) |
| First annotated fact only | 79/96 (82.3%) |
| Second annotated fact only | 83/96 (86.5%) |
| Both annotated facts | 85/96 (88.5%) |
| Both alternate texts in the matched-null condition | 64/96 (66.7%) |

The gain from showing both facts is **6.250 [−2.083, 14.583]**
percentage points over the first fact alone and
**2.083 [−4.167, 8.333]** over the second fact alone.
Each interval is a 95% bootstrap over questions.

## Is the response additive?

Let $M_{ab}$ be the correct answer's log odds against a fixed foil,
where $a$ and $b$ say whether the respective passages are aligned.
The foil is the highest-scoring wrong option in the shared all-sham
condition. Keep it fixed across the four prompts. The interaction
is $M_{11}-M_{10}-M_{01}+M_{00}$. It measures whether adding a
fact changes the answer odds more when the other fact is present.
The per-condition softmax normalizer cancels because the score
takes a log-probability difference between the same two labels.

| Log-odds contrast | Mean and 95% interval |
| --- | ---: |
| Authentic-fact interaction | −5.681 [−7.972, −3.498] |
| Alternate-text interaction | −0.372 [−1.501, 0.707] |
| Authentic interaction minus alternate | −5.309 [−7.805, −2.944] |

The first fact raises mean correct-versus-foil log odds by **7.23**
without the second fact and by **1.55** with it. The second fact's
corresponding gains are **7.91** and **2.23**. Both facts improve
predictions over the all-sham baseline, and their average effects
show diminishing returns on the log-odds scale. The all-sham
accuracy of **65.6%** also leaves substantial prior performance
before adding either annotated fact.

The registered gate requires positive lower bounds for the authentic
interaction, its advantage over the alternate-text interaction, and both
single-fact accuracy contrasts. An interaction on this scale is a
behavioral property of this prompted reader. It does not identify a neural
circuit or establish a benefit from training a nonlinear memory head.

## Held-fact and exact position controls

The held panel comes from AllenAI's public QASC validation split. The
selected annotated facts have no exact normalized overlap with the
official train split and do not repeat across selected cases. For each
fact, two length-matched training sentences provide alternate text.
All seven prompts for a question have the same total token count and
the same original token sequence outside the two fact slots.
Each slot holds either its aligned fact or a matched alternate, so
the test compares evidence content at fixed input size. The alternate
text also provides a second four-condition factorial as a placebo.
Choice labels and original passage ordering are deterministically shuffled.
The reported numbers apply to the selected panel with supplied facts.
The official leaderboard and automatic retrieval are separate evaluations.

Lean 4.23.0 verifies cancellation of the normalizers, the zero-interaction
null for additive target and foil logits, and the equivalent odds ratio.
[Lean proof](PairedOddsInteraction.lean) · [Compiler and axiom audit](PairedOddsInteraction.audit.txt) ·
[QASC paper](https://ojs.aaai.org/index.php/AAAI/article/view/6319) ·
[Pinned AllenAI data](https://huggingface.co/datasets/allenai/qasc/tree/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070) ·
[Aggregate](qasc-evidence-interaction.json)

HiPerGator jobs 55204727, 55205120 and 55205154 performed the fact
audit, sealed the exact prompt layouts, and scored the unchanged reader.
