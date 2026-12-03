# Rare-key mass intervention on held MuSiQue questions

On **96 project-held MuSiQue questions**, all four arms recovered both supporting passages in **7/192 views (3.65%)** each and produced zero exact-match answers. Compared with the rare-mass hold, the energy edit increased answer F1 by **0.606 points [0.038, 1.329]**. The direct comparison of equal-stock-mass hold with rare-mass hold was **+0.557 points [−0.027, 1.295]**, and its answer NLL interval also crossed zero. The pointwise intervals leave rare-group specificity for answer quality unresolved. [Pooled receipt](assessment.safe.json)

## Design

The registered intervention changes the last-position write of the first query head at layer 16 in frozen Llama 3 8B Instruct. The four arms are stock, the non-affine key-energy residual, and two versions of that residual with a different group's mass restored to stock while retaining the edited conditional weights. The rare group consists of paragraph-body keys with stock attention below one tenth of uniform. The comparison group accumulates the same initial mass from paragraph-body keys in descending stock-weight order, splitting a boundary key if necessary. This matches initial mass. The selected keys, amount of probability reallocated and resulting value writes can differ. Labels enter the scoring and the stock-based strata. Intervention membership uses the stock attention row and paragraph spans. [Frozen protocol](../FROZEN_EVALUATION.md)

Each question contributes the original and reversed passage orders. The support score requires the two highest marginal passage-number logits at one selection position to identify both gold passages. Separate greedy answer generation stops at the first newline or EOS or after 16 tokens. EM and word-overlap F1 compare the output with the canonical answer and accepted aliases. The teacher-forced metric averages canonical-answer token NLL within each question. The two prompt orders receive equal weight, as do questions. The support and answer prompts measure separate outcomes.

A question enters a low-stock stratum when either stock support-prompt view assigns a paragraph mean attention below one tenth of uniform to a gold support or to the highest question-word-overlap foil, respectively. Foil ties use original source order. Both prompt orders still enter scoring, and the strata may overlap. The strata contain four and 21 questions. The source is the MuSiQue publisher training member after the project overlap audit. Llama pretraining exposure is unknown. [Source qualification](../holdout_qualification.safe.json)

## Arm means

| Question set | Arm | Both supports (%) | Answer EM (%) | Answer F1 (%) | Answer NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| All questions (96) | Stock | 3.65 | 0.00 | 22.32 | 2.33957 |
| All questions (96) | Energy | 3.65 | 0.00 | 22.51 | 2.33546 |
| All questions (96) | Rare mass held | 3.65 | 0.00 | 21.90 | 2.33605 |
| All questions (96) | Equal stock mass held | 3.65 | 0.00 | 22.46 | 2.33504 |
| Low-stock support (4) | Stock | 0.00 | 0.00 | 12.32 | 3.14957 |
| Low-stock support (4) | Energy | 0.00 | 0.00 | 12.32 | 3.13663 |
| Low-stock support (4) | Rare mass held | 0.00 | 0.00 | 12.32 | 3.14962 |
| Low-stock support (4) | Equal stock mass held | 0.00 | 0.00 | 12.32 | 3.15222 |
| Low-stock lexical foil (21) | Stock | 2.38 | 0.00 | 24.91 | 2.54590 |
| Low-stock lexical foil (21) | Energy | 2.38 | 0.00 | 25.70 | 2.55076 |
| Low-stock lexical foil (21) | Rare mass held | 2.38 | 0.00 | 24.75 | 2.54405 |
| Low-stock lexical foil (21) | Equal stock mass held | 2.38 | 0.00 | 25.55 | 2.54470 |

## Registered paired contrasts

Intervals are 95% pointwise whole-question bootstrap intervals. Every listed support and EM contrast is **0 [0, 0]** in all three question sets. Positive F1 differences and negative NLL differences favor the first arm.

| Question set | Contrast | Answer F1 (points) | Answer NLL (nats/token) |
| --- | --- | ---: | ---: |
| All questions (96) | Energy − rare hold | +0.606 [+0.038, +1.329] | -0.00060 [-0.00384, +0.00272] |
| All questions (96) | Energy − equal hold | +0.049 [-0.166, +0.231] | +0.00041 [-0.00291, +0.00385] |
| All questions (96) | Equal hold − rare hold | +0.557 [-0.027, +1.295] | -0.00101 [-0.00460, +0.00234] |
| Low-stock support (4) | Energy − rare hold | 0 [0, 0] | -0.01300 [-0.04422, +0.00985] |
| Low-stock support (4) | Energy − equal hold | 0 [0, 0] | -0.01559 [-0.03926, +0.00453] |
| Low-stock support (4) | Equal hold − rare hold | 0 [0, 0] | +0.00259 [-0.00496, +0.00858] |
| Low-stock lexical foil (21) | Energy − rare hold | +0.945 [0, +2.683] | +0.00672 [-0.00046, +0.01435] |
| Low-stock lexical foil (21) | Energy − equal hold | +0.151 [0, +0.454] | +0.00606 [+0.00049, +0.01268] |
| Low-stock lexical foil (21) | Equal hold − rare hold | +0.794 [0, +2.381] | +0.00065 [-0.00662, +0.00795] |

In the 21-question low-stock foil stratum, energy had higher teacher-forced NLL than the equal-mass hold by **0.00606 [0.00049, 0.01268]** nats per token. This is a pointwise subgroup comparison. The study gives no between-stratum interaction estimate. The sparse low-stock support stratum and the weak stock support and EM endpoints limit what this setup reveals about usable evidence recovery. [Complete contrasts and diagnostics](assessment.safe.json)

## Realized edits and replay

The parent score RMS had a nominal maximum of **0.25**, reduced as needed to cap the absolute centered score edit at **2**. The cap bound in **143/192** support queries and **317/514** teacher-forced queries for each edited arm. Mean realized parent RMS was **0.22649** and **0.22096**, respectively. Across edited arms, mean final score RMS ranged from **0.22620 to 0.22649** on support and **0.22081 to 0.22096** under teacher forcing. The cap applies to the parent edit before conditioning. Mean final score oscillation ranged from **3.40056 to 3.40912** on support and **3.31135 to 3.31852** under teacher forcing. The mean stock rare mass on support was **1.66844%**. Energy moved the mean to **1.63604%**, the equal-stock hold gave **1.63653%**, and the rare hold restored it to **1.66844%**.

Every measured edited query changed the represented BF16 head write. Mean issued head L∞ across edited arms was **0.01005–0.01013** on support and **0.00834–0.00844** under teacher forcing. The greedy-answer diagnostics use each arm's own decoded prefixes. [Pooled issue diagnostics](assessment.safe.json)

CPU job **54014743** replayed the same 12 committed HPG shard outputs after the initial pooling job failed to import the pinned model module. The retry restored the original runtime module path and verified shard hashes, ordered cohort coverage and the shard-level aggregates before recomputing the pooled intervals. It used the existing GPU outcomes. [Shard witnesses](assessment.safe.json) · [Pooling verifier](../merge_natural_trials.py)
