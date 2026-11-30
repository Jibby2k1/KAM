# Interpreting clock language before exact Mathlib lookup

The first matched experiment provided the candidate archive to Llama and asked it to rank eligible headers directly. It solved 2.68% of absolute commit/publication pairs with the fitted KAM adapter, and an exact-address oracle added only 0.30 points. In this follow-up, a separate classifier interprets the clock language. An exact executor parses the cutoff, filters the requested declaration address, and reads the latest eligible archived edition. This tests a division of responsibilities using the same authentic archive. [Original matched results](MATHLIB_RELEASE_CLOCKS.md#matched-results-on-112-declaration-addresses)

## Frozen comparison

Select 12 addresses per release transition by a protocol-salted hash from the previous 16, for 84 across all seven transitions. Each address gets an explicit source request, an explicit public-availability request and a request with competing or unstated clock criteria. Four wording families distribute obvious keywords, paraphrases and named but irrelevant opposite clocks. Each address has an absolute cutoff and an arithmetically equivalent relative cutoff that refers either to the source commit or to publication as an anchor. The anchor conveys the instant. The operative wording determines eligibility. The same unrelated ticket note is used for every request at an address. It supplies neither the operative clock nor the cutoff.

The test compares identical checkpoints used directly as 17-way readers against the same checkpoints used as three-way routers into exact lookup. Both get the exact address and ticket. The direct reader gets the original 16 candidate headers and option Q for abstention. The router sees the ticket without the archive. Both use two candidate placements and pool aligned logits before deciding. An explicit cue baseline checks the operative text for source words and publication words. A typed oracle receives the annotated clock. The parser accepts only the declared as-of field format and reads archived anchor timestamps. Resolving free-form dates and aliases is outside this controlled wording comparison. [Evaluator and CPU contract](../../scripts/eval_kam_mathlib_clock_routing.py)

An answer is accepted for an ambiguous clock when all admissible interpretations produce the same eligible edition. When they produce different editions, the executor abstains. That disagreement holds for every ambiguous item in this panel. Equal logits count as an incorrect decision. The paired outcome requires both explicitly specified clocks to be correct at one address. A separate ambiguity score counts exact abstention on the third request.

Use the same three paired KAM and dot seeds and the untouched Llama checkpoint on HiPerGator RTX PRO 6000. The primary gate requires at least a 20-point paired accuracy gain, a positive paired address bootstrap interval, and at least 60% correct abstention for every arm at both cutoff forms. Report exact and ambiguity scores, wording effects where informative, and steady-state GPU wall time per padded prompt. Timing covers the two inference presentations and is summarized per presentation. [Consensus rule in Lean](ClockRouting.lean)

## Locked outcomes on the 84 archived addresses

Paired accuracy requires both explicit clocks to yield the correct archived edition. The ambiguity task requires abstention when those two clock interpretations disagree. [All reader receipts and frozen archive lock](../../results/general_benchmarks_evidence_loss/mathlib-clock-routing-outcomes.json.gz) · [Paired summary](../../results/general_benchmarks_evidence_loss/mathlib-clock-routing-summary.json) · [HiPerGator accounting](../../results/general_benchmarks_evidence_loss/mathlib-clock-routing-scheduling.txt)

| Reader | Absolute edition pair ↑ | Relative edition pair ↑ | Absolute ambiguity abstention ↑ | Relative ambiguity abstention ↑ |
|---|---:|---:|---:|---:|
| KAM direct | 0.40% | 0.00% | 45.63% | 56.75% |
| KAM routed | 44.05% | 36.51% | 15.48% | 0.00% |
| Dot direct | 0.40% | 0.00% | 40.48% | 53.97% |
| Dot routed | 28.17% | 33.33% | 0.00% | 0.00% |
| Untouched Llama direct | 0.00% | 0.00% | 65.48% | 70.24% |
| Untouched Llama routed | 42.86% | 48.81% | 48.81% | 0.00% |
| Literal cue and exact lookup | 25.00% | 25.00% | 75.00% | 75.00% |
| Explicit typed oracle | 100.00% | 100.00% | 100.00% | 100.00% |

KAM's routed pair gain was **43.65 [33.73, 53.57] points** on absolute cutoffs and **36.51 [26.98, 46.03]** on relative cutoffs. The dot and untouched paired gains also exceeded 20 points in both forms. Every routed arm missed the 60% ambiguity requirement, so the overall gate failed. For KAM, the absolute route classified publication on **100.00%** of true publication requests and classified source commit on **44.05%** of true source requests. The routed GPU time averaged **8.69 ms** per padded presentation versus **127.50 ms** for direct KAM. This timing measures the model call and excludes CPU archive execution.

The reversal in the three-way clock prompt leaves the publication option in the middle position both times. It balances the other two options across the outer slots. The next test cycles every label through all three slots and measures whether this explains the change in abstention. [Balanced rotation proof](ChoiceRotation.lean)

## Counterbalanced follow-up

Run the same 84 addresses, two cutoff forms, three semantic interpretations, prompts and checkpoint identities through all six permutations of the three classification options. Re-align scores by clock before taking a unique argmax. Compare the original outer reversal, a three-presentation balanced cycle, the complementary three-presentation cycle, and all six. Each complete cycle presents each decision once in each answer slot. The model sees the same wording and exact typed executor. Recompute the two original orders to quantify numerical effects from grouped batching. Keep the direct reader's frozen logits as the edition comparison. [Counterbalancing evaluator](../../scripts/eval_kam_clock_slot_rotation.py) · [HiPerGator launcher](../../slurm/kam_mathlib_clock_rotation.sbatch) · [Slot-bias proof](ChoiceRotation.lean)

The new comparison holds the original conditions. A policy must gain at least 20 points over direct pairing with a positive lower bound and achieve at least 60% ambiguity abstention in both cutoff forms. Report per-clock accuracy and the mean score for each answer position after subtracting the common row mean. Compare the two available three-presentation cycles without selecting a winner on these already opened cases.

### Results across all answer positions

| Reader | Orders | Absolute pair ↑ | Absolute ambiguity ↑ | Relative pair ↑ | Relative ambiguity ↑ |
|---|---|---:|---:|---:|---:|
| KAM | Reversed outer positions, same-job replay | 44.05% | 15.48% | 36.90% | 0.00% |
| KAM | Three balanced rotations | 83.73% | 55.16% | 46.43% | 0.00% |
| KAM | All six permutations | 87.70% | 54.76% | 33.33% | 0.00% |
| Dot | Three balanced rotations | 74.21% | 64.29% | 48.41% | 0.00% |
| Dot | All six permutations | 76.19% | 67.86% | 38.49% | 0.00% |
| Untouched Llama | Three balanced rotations | 71.43% | 65.48% | 50.00% | 0.00% |
| Untouched Llama | All six permutations | 72.62% | 71.43% | 42.86% | 0.00% |

Rotation recovered a large share of the absolute failures. Across KAM's three checkpoints, mean centered score favored the middle position by **1.10 logits** on absolute requests and **1.05** on relative requests. Same-job replay reproduced at least **98.81%** of the original outer-reversal classifications, with a small score sensitivity to batch shapes. Under all six rotations every ambiguous relative request chose a single clock. Half of those decisions were commit and half publication in every arm. The opposite balanced cycle also missed the 60% ambiguity gate in every arm. [All policies and clock decisions](../../results/general_benchmarks_evidence_loss/mathlib-clock-rotation-summary.json) · [Original numeric receipts](../../results/general_benchmarks_evidence_loss/mathlib-clock-rotation-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/mathlib-clock-rotation-scheduling.txt)

A relative anchor converts to the same timestamp as its paired absolute cutoff. Its textual clock is still visible to the classifier. Canonicalizing that field before classification would make these paired requests identical from the router's perspective, reproducing the measured absolute performance on this fixture. KAM would still miss the 60% ambiguity requirement with every completed rotation option. A broader follow-up should keep the date parser separate and split ambiguous interpretation into two independent tests for whether each clock is supported by the operative wording. Evaluate these on held-out phrasing and stress the date anchors separately.
