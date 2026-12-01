# Native Flash evidence placement in MuSiQue

Move the same evidence span inside a fixed 8,192-token prompt. The neural reader is the registered untouched Llama 3 8B Instruct checkpoint with native Flash SDPA forced and all adapters and cache disabled. This protocol tests whether a middle-position deficit appears on fresh natural text.

## Feasibility and reservations

Use the fingerprinted MuSiQue-Ans publisher training member as evaluation-only material. Exclude 3,145 previously reserved MuSiQue question IDs and their normalized wordings. Exclude 31,708 document and title keys collected from the frozen source inventory and support lookups in the publisher train and development records. The inventory is recorded by hash. Llama pretraining exposure is unknown.

Keep two-hop questions with a literal bridge anchor in both supporting passages and a final endpoint that still contains an accepted answer after tokenization. Choose a native non-support endpoint from the same question, with no literal accepted answer. A linked foil contains the bridge anchor in its visible text. Keep each selected question, relation family and support or foil title distinct within the panel.

The original mixed selector yielded 48 unlinked and 24 linked questions, missing the minimum 32 per stratum. Before collecting any model scores, keep the same source and restrictions and select the scarcer linked stratum first. This reached 48 linked and 48 unlinked, with 288 distinct support and foil titles. Freeze all 96 questions and keep both feasibility receipts. [First feasibility pass](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-first-feasibility.json) · [Qualified fixture and reservations](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-manifest.json)

## Placement and scoring

For each question, keep both endpoint display orders. Move the actual earlier bridge span, with its heading, to a fixed hash-selected start in each band. Starts are zero-indexed.

| Placement | Start token band |
|---|---:|
| Far | 384–896 |
| Middle | 3,648–4,288 |
| Near | 6,592–6,976 |

The frozen checks compare all three placements separately for each endpoint order. They preserve exact prompt token multiset, bridge tokens, the sequence of all other tokens, the mirrored choice labels and the complete endpoint suffix. The question text and all visible tokens are fixed up to this relocation. The endpoint choice remains a controlled two-option MuSiQue task.

Score the two answer-label logits directly at the final position. A question counts as correct when both mirrored orders choose their registered label with strictly positive margins. Ties count as failures. The primary requires **at least five percentage points** for each of near-minus-middle and far-minus-middle, both with positive lower family-paired 95% bounds. Report linked and unlinked strata, individual and pooled accuracy, signed margins and forced-choice NLL separately. A placement effect measures the whole-reader response to moving the span. It leaves open how the movement changes native attention and whether prior knowledge supplies the answer. [Builder](../../scripts/prepare_kam_native_flash_placement.py) · [Scorer](../../scripts/eval_kam_native_flash_placement.py)

Local and cluster CPU tests verified the token invariants and known mathematical grading cases. All three GPU placements completed on NVIDIA L4 under HiPerGator job **53638120** on the uf-sps allocation. The frozen prompt panel remains staged. [Validation receipt](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-cpu-validation.json) · [Slurm launcher](../../slurm/native_flash_placement.sbatch)


## Matched held-out results

| Fresh source families | Far both orders | Middle both orders | Near both orders | Far / middle / near pooled ranking |
|---|---:|---:|---:|---:|
| All, 96 | 1/96 | 0/96 | 1/96 | 50.00% / 53.13% / 53.13% |
| Linked foils, 48 | 1/48 | 0/48 | 0/48 | 45.83% / 41.67% / 47.92% |
| Unlinked foils, 48 | 0/48 | 0/48 | 1/48 | 54.17% / 64.58% / 58.33% |

The two primary differences versus middle were each **+1.04 percentage points [0.00, +3.13]**. Both missed the five-point gate. Pooled far minus middle was **−3.13 points [−12.50, +6.25]**, and pooled near minus middle was **0.00 [−9.38, +9.38]**. Forced binary NLL was **1.098 / 1.134 / 1.060 nats** for far, middle and near, respectively. Wall time was **534.6–535.7 s** per 192-view placement for the synchronized scoring loop with two views per call, including the two-label projection and transfers. [Paired results and runtime](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-summary.json) · [Three signed score receipts](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-scheduling.txt)

A post-hoc score audit found **93 / 95 / 95 of 96** pairs selected label A in both orders. The median absolute shared slot component was **1.75–1.94 logits**, versus **0.19–0.22** for the order-changing component. Pooled ranking removes the shared slot component and still leaves a wide interval for the placement effect. The next controlled test should establish on disjoint development that the reader uses the earlier bridge before testing distance again. [Paired slot decomposition](../../results/general_benchmarks_evidence_loss/ld-native-flash-placement-slot-diagnostic.json)
