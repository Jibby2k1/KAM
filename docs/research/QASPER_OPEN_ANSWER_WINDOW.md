# Open-answer response windows on independent QASPER papers

MuSiQue exact match favored wider final-query Flash on inputs with a controlled earlier prefix. The difference between 32 and 256 queries was smaller on the original passage lists. HotpotQA binary accuracy also depended on answer position, even though mirrored scores were invariant to the correction. QASPER supplies human-authored questions, textual support annotations and native unanswerable cases in scientific articles. Earlier KAM studies used the publisher's test papers for paragraph retrieval and binary answers. This study reserves all those papers and uses the separate publisher training split solely as a new evaluation source for the frozen adapters. [QASPER paper](https://aclanthology.org/2021.naacl-main.365/) · [Publisher data release](https://huggingface.co/datasets/allenai/qasper/blame/main/qasper.py) · [Previous QASPER readers](../../reports/nonlinear_retrieval_natural/CROSS_DOMAIN_TRANSFER.md)

## CPU feasibility

The publisher's three paper-ID sets are disjoint. All 384 retrieval question-paper pairs and all 74 binary pairs from the prior KAM studies belong to the reserved publisher test split. The audit also excludes any title or normalized question shared with another split or the matched evidence and response adapter fits. It uses the staged Llama-3 chat template and tokenizer, the article title, the abstract, the complete section text in source order, and the natural question. Width estimates leave 64 positions available after the prompt. Questions with disagreeing answerability or any binary answer annotation are excluded from the supported cohort. The textual-support count requires all evidence entries in at least one answer annotation to match unique source paragraphs. The multi-paragraph count requires at least two distinct paragraphs in every successfully mapped support set. [CPU audit](../../scripts/audit_kam_qasper_open_answer.py) · [Counts and source hashes](../../results/general_benchmarks_evidence_loss/qasper-open-feasibility.json)

| Native cohort | Prior-unused papers at 4K | Prior-unused papers at 8K | Development papers at 8K |
| --- | ---: | ---: | ---: |
| Supported open answers with mapped text evidence | 227 | 643 | 235 |
| All mapped evidence sets span two or more paragraphs | 90 | 301 | 82 |
| Literal deletion candidates | 152 | 418 | 120 |
| Native unanswerable, all annotators agree | 62 | 175 | 42 |

For a literal deletion candidate every answer is extractive, every annotated evidence set maps unambiguously, and every annotated answer span has at least two normalized words and appears only in the union of support paragraphs within the rendered question and paper. This gate supplies candidates for source review. Unannotated paraphrases or alternate evidence may remain after deletion. Report exact exclusion counts during fixture assembly. These are input counts, before any reader evaluation.

The frozen native manifest has 384 distinct articles, questions and prompt hashes. First reserve the 128 native unanswerable papers. Then select 128 papers with multiple mapped support paragraphs and 128 with at least one single-paragraph support option. Each step ranks paper IDs by a fixed SHA-256 key and selects one question per paper by a second hash. Normalized question surfaces are also unique across all three cohorts. The respective 4K subsets contain 46, 39 and 48 of the same papers. [Frozen question and token manifest](../../results/general_benchmarks_evidence_loss/qasper-open-selection.json)

Disjointness covers the recorded adapter fits and earlier KAM studies. Exposure to these public papers in the Llama pretraining corpus is unknown.

## Confirmatory comparison

1. Use official development papers for renderer and grader checks. Verify the exact native prompt hashes and the three 8K cohorts against the frozen manifest. Keep test scores blinded through the development checks.
2. Reuse all three frozen balanced-generation Llama-3 8B checkpoints. Compare protected attention, the 32-query and 256-query Flash windows, and full Flash on identical article, question and system tokens. Use greedy decoding, identical EOS behavior and a 24-token cap with the same chat template. Report truncation at the cap, empty outputs, and per-arm token counts. The native reader must preserve every article token. Verify variable-length masks, causal future-token invariance and exact placement of the first and final response queries in each dense window on development batches. Keep batch membership and order fixed across readers. Use the crop or active-prefix intervention only in a separately reported matched-width experiment.
3. Score the supported cohort with the official maximum-over-annotators token F1 and normalized exact match. Map the exact `INSUFFICIENT` response to `Unanswerable` for the publisher's F1 evaluator, and report exact native rejection separately. Report supported F1 and EM by annotation type and evidence depth. On a separate paper-disjoint edited subset, replace the union of mapped witness paragraphs using same-paper background with exact equal token counts. Freeze reviewer checks for alternate support, text repetition, answer mentions and the analogous sham replacements. Report the exact answer-and-rejection outcome on the same original/edited question, and native rejection separately. [Publisher evaluator](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz)
4. Treat 256 versus protected at 8K as the primary paired comparison. Require at least +5 points of mean answer F1, a paired paper-bootstrap 95% lower bound above zero, and at least two positive seeds. Also require that native rejection does not lose more than five points by the paired lower bound. Use 32 queries and full Flash to determine the cost and quality frontier. Report point estimates and intervals even when a gate fails. A useful speed claim additionally requires at least 5% lower paired median first-token time than full Flash, with peak memory and p95 visible. Time both policies on the same device, dtype, longest-sequence budget and batch assignments. Report first-token latency, sustained generation time and incremental CUDA allocation separately. Reuse cached serving only if it passes the full-model token-decision gate on the development fixture.

The 4K native cohort is a separately reported fixed-paper cross-width subset. It can measure speed under a shorter budget. Differences induced by adding active tokens are a different intervention. To measure those differences, keep the exact article and question token suffix at both widths and use frozen, independently sourced reference filler for the added prefix. Report this separately from native QASPER scores. [Fixed-evidence width design](COMPACT_WIDTH_PADDING.md)

## Native execution

The 384-paper run uses each entire article once, with its frozen prompt encoding. The readers share length-sorted batches of four and the same physical padding to a 512-token bucket. For each paper, the logical buffer ends 24 positions after the prompt. The two windows use the final 32 or 256 queries of that paper's buffer, including every prediction query. Only right-side placeholders follow the already written tokens. The fused reader packs valid query and key rows with separate per-paper lengths and uses bottom-right causal alignment. Protected execution reads identical causal sparse rows before the window, and its physical padding contributes no valid keys. [Fixture preparation](../../scripts/prepare_kam_qasper_open_answer.py) · [Matched GPU runner](../../scripts/eval_kam_qasper_open_answer.py)

The timing includes model execution and greedy selection from GPU-resident tokens. Each shape and policy is warmed within a shard. Each matched batch rotates the policy order across seeds and positions. First-token latency includes the fixed response buffer. Full generation repeats uncached forwards until the whole batch reaches EOS or the 24-token limit. The report separates first-token p50 and p95, median time per subsequent batch decode step, whole-batch generation latency and peak incremental CUDA allocation. Tokenization, queueing and host-to-device transport fall outside this timing interval.

The exact `INSUFFICIENT` rejection is case-sensitive after trimming surrounding whitespace. Report that rate on the native unanswerable cases, the same action on supported cases as false abstention, and the publisher's answer F1 separately. The native comparison covers the frozen 384-paper panel. The edited evidence-replacement and active-prefix comparisons have independent input requirements.

The successful HPG pilot used eight official development papers outside the frozen panel. All **4,104,192** checked first-token logits were identical after future tokens changed. On synthetic ragged 512- and 8,192-position buffers, the protected regions matched the ordinary sparse reference at every checked BF16 value. The dense regions matched separately evaluated Flash with maximum absolute error **0.00390625**. These checks preceded release of the held-out jobs. [Causal response-window reference](ResponseTailWindow.lean)

## Completed matched HPG results

All 384 frozen papers were evaluated under all four readers at each of the three seeds. The prompts ranged from 1,180 to 8,001 tokens with a median of 4,766. Answer F1 is the publisher's score on a 0–100 scale. The supported columns use 256 papers, with 128 papers in each evidence-depth stratum. Native exact abstention uses the separate 128 unanswerable papers. [Paired summary](../../results/general_benchmarks_evidence_loss/qasper-open-summary.json) · [77 hashed numeric receipts](../../results/general_benchmarks_evidence_loss/qasper-open-outcomes.json.gz) · [Reproduction script](../../scripts/summarize_kam_qasper_open_answer.py)

| Reader | Supported answer F1 | Supported EM | Native exact abstention | Supported false abstention | Overall answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 14.60 | 0.52% | 71.88% | 47.40% | 33.69 |
| 32-query Flash | 28.54 | 4.30% | 60.94% | 24.22% | 39.34 |
| 256-query Flash | 29.66 | 5.47% | 59.38% | 22.79% | 39.56 |
| Full Flash | 29.47 | 5.47% | 61.46% | 20.96% | 40.13 |

| Reader | First token p50 | First token p95 | Whole batch p50 | Whole batch p95 | Subsequent step p50 | Peak incremental |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protected | 1,021 ms | 1,527 ms | 16.33 s | 34.69 s | 1,020 ms | 3.63 GiB |
| 32-query Flash | 1,028 ms | 1,535 ms | 22.17 s | 36.84 s | 1,027 ms | 3.63 GiB |
| 256-query Flash | 1,030 ms | 1,543 ms | 20.52 s | 36.99 s | 1,031 ms | 3.63 GiB |
| Full Flash | 1,082 ms | 1,679 ms | 21.71 s | 38.03 s | 1,083 ms | 3.63 GiB |

![Supported answer F1, native exact abstention, and first-token p50 and p95 for the four QASPER readers](../../results/general_benchmarks_evidence_loss/qasper-open-results.png)

The 256-query window improved supported answer F1 over protected by **15.05 points [12.21, 18.07]**, with per-seed gains of 16.73, 12.83 and 15.61 points. Native exact abstention fell **12.50 points [−17.97, −7.29]**, missing the five-point noninferiority bound. Its paired median first-token latency was **4.83% lower than full Flash [4.15%, 5.45%]**, just short of the 5% target. The full decision therefore failed on abstention and latency even though it passed every answer F1 criterion. Intervals resample papers within the frozen strata, or matched batches for latency, conditional on the three fitted seeds.

The 32-query window improved F1 by **13.93 points [11.24, 16.77]** over protected and reduced first-token latency by **5.12% [4.38%, 5.75%]** versus full Flash. Its F1 was 0.93 points below full Flash [−2.59, +0.73]. The 256-query gain over 32 queries was only **1.12 points [−0.10, 2.37]** and the F1 difference versus full Flash was **+0.19 points [−1.34, 1.70]**. The paired median first-token savings of 32 and 256 queries versus Flash increased from **2.69% and 2.57%** in buffers through 4K to **7.81% and 7.39%** in buffers above 6K. These width bands are descriptive.

For the 256-query window, responses that switched from exact abstention to an answer contributed **10.67** of the **15.05** F1 points. The cases where neither reader used the abstention marker contributed **4.97** points, and switches in the opposite direction cost **0.59** points. Protected reached the 24-token cap in 12.59% of presentations, versus 20.92%, 22.66% and 23.61% for the two windows and full Flash. This changes how many uncached forward steps a batch executes and helps explain the latency difference between first token and whole batch. Native answerability and the separate evidence-replacement intervention address different questions.

| Supported cohort | Papers | Protected F1 | 32-query F1 | 256-query F1 | Full Flash F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single mapped paragraph | 128 | 16.98 | 32.29 | 32.81 | 31.99 |
| Multiple mapped paragraphs | 128 | 12.23 | 24.79 | 26.50 | 26.94 |
| Extractive annotations | 194 | 14.58 | 31.84 | 33.03 | 32.59 |
| Abstractive annotations | 62 | 14.70 | 18.21 | 19.12 | 19.69 |

HiPerGator completed all 72 shards on RTX PRO 6000 GPUs using the Bala and UF-DSI queues. The campaign reached ten concurrent workers. Every shared Bala allocation sample was at or below two GPUs. One pending Bala shard was released and evaluated on UF-DSI under the same protocol. [Job and cap receipts](../../results/general_benchmarks_evidence_loss/qasper-open-scheduling.json)
