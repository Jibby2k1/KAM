# How much evidence selection can a lexical reader solve?

Fit a low-capacity ranking control on the same 128 training questions used for endpoint supervision. Compare passage shape alone, shape plus lexical overlap with the question, and the same features with access to the earlier passage. Each control scores the difference of two endpoint feature vectors. Its answers are antisymmetric under a swap, with zero margins counted as errors. Use fixed L2 regularization of 0.1 and no fitting on held-out questions.

Decode only the frozen prompts and verify that the passage texts swap exactly. Ignore the background passage block for every control. The question-only features include endpoint length and character shape, word and phrase overlap, and heading overlap. The earlier-aware control adds the same overlap features for the earlier passage. Report mirrored accuracy separately for linked and unlinked distractors on the 128 MuSiQue, 128 HotpotQA and fresh 256 HotpotQA questions. The length check verifies that the visible fields of these controls are identical at 4K and 8K wherever both widths are available.

A strong question-only control would establish a measurable path that does not require the earlier passage on this benchmark. The paired model intervention measures whether the trained reader follows that path under Flash or protected inference.

## Held-out results

| Panel | Questions | Shape only | Question and endpoint text | Add earlier text | Supervised protected at 8K | Supervised Flash at 8K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh HotpotQA | 256 | 69.14% | 75.78% | **92.97%** | 67.58% | 80.21% |
| Fresh HotpotQA, linked | 128 | 65.62% | 82.81% | **86.72%** | 56.77% | 68.23% |
| Fresh HotpotQA, unlinked | 128 | 72.66% | 68.75% | **99.22%** | 78.39% | 92.19% |
| First HotpotQA | 128 | 67.19% | 78.91% | **93.75%** | 73.96% | 79.43% |
| MuSiQue | 128 | 52.34% | 46.88% | 58.59% | 54.43% | **77.34%** |

The fresh question-and-endpoint lexical score exceeded supervised protected by **8.20 points [1.56, 14.84]**. Adding earlier text to the lexical score increased accuracy by 17.19 points [12.50, 21.88]. Its advantage over supervised Flash was 12.76 points [7.81, 17.84]. On held-out MuSiQue the earlier lexical control instead trailed supervised Flash by 18.75 points [8.59, 29.13], and its 4.17-point lead over supervised protected had an interval spanning zero [−6.30, +14.55]. The decoded questions, earlier passages and two endpoints on the 128-question panels were identical across 4K and 8K, so their lexical scores are identical across widths.

The large endpoint-supervision gain against the original neural controls remains valid. The lexical comparison changes the benchmark interpretation. Fresh HotpotQA can often be solved by lightweight lexical cues and is weak primary evidence for an architectural improvement in distant routing. MuSiQue provides a harder comparison. Use the same lexical reference and matched earlier-passage interventions to assess the locked 2Wiki transfer.

CPU job 53257002 completed. The paired intervals resample question families and condition on the three neural checkpoints. The lexical control is a single deterministic fit on the same 128 disjoint training questions. Its access to the labeled earlier passage matches the supplied-text experiment. It does not include a corpus search budget.

[Per-question lexical scores](../../results/general_benchmarks_evidence_loss/endpoint-lexical.json) · [Paired replay](../../results/general_benchmarks_evidence_loss/lexical-summary.json) · [CPU fit](../../scripts/benchmark_kam_endpoint_lexical.py) · [Paired analysis](../../scripts/summarize_kam_endpoint_lexical.py)
