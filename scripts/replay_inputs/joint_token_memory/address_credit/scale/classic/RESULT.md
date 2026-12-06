# Classic tests for the small from-scratch model

We evaluated the same six final checkpoints from the [matched pretraining comparison](../RESULT.md) on fixed 512-item subsets of LAMBADA, HellaSwag, and ARC-Easy. The listed percentages are means over the three paired training seeds. This is the 11.4M-parameter model trained on 8.39M targets. The course scorecard separately reports the Llama adapter results.

| Model | LAMBADA exact | HellaSwag summed | HellaSwag per character | ARC-Easy summed | ARC-Easy per character |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct address labels | 6.38% | 25.46% | 24.15% | 29.82% | 25.78% |
| Dot | 7.10% | 25.26% | 24.67% | 30.21% | 26.11% |
| Age-shifted labels | 8.07% | 25.91% | 24.74% | 30.21% | 26.30% |
| Wider lexical | 9.38% | 25.72% | 24.15% | 30.08% | 27.54% |
| Dense, 256 positions | 0.00% | 26.17% | 25.98% | 28.13% | 25.46% |
| Dense, 1,023 positions | 0.00% | 26.89% | 24.35% | 28.45% | 25.85% |
| Uniform choice | — | 25.00% | 25.00% | 25.03% | 25.03% |

LAMBADA exact accuracy requires every final-answer token to match its greedy prediction. The multiple-choice models rank continuations by total log likelihood and by log likelihood divided by character count. ARC-Easy scores sit appreciably closer to chance after length normalization. All five correct-label versus dot accuracy intervals include zero after pairing on items and seeds. The 95% intervals are **[−3.52, +1.56] points** for LAMBADA, **[−1.76, +2.02]** for HellaSwag summed and **[−3.00, +2.08]** for ARC-Easy summed. This experiment finds a next-token likelihood benefit and leaves standard-task gains unresolved.

All 512 pinned IDs per task passed the exact-overlap screening. It scanned **103,464 unique prompt or option prefixes** against **65,077,248 training offsets**, finding zero exact matches. **305 ARC-Easy items** and **11 HellaSwag items** had no eligible 32-token string and remain unverified by that audit. The coverage applies to these fixed subsets and to exact matches. The reader ignores leading padding and assigns no vote to unoccupied addresses.

The [fixed protocol](PROTOCOL.md) and the audit and per-item outcomes in [the replay bundle](receipts.tar.gz) document HiPerGator jobs 54415302, 54415470, and 54415471. Re-run the [paired aggregate](bench_summary.py) with the extracted bundle and the parent's summarizer.

```sh
mkdir benchmark-replay
tar -xzf receipts.tar.gz -C benchmark-replay
PYTHONPATH=.. python bench_summary.py benchmark-replay benchmark-replay/summary.json
```
