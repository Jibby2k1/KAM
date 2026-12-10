# Can a longer-context prediction choose a better memory?

**A stronger causal token distribution helps select between two candidate memories.** On the opened web audit, weighting the same pair's log-probability difference by the native long-context prediction improves ordinary next-token loss over both a short-context reference and current pair attention. Enlarging the predicted token set explains part of this gain. The weights on that set also matter. [Previous target-free memory scoring](KV_TARGET_FREE_READOUT.md)

![Token coverage and utility gained from the longer causal reference under matched reader comparisons](../demo/kv-strong-reference.png)

## Support coverage and prediction quality

All references use the same frozen SmolLM2-1.7B checkpoint with FP32 output projection. The short reference receives 256 tokens. The long reference also receives the available 383 or 767 older tokens. Before looking at the true target, each reference proposes a fixed number of distinct tokens. The union interleaves the short and long lists within that same budget. The lexical proposal backs off from older-prefix n-gram successors to the short reference.

| Eight-token proposal | Target coverage | Share of oracle headroom on covered targets |
| --- | ---: | ---: |
| Short context | 80.42% | 65.90% |
| Long context | 81.76% | 68.81% |
| Alternating union | 81.54% | 68.39% |
| Prefix n-grams with short fallback | 69.67% | 54.49% |

On 23,040 web targets across 171 audit hosts, long context reduces ordinary NLL by **0.10943 [0.08748, 0.13310] nats/token** relative to the short context, improving perplexity from **9.223 to 8.267**. At eight candidates the long reference adds **1.34 [0.91, 1.79] percentage points** of target coverage and **2.91 [1.63, 5.35] points** of oracle-weighted coverage. It rescues **560** targets missed by the short list, carrying **13.2%** of the headroom missed by short top-eight. Giving the reference a shortlist measures which tokens it can consider. The next comparison measures the actual paired choice.

## Does the reference select the better memory?

The two frozen branches differ by one retained exact record in one layer. The ranking score is the expected difference between their log probabilities under a separate, target-free reference distribution. The full references can weight the entire vocabulary. The matched shortlist comparison uses exactly eight tokens and either uniform weights or the short-context logits normalized within the selected support.

| Ranking comparison | Gain on web (nats/token) |
| --- | ---: |
| Long expectation vs short expectation | +0.000548 [0.000254, 0.000950] |
| Long expectation vs current pair attention | +0.000651 [0.000414, 0.000887] |
| Long top-eight vs short top-eight, uniform weights | +0.000211 [0.000009, 0.000558] |
| Long top-eight vs short top-eight, same short-context scoring rule | +0.000109 [−0.000020, +0.000363] |

Intervals are simultaneous and paired by host. The long expectation captures **12.3%** of the fixed per-token hindsight ceiling, versus **3.3%** for the short expectation. It clears the opened web advance gate for source-disjoint scoring. The comparison uses native long-context access and both swap branches. It isolates a useful scoring signal and leaves open how to approximate it in a genuinely bounded reader.

In a two-token example, the true token can be in the support and still receive too little reference weight to overcome the other token's preference for the opposite record. Lean verifies the exact weight threshold for the sign of this expectation. HiPerGator array **55157761** completed the opened web replay outside Bala and exactly reproduced all **46,080** FP32 pairwise outcome labels. Candidate uniqueness and final-target masking passed the CPU fixture. [Lean proof](SupportThreshold.lean) · [Axiom audit](SupportThreshold.audit) · [Opened web audit](kv-strong-reference-web.json)

## Independent transfer to New Zealand public audit reports

The same frozen rule clears both primary comparisons on **8,192 targets** in 64 windows from 16 reports. Perplexity is **7.119 with long context versus 8.710 with short context**. Long top-eight covers **84.31%** of targets against **82.14%** for short and captures **4.44 [2.95, 6.42] percentage points** more oracle-weighted coverage.

| Ranking comparison | Gain on independent reports (nats/token) |
| --- | ---: |
| Long expectation vs short expectation | +0.001192 [0.000947, 0.001444] |
| Long expectation vs current pair attention | +0.001195 [0.000823, 0.001579] |
| Long top-eight vs short top-eight, uniform weights | +0.000305 [0.000040, 0.000579] |
| Long top-eight vs short top-eight, same short-context scoring rule | +0.000182 [0.000038, 0.000327] |

The paired bootstrap resamples reports with simultaneous intervals. The full reference realizes **18.1%** of the per-token hindsight ceiling. The matched-weight shortlist test is positive here and unresolved on the web audit. The result identifies a transferable signal in the reference model's prediction geometry with the frozen reader and two candidates. Training a smaller reader to recover the signal would test whether it can improve a practical memory policy.

Before the first scored run, available body formats and report volume led to a revised source-only minimum of four reports per year. The final set contains 11 reports from 2025 and five from 2026. The 64 selected windows had zero exact 32-token-span matches across 182.8 million archived offsets plus the within-tape screen. Source material comes from the New Zealand Office of the Auditor-General. HPG source qualification job **55158903** and corrected non-Bala scoring job **55159320** completed. The original scoring launch rejected the held-mode argument before model scoring. [New Zealand Office of the Auditor-General](https://ao.parliament.nz/) · [Held aggregate](kv-strong-reference-nz.json)
