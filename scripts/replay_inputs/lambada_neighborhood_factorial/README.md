# E180 · Six neighboring keys recover most of the distant context benefit

Keeping the earlier exact word and the number of visible keys fixed, replacing six sham neighboring keys with the six actual surrounding keys improves untouched Llama’s accuracy from **16.41% to 65.63%**. The paired gain is **49.22 [42.97, 55.47] percentage points** on **256** fresh LAMBADA passage components. Full-context accuracy is **75.39%**. The registered likelihood gain is **3.94969 [3.56346, 4.33836]** nats per final word, passing all untouched controls. [Qualified source](source/SOURCE_REPLAY.md) · [Sealed effects](receipts/aggregate.json)

| Visible keys | Untouched Llama | KAM | Dot |
| --- | ---: | ---: | ---: |
| Full passage | 75.39% | 73.96% | 73.83% |
| Last 32 | 5.47% | 5.21% | 3.91% |
| Last 32 + sham center + sham neighbors | 6.64% | 6.25% | 5.99% |
| Last 32 + sham center + true neighbors | 5.08% | 5.08% | 5.86% |
| Last 32 + true center + sham neighbors | 16.41% | 15.89% | 16.02% |
| Last 32 + true center + true neighbors | 65.63% | 64.84% | 60.55% |

With the sham center visible, swapping in the real neighborhood changes word loss by **−0.14182 [−0.33252, +0.03866]** nats in the sham-minus-real orientation. Thus the true-center contrast shows a strong interaction with which neighbors are available. The difference between the two effects is **+4.09151 [3.66996, 4.52353]** nats. The exact span recovers **6.46062 [6.07839, 6.84288]** nats versus the last 32 and leaves **0.63312 [0.45707, 0.82259]** nats versus full. Its point estimate recovers about **91.1%** of the native full-versus-local log-loss benefit under this cohort. Full word perplexity is **2.719**, **3.023**, and **3.280** for untouched, KAM, and dot. Word perplexity with the exact neighborhood visible is **5.122**, **5.668**, and **7.354**.

The KAM-minus-dot gain from real rather than sham neighbors with true center is **+0.06891 [0.00577, 0.13073]** nats per word and **+4.43 [0.91, 8.07]** accuracy points after orienting both gains toward the true-neighbor improvement. All three seeds agree in each contrast. These are descriptive architecture effects on a selected cohort. The primary test was the neighborhood effect in untouched Llama.

## Intervention and scope

The fixed factorial crosses one distant one- or two-subtoken center with exactly six surrounding keys, three on each side. Only one center is visible in each factorial view. The two regions are disjoint, and the center distances differ by at most 14 physical positions within the same 16-token bucket. The original tokens, absolute positions, local 32 and all previously scored target subtokens remain in their original carriers. The comparison of true and sham neighboring keys changes which tokens are visible and where they appear. A positional crossover can separate those effects. Exact passage disjointness from E164, E171 and E177 is verified. Book overlap and semantic irrelevance of the sham remain unresolved. The oracle-provided spans do not measure whether a learned selector can find the same evidence. [Frozen factorial and efficacy gates](gpu/PROTOCOL.md)

The exact score run passes masking, positions, hidden-locus positive and negative controls, dense projection and padding/future token isolation for all seven checkpoints. Job **53740992** runs for **3:03** on one Joel RTX PRO 6000. CPU grade **53741646** takes **0:05** with the separate private role mapping opened after receipt closure. Reported timing describes this experimental evaluator with matched physical layouts. [Scheduler receipt](receipts/slurm-accounting.txt) · [Generated CUDA admission](receipts/timing-admission.json)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_public.py
```

The public verifier recomputes all aggregate contrast point estimates, validates denominators, and reapplies the frozen primary gates. Repeating the intervals from original paired predictions requires the authorized private native scoring artifacts.
