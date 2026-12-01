# RULER MultiKey-3 with matched Llama adapters

All seven checkpoints retrieve the requested value on all 128 nominal 4K inputs using NVIDIA's official scorer. On 128 independently generated nominal 8K inputs, untouched Llama, KAM and dot score **95.31%, 94.79%, and 94.01%**. The paired 8K KAM-minus-dot gain is **+0.78 [−0.78, +2.60]** percentage points. These data show a 4K ceiling and an inconclusive difference at 8K on this task. [Pinned NVIDIA implementation](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) · [Aggregate](receipts/aggregate-public.json)

| Nominal context | Untouched Llama | KAM, three paired seeds | Dot, three paired seeds | KAM − dot |
| --- | ---: | ---: | ---: | ---: |
| 4K | 128/128 (100.00%) | 384/384 (100.00%) | 384/384 (100.00%) | 0.00 [0.00, 0.00] pp |
| 8K | 122/128 (95.31%) | 364/384 (94.79%) | 361/384 (94.01%) | +0.78 [−0.78, +2.60] pp |

NVIDIA credits a case-insensitive substring match. The case-sensitive whole-response sensitivity gives **0/1,792**. In a separate sealed-output audit, every response contained exactly one distinct UUID and also had surrounding characters after official whitespace postprocessing. A parser accepting one distinct UUID and abstaining on absent or ambiguous outputs reproduced every official hit count, with no ambiguity or missing UUID on these outputs. The whole-response endpoint primarily records response presentation on the tested checkpoints. Both original metrics remain available. [Unique-UUID audit](receipts/format-diagnostic.json)

Actual input lengths range from 2,449–3,966 and 6,526–8,064 tokens. NVIDIA's task generator retains its legacy length reduction and the original 128-token generation reserve. The tested checkpoints all use the full Llama backbone and the original fixed-memory or dense residual adapter where applicable. Conditions use different generated cases at the two widths, and this single retrieval task uses synthetic UUIDs. Exact output-token computation, other RULER tasks and natural passage performance have different measurement scope. [Source structure](e154-stage/panel-admission.json) · [Staging and grade](STAGING.md)

HPG job **53726163** completed on one Joel RTX PRO 6000 in **23 min 37 s**. The measured preflight projected 1,806.36 seconds and finished before held prompts were opened. The seven model outputs were sealed before a separate process opened references. [Timing receipt](receipts/timing-admission.json) · [GPU accounting](receipts/slurm-accounting.txt) · [Score seal](receipts/score-seal.json)

Run `python3 -B verify_public.py` to verify digests and recompute published aggregate counts. Raw text, generated continuations and references are excluded.
