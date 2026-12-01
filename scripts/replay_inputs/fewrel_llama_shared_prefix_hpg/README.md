# Four-view prompt sharing on NVIDIA Llama

Keep all four role and option-order views. On 36 natural FewRel quartets, compare full padded batches, Transformers' repeated prefix cache, and a stride-zero expanded prefix consumed by the existing cache append. On HiPerGator, run the original BF16 Llama 3 8B Instruct with PyTorch 2.8.0 CUDA 12.8 and Transformers 5.14.0 on one RTX PRO 6000. Measure synchronized elapsed time and incremental allocated peak, including prompt construction, tokenization, cache setup and final scores. The longest prompt in a quartet occupies 114–163 tokens and the median shared fraction is 78.5%. [Registered method](protocol.json) · [Aggregate](receipts/aggregate.json)

| Route | Median synchronized time | Median incremental peak | Timed A/B logits matching full |
| --- | ---: | ---: | ---: |
| Full padded batch | 43.77 ms | 61.32 MiB | 864/864 |
| Repeat one prefix | 39.43 ms | 100.66 MiB | 336/864 |
| Expand one prefix | 39.22 ms | 100.66 MiB | 336/864 |

Expand versus full has paired elapsed ratio **0.897 [0.894, 0.952]** and paired peak ratio **1.474 [1.365, 1.514]**. The pooled choice or tie is unchanged on all 108 timed quartets. Eighteen individual view decisions or ties change, including 15 tie-status changes. Both cached routes miss strict raw replacement. Expand versus repeat gives **864/864** exact timed bits, paired elapsed ratio **0.994 [0.994, 0.995]**, and paired peak **1.000**. This bounds the practical effect of replacing repeat with expand in this cache/runtime.

On four generated shapes, expand and repeat match all **244,842,496** logical BF16 K/V entries and **32/32** A/B logits. Each cached route matches **5/32** generated A/B bits against full. The inherited full reader agrees exactly with the timing harness in its separate check. The CPU fixture verifies masks and cache append separately. Preparation and measurement leave the natural gold and prior outputs sealed. The model and runtime differ from the [Apple Metal comparison](../fewrel_smollm3_shared_prefix/README.md), where all timed natural A/B bits matched and peak fell. [Device fixture](receipts/generated-fixture.json) · [CPU fixture](receipts/cpu-fixture.json) · [Scheduler record](receipts/scheduler.txt)

## Replay

The count-only audit needs Python 3.11. Exact inference needs authorized access to the already pinned source and model files, the stated NVIDIA environment, and a fresh private output directory.

~~~sh
tool=scripts/replay_inputs/fewrel_llama_shared_prefix_hpg
python3.11 -B "$tool/verify_public.py"
python3.11 -B "$tool/prefix.py" run --source "$SOURCE" --model "$MODEL" --work "$WORK"
~~~
