# Exact four-view prefix reuse on frozen SmolLM3

The input is one natural sentence presented to the same frozen reader with both queried roles and both A/B layouts. All four prompts share a prefix ending close to the question. Compare padded full-batch scoring, prefix reuse with conventional repeated cache storage, and prefix reuse with one broadcast and exact active-length append.

A generated fixture gives exact logical K/V storage on **2,344,960** checked elements. Stock prefix and single allocation reproduce all **64/64** generated A/B logits. Against padded full batching, **51/64** match on the wider generated shapes, with zero A/B decision or tie changes. This separates a physical storage optimization from numerical differences across model execution geometries. [Protocol](protocol.json) · [Generated comparisons](receipts/generated-result.json)

On **36** independent natural quartets, all three routes agree on all **864** timed A/B values per comparator, and all warmup values also agree. The longest prompt in each quartet is **163–229** tokens. The median shared prefix is **83.4%** of that length. Measurements start with raw sealed reader input and include prompt rendering, tokenization, cache and batch construction, synchronized prefill and A/B return. Peak is the incremental active allocation above resident state.

| Path | Median elapsed | Median incremental peak |
| --- | ---: | ---: |
| Padded full batch | 1,064.70 ms | 444.39 MiB |
| Prefix reuse with repeated cache | 479.95 ms | 255.34 MiB |
| Prefix reuse with single append | 466.93 ms | 186.56 MiB |

Using paired ratios by quartet, single append is **0.455× elapsed** and **0.420× incremental peak** versus padded full. It is **1.004× elapsed** and **0.731× peak** versus the existing prefix reuse. Absolute medians and paired ratios use different aggregations. The result is for frozen BF16 SmolLM3, the timed natural prompt geometry, and one Apple M5. The separate generated comparison exposes a raw output fidelity limit for wider shapes. [Aggregate and all paired checks](receipts/timing-aggregate.json)

## Replay

Reconstruct the authorized earlier FewRel timing reservation using the [two-view replay](../fewrel_native_two_view/README.md). Its separately preserved `timing-aggregate.json` records that the reservation was never scored in that comparison. Supply that receipt in the regenerated reservation directory. Model acquisition and dependency setup use the existing SmolLM3 and MLX pins. Keep source inputs and all raw files outside the Git checkout.

~~~sh
python3 verify_public.py
python3 replay.py select --work "$WORK" --reserved "$RESERVATION" --deps "$DEPS"
python3 replay.py fixture --work "$WORK" --model "$MODEL" --deps "$DEPS"
python3 replay.py time --work "$WORK" --model "$MODEL" --deps "$DEPS"
~~~

Set the replay Python path to the registered MLX runtime directory. Replayed times differ with machine conditions.
