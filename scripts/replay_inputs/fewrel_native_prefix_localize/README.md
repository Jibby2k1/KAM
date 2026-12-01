# Numerical localization of shared-prefix readout differences

The strict raw-logit admission failed on six of eight generated shapes. This
separate, untimed run repeated the same eight inputs twice with padded full
batch, shared prefill with the stock repeated KV cache, and shared prefill with
the one-shot cache. It used pinned BF16 SmolLM2 and native Apple GPU MLX.

In each repetition, padded full and stock shared prefill matched 40 of 72 raw
A/B logit elements. Both shared-prefill variants matched all 72 elements.
The original batch-four cache entry points independently reproduced their
generalized counterparts. The largest absolute A/B logit difference was 0.125,
the largest absolute A/B margin difference was 0.1875, and the smallest
absolute padded margin was 2.875. Every choice stayed the same and no ties
occurred. The six logical K/V boundary checks also reproduced.

The changed logits first appeared when the full batch was factored into shared
prefill followed by the batched suffix. Their equality between stock and
one-shot cache storage is empirical on these inputs. The strict raw-bit gate
remains closed for its registered panel. Timing and natural task quality were
outside this experiment.

Verify the aggregate and exact source closure with:

~~~sh
python3 verify_public.py
python3 replay.py --static-check
~~~

The CPU-only fixture needs NumPy. For a full replay, use Python 3.10 or newer
and pass --deps for the pinned native dependencies, --model for the
verified BF16 snapshot, and --output for a fresh receipt path. The released
bundle contains source, committed protocols, and generated aggregates.
