# Warm exact-prefix timing on 12 blinded FewRel quartets

The panel uses 12 distinct blind case pairs from the frozen native SmolLM2 1.7B BF16 study. A hash-only rule selected one four-view quartet per pair, four per primary relation family, balanced across literal and anonymized prompts. The entire original timing fixture pair was excluded. The reader ran in a cleared local Apple Metal window. The original scores and gold labels stayed sealed. [Frozen reader and original study](../fewrel_native_prefix/) · [Independent protocol](protocol.json) · [Run context](run-context.json)

| Warm reader route | Median wall time across quartet medians | Median incremental MLX peak across quartets | Maximum incremental MLX peak |
| --- | ---: | ---: | ---: |
| Full batch | 205.84 ms | 308.60 MiB | 402.35 MiB |
| Shared prefix and batched suffix | 112.44 ms | 447.53 MiB | 486.63 MiB |

The median paired prefix-to-full ratio was **0.5481**, a **45.2%** elapsed-time reduction. All 12 quartets passed the registered rule, and all 96 timed pairs cleared the 15% reduction threshold. Individual quartet median ratios ranged from 0.4741 to 0.5949. Prefix construction still repeats the KV state across the four branches. Its median incremental peak memory was **45.0% higher** on this device.

Every A/B decision and tie matched across the 48 unique presentations, warm comparisons and repeated timing calls. The optimized last-hidden projection also matched all **96 of 96** A/B logit elements bit for bit against the full-vocabulary head. Timings begin with ready tokens and include input construction, model passes, repeated KV state, synchronization and returned A/B values. Process RSS, prompt encoding and general correctness on unseen data have separate scope. The compressed receipt contains anonymous quartet timing and allocation records. It contains no prompt, row identity, raw score, gold label or choice. [Verified aggregate](../../../results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-warm-panel.json.gz)

```sh
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_warm_panel/verify_public.py
python3.11 -B scripts/replay_inputs/fewrel_native_prefix_warm_panel/replay.py \
  --blind /path/to/authorized/blind-case-pairs.json \
  --input-lock /path/to/authorized/input-lock.json --seal-only
```

For a full offline replay, replace `--seal-only` with `--model /path/to/pinned/model --output /tmp/fewrel-prefix-warm.json`. The authorized original blind input and local weights must match the registered hashes. The wrapper reconstructs the private panel inside a temporary restricted directory. The original run used MLX 0.32.5 and MLX-LM 0.32.2.
