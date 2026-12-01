# Frozen FewRel reader and four-view prefix reuse

Use untouched BF16 SmolLM2-1.7B-Instruct at the pinned revision on Apple Metal. Test a fixed chat prompt with the authored relation glossary and the two supplied mention spans. Request subject and object roles in both answer orders. Decide from one-token A/B logits. Use a SHA-selected sample of 24 opposite-order pairs in each of the three primary FewRel families, plus 24 separate kinship pairs. Score the same 96 source pairs in literal and marker-only text variants. The private case files contain author training records. The official FewRel validation and test are outside this study. [Frozen settings](protocol.json) · [Source audit](../fewrel_role_source/README.md)

## Natural reader behavior

The model solves **0/96** complete opposite-order pairs in each text variant, before and after orientation-aligned pooling. In **1,470 of 1,536** individual presentations it favors physical slot B. Pooling gives exactly 50% source-level accuracy in every family and text variant, always assigning the subject role to the earlier mention across the 384 source-by-variant observations. Every pair contains opposite supported orders. The result measures this particular prompt and two-choice scorer on one frozen model. [Score and bias counts](../../../results/general_benchmarks_evidence_loss/ld13-fewrel-native-prefix.json) · [Physical and pooled count receipt](position-bias.json)

## Prefix reuse and answer-logit fidelity

Tokenize each complete chat independently and find the exact common prefix across the four prompts. Prefill it once and branch into a batch of four suffixes with exact per-layer position offsets. The branch repeats the saved keys and values across the batch. The comparison uses a padded four-prompt full forward and computes full-vocabulary logits only from each last real hidden state in both paths. Projection parity against the ordinary model call is checked on the timed fixtures. Padding is after every real token.

All **3,072** A/B logits are bitwise identical between the full and cached paths on the scored natural panel. The warmed performance test has eight interleaved timing blocks per fixture. It includes input preparation from tokens, all prefix and suffix work, KV repetition, synchronization and returned A/B scores.

| Fixture | Tokens per prompt | Full batch median | Prefix batch median | Paired median wall-time reduction |
| --- | ---: | ---: | ---: | ---: |
| Short generated | 122 | 136.45 ms | 97.04 ms | 28.93% |
| Natural | 164 | 198.13 ms | 114.39 ms | 42.37% |
| Generated plus 512 exact tokens | 634 | 723.72 ms | 254.22 ms | 64.30% |

Every natural-short and generated-long timing block exceeds the 15% reduction criterion. The natural timing uses one already tokenized quartet. Preparing the markup and tokenizing it are separate. The longer result concerns generated prefill. It leaves longer natural inputs, other hardware, and cache numerical guarantees outside the experiment. [Timing, allocator and parity records](../../../results/general_benchmarks_evidence_loss/ld13-fewrel-native-prefix.json)

## Reproduce

Use the sealed input procedure from [the FewRel transfer package](../fewrel_role_transfer/README.md) and the exact checkpoint files in the protocol. Run locally with Python 3.11, MLX 0.32.5 and MLX LM 0.32.2. Create a fresh private work path.

~~~sh
python3.11 -B native.py prepare --source "$READER_SPLITS" --work "$WORK"
python3.11 -B native.py fixture --model "$PINNED_MODEL" --work "$WORK"
python3.11 -B native.py score --model "$PINNED_MODEL" --work "$WORK"
python3.11 -B native.py summarize --source "$READER_SPLITS" --work "$WORK" --output "$METRICS"
python3.11 -B verify_public.py
~~~

Independent warm timing across 12 disjoint natural quartets confirms a **45.2%** median paired time reduction, with a **309 → 448 MiB** median incremental allocation peak. All 96 timed pairs pass the speed threshold and preserve decisions. [Independent timing and projection audit](../fewrel_native_prefix_warm_panel/README.md)

Changing role wording on ten generated pairs gives two or fewer exact pooled pairs in each fixed prompt arm. The generated capability criterion prevents scoring the new natural inputs with these prompts. [Separate canary](prompt_role_repair/README.md)
