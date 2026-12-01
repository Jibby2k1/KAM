# E168 · LAMBADA context gains by exact word occurrence

Opening the full context raised word accuracy by about 73 percentage points when the target word appeared only before the 32-token cutoff. The gain remained about 19 points when the exact target word never appeared. The same tiering held for untouched Llama, KAM and dot attention. [Count-only scores](stratum-aggregate.json) · [Frozen source categories](source-counts.json)

| Whole-word occurrence in the context | Rows | Untouched Llama accuracy, local → full | KAM accuracy, local → full | Dot accuracy, local → full |
| --- | ---: | ---: | ---: | ---: |
| Distal only | 2,434 | 4.15% → 78.02% | 4.35% → 77.68% | 3.90% → 77.33% |
| No exact occurrence | 1,042 | 33.59% → 52.21% | 33.49% → 52.14% | 32.98% → 52.46% |
| Local and distal | 423 | 68.56% → 77.30% | 68.87% → 76.67% | 69.27% → 76.99% |
| Local only | 1,187 | 73.13% → 75.23% | 73.55% → 76.47% | 73.46% → 76.78% |

Distal-only full-context word perplexity was **2.35 untouched**, **2.58 KAM** and **2.65 dot**. With no exact occurrence it was **7.15**, **7.02** and **6.95**. KAM's distal-only full exact accuracy was 0.34 points higher than dot [−0.26, +0.95], and its context gain was 0.11 points lower [−0.78, +0.58]. Across the three seed pairs, the registered distal-minus-none comparison of KAM's advantage in context gain was **+0.72 accuracy points [−1.15, +2.71]** and **+0.05629 nats per word [+0.02952, +0.08278]** in context-related NLL reduction. KAM had lower distal full NLL by 0.02314 nats [0.01259, 0.03338] and worse distal local NLL by 0.03973 nats on the point estimate. The results show a likelihood effect and an inconclusive exact-accuracy difference. [Per-seed and per-stratum results](stratum-aggregate.json)

The categories come from a source-only scan using NFKC, casefold and whole lexical words on original character offsets, followed by exact re-encoding with the registered Llama tokenizer. Two independent scanners agreed for all 5,153 rows. The 67 source-only exclusions contain 28 cutoff-crossing occurrences and 39 targets outside the one-word grammar. The repeated source groups remain together in the bootstrap. The E164 official denominator remains 5,153 rows. [Source and bootstrap protocol](PROTOCOL.md)

The earlier context mask changes access to all tokens before the cutoff. Different occurrence strata can vary in target length, rarity, construction and difficulty. The comparisons describe associations and do not establish literal copying. Intervals use the fixed paired seed roster and resample exact source duplicates as groups. Verified book identifiers are unavailable. [Scoring protocol](grade-plan.json)

## Replay

Verify the package and the generated lexical and grouped-bootstrap fixtures from this directory.

    python3.11 -B verify_public.py
    python3.11 -B classify_source.py --fixture --out "$SOURCE_FIXTURE"
    python3.11 -B grade_strata.py --fixture --output "$GRADE_FIXTURE"

For an authorized bounded replay, use the exact E164 source folder, native tokenizer and independently supplied seven-checkpoint score-seal digest. The source builder requires pinned PyArrow-compatible data, Python Unicode 14.0.0, regex, Transformers 5.14.0 and tokenizers 0.22.2. The grade uses NumPy. Keep classification maps and model outcomes in owner-only storage.

    python3.11 -B classify_source.py --parent "$E164" --tokenizer "$TOKENIZER" --out "$PRIVATE_STRATA"
    python3.11 -B grade_strata.py --parent "$E164/gpu-design" --blind "$PRIVATE_STRATA" --run "$E164_RUN" --expected-score-seal "$E164_SCORE_SHA" --output "$AGGREGATE"

The public artifact carries aggregate results and hash commitments. The raw text, tokenizer output, private stratum map and per-row score files stay in private storage. [Independent replay receipt](independent-replay.json)
