# Exact Social IQa GPU reader

This operating design implements the fixed native accuracy, withheld-context, and six-layout estimates in the source prospect. All seven readers use the E334/E346 Llama registry. Freeze the 1,954-row source receipt and numeric input schedule before GPU work. The native user-facing dataset split is publisher validation.

For full continuation score the context Q, with literal prefix Q followed by colon, one space, the author context, one space, the question, a newline, and A followed by colon. For withheld context omit the context and immediately following space. Append exactly one ASCII space and the unchanged original candidate for each continuation. Test exact original token round-trip, strict suffix boundary, and special token absence. Score only the suffix, and use its original option length for the secondary character normalizer.

Use this fixed explicit letter template, with blank lines between blocks and a single newline inside each shown block.

    Choose the answer that best fits the question. Reply with the single letter A, B, or C.

    Context:
    {original context}

    Question:
    {original question}

    A. {candidate displayed first}
    B. {candidate displayed second}
    C. {candidate displayed third}

    Answer:

Each ordinal has twelve scoring sequences in the frozen condition/layout order, totaling 23,448 for each reader. Use batch eight, guarded widths 64 through 4096, native input length below 4096, and original Llama padding and position policy. Group by condition and width, sort by token length and then ordinal/option, and use repeated-first filler. Inputs on the compute cluster are numeric and exclude all gold/source text and labels. Freeze occupied geometry before running native model inference.

Run one non-Bala Joel Harley RTX PRO 6000 per job and at most two of these concurrently. Keep the E346 mixed precision and exact output contracts for generated same-width permutation, future mutation and repeated reads. Require positive visible effect and finite gathered values. Test selected-position vocabulary projections against a full-vocabulary full-sequence read of the same generated candidate sequence. The 0.125 target-logprob maximum and exact choice decisions apply independently in the B8 generated lane. Enforce an application cap of 1120 seconds, forecast cap of 900 seconds and 80 GiB maximum peak, accounting for every occupied lane and first-native repeat. Keep exactly identical source sequence cardinality and weights across all arms. Authenticate all seven complete terminal files independently before an owner-only key member decode. Replayed model and dataset source data remain separate, and only aggregates leave the owner scorer.
