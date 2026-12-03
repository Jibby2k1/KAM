# E556 two-record lookup pilot source

[The frozen protocol](PROSPECTIVE_E556.md) sets the 64-family design, both-world two-code margin endpoint and future causal scope. [The registration](REGISTRATION_E556.json) fixes the candidate words, hash schedule, tokenizer and rendering before tokenization. [The independent fixture receipt](generated.safe.json) covers full regeneration and deterministic control rules. Source compilation uses only the tokenizer. The compiled panels remain in owner custody pending any separate execution authorization.

A family has one factual pair and one separately sealed wrong-drawer companion pair. Every prompt is 58 tokens. The two factual worlds only exchange code tokens at absolute positions 12 and 22. The original drawer tokens 16 and 26, query drawer at 39 and menu positions 45 and 47 remain fixed. The wrong-drawer companion changes just token 39. The candidate continuation is independently verified at readout position 57, without retokenizing the prefix, for both menu words and every prompt. Positions include BOS and are zero-based.

The factual-only worker input for any later authorization is `pilot-pack-v1/factual/prompts.owner.jsonl`. The numeric input is the single `tokens` field addressed by family and world. The candidate labels, balanced cell and shuffle orientation are available only in the separate owner key. Seal all first-token vocabulary rows in original family-major order before the key is joined. Both-world strict candidate preference means both raw true logits exceed the raw other logits. A tie fails this endpoint. Restricted preference, unrestricted first-token output and the wrong-drawer diagnostic have distinct roles.

The [source archive](E556_SOURCE_V1.tar.gz) contains the compiler, manifest and safe generated fixture. The factual and wrong-drawer streams and both keys remain in the owner archive. Stage only the individual blind prompt file for a registered run. Assessment families are outside this compilation.

## Replay

Use Python 3.9+ with `tokenizers==0.22.2` and the two exact tokenizer files pinned in the registry. Set `FRESH_OWNER_PILOT` to a new, absolute output path.

```sh
python3 -B generate_e556.py --tokenizer "$TOKENIZER_DIR" --output "$FRESH_OWNER_PILOT"
python3 -B audit_e556.py --tokenizer "$TOKENIZER_DIR" --pilot "$FRESH_OWNER_PILOT"
```

The independent fixture re-creates both eligible code choices and the four streams. Its simple bag and fixed-menu scorers obtain 0/64 strict pairs, its last-record rule obtains 32/64, and the exact source drawer lookup obtains 64/64. The source oracle evaluated with the frozen orientation shuffle obtains 32/64. All of these are designed finite controls without any model or score artifact.
