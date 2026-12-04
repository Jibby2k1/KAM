# Run the frozen NOAA transport reader

The [registered prospect](READER_TRANSPORT_PROSPECT.md) is committed at
`388ea3cc07e2f47ff22c617d719e655dc1c86b4a`. The verified native transport
wire contains 112 opaque query views and 1,792 presentations. All measurements,
scope aliases and answer-token continuations roundtripped.

| Record format | Response | Target-only tokens | Full tokens |
|---|---|---:|---:|
| Spaced digits | Letter | 90 | 155 |
| Spaced digits | Literal | 86 | 151 |
| Decimal millimeters | Letter | 72 | 119 |
| Decimal millimeters | Literal | 68 | 115 |

The token wire has SHA-256
`f3d92d7c621004bb7405887f564c075683e5ba69339e25677db9cfbc7e0d1203`.
Each width applies to both native option orders and all queries in its arm.

Copy `transport_tokens.py`, `reader_tokens.py`, `run_transport_reader.py`,
`run_development_reader.py`, `transport_reader.sbatch` and
`READER_TRANSPORT_PROSPECT.md` to a fresh owner-only HPG stage. Copy the sealed
wire there as `transport-token-tape.private.json`. Bind the staged files in
`SOURCE.sha256`. The worker receives only the wire and the pinned native model
assets. It has no use for an answer key.

```sh
sbatch "${HPG_FLASH_ARGS[@]}" "$STAGE/transport_reader.sbatch" \
  "$STAGE" f3d92d7c621004bb7405887f564c075683e5ba69339e25677db9cfbc7e0d1203
```

The output `noaa-reader-transport-raw-scores.private.json` records two raw
FP32 margins under each key in `records[].margins`. The eight keys are formed
from `spaced_letter`, `spaced_literal`, `decimal_letter` and
`decimal_literal` followed by `.target_only` or `.full`.
Letter margins are B minus A in both orders. Literal margins follow the
displayed second token minus the first token. They are Yes minus No in the
first order and No minus Yes in the reverse order. The native literal token
IDs are `No=2822` and `Yes=9642`. In both vocabularies the graded semantic
order is No then Yes, followed by Yes then No. The owner can assign the
oriented sign from the sealed endpoints alone. The worker has no oriented
margins or correctness counts.

The CPU fixture uses a complete invented panel and the pinned Llama tokenizer.
It covers all 1,792 prompts, variable and fixed native token widths, both
literal continuations, ordered FP32 score differences and fail-closed
alterations of the wire or its rendered fields.

```sh
python3.11 -B fixture_transport_reader.py --tokenizer "$LLAMA_TOKENIZER_JSON" \
  --tokenizer-config "$LLAMA_TOKENIZER_CONFIG"
```
