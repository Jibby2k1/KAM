# E447 shape audit replay

Use Python 3.10 or later. The generated fixture replays exact synthetic scores and blind inputs. It rejects rehashed bad roster and token receipts, checks leading and trailing text, fences, repeated arrays, malformed outer groups, strict JSON, escaped brackets and finite numeric handling.

```sh
shasum -a 256 -c E447_SHAPE.sha256
python3 -B fixture_shape_e447.py | cmp - GENERATED_SHAPE_E447.safe.json
```

The owner-local production command reads exactly the sealed E436 receipt, its private predictions, and the original blind token input. All three must have mode 0600 and be owned by the current user. The output path must be new and absolute. The command prints only the aggregate's SHA-256 or a fixed error code.

```sh
python3 -B shape_e447.py \
  --stage-sha256 "$E447_SHAPE_STAGE_SHA" \
  --prediction-receipt "$E436_RECEIPT" \
  --prediction-receipt-sha256 bf9883798da2dd3dca4a1689cdedef22cc495c82e8ce479cf735b4bdac47f3f5 \
  --predictions "$E436_PRIVATE_PREDICTIONS" --blind-input "$E434_BLIND_INPUT" \
  --output "$NEW_E447_AGGREGATE"
```

The shape counts are overlapping and are not replacement accuracy. In particular, a found array can contain an incorrect operation, invalid operands, or an incorrect result. The exact original whole-text syntax fields preserve the distinction.
