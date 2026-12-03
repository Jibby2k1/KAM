# Matching archived score updates by observed reference RMS

This diagnostic uses the authenticated, label-blind E615 fit-energy aggregate to choose four physical operating points. Each of two reference laws uses the original directional and ordinary RMS as anchors. An exact dyadic multiplier is rounded once and independently checked to match the relevant fit energy within the fixed relative RMS tolerance. The [operating points](operating-points.safe.json) are sealed before ConditionalQA score and support access.

The stable sorter and ranking comparisons act on exact rational combinations of the archived binary64 score endpoints. The original one-dose controls have to reproduce complete paired direction, raw reversal, ties, evidence recall, average precision and completion on the whole held bank. This is a repeated-panel sensitivity, with no new checkpoint, scoring model or learned dose. [Frozen protocol](PROSPECTIVE_E618.md)

## Verify and replay

Use Python 3.11 and the authenticated original NumPy dependency and E581/E588 source stages.

    shasum -a 256 -c E618_STAGE.sha256
    python3.11 -B fixture_e618.py | cmp - generated.safe.json

Keep score arrays and labels in their original owner storage. Supply the same private config used for the original E581 grade and the authenticated earlier fit-energy receipt. Each registered asset must match its frozen manifest. Use the 180-second and 2 GiB owner process limits.

    python3.11 -B owner_e618.py --stage-sha256 "$E618_PIN" --e615-fit "$E615_SAFE" \
      --e588-source "$E588_STAGE" --e588-stage-sha256 "$E588_PIN" --e581-stage "$E581_STAGE" \
      --e581-config "$ORIGINAL_GRADE_CONFIG" --e581-grade "$ORIGINAL_E581_GRADE" \
      --output "$FRESH_PRIVATE_OUTPUT"

The receipt reports aggregate rank and evidence metrics for all four anchors and the original comparison. It contains no source row, support set, score array or weight.
