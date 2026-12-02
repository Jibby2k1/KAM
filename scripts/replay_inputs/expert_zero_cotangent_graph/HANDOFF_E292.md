# E292 zero-cotangent experiment handoff

Local generated CPU controls passed six isolated cases, 10 deliberate wrong-removal/order checks, and 11 exact signed-zero, subnormal or cancellation witnesses. A separate CPU BF16 B4 training fixture completed three exact optimizer updates on both widths across stock, repeated stock, original fixed, last-layer-only, all-layer, observer and widened dot lanes. The final-layer zero fractions after the first update were 97.9167% for width 48 and 98.75% for width 80. The earlier layer was dense after the first update. The CPU fixture establishes an exactness and mechanism check. The registered B64 L4 admission and complete CUDA throughput remain pending.

The CUDA candidate uses a static device bitmask and sentinel 32 before the original stable sort, lower bounds and ordered fold. Its sort still consumes the full route count. The measured possibility is a shorter active fold despite the extra detection and packing launch. Whole graph timing includes those operations and paired input staging. All device data used here is generated.

## Pinned inputs

- Inherited E265 stage archive SHA-256 `4cb63c50d0f07ebb9cded6e9ad6d0f64cdd00a28e6e07372e4ab432bd45923e6`
- Inherited E265 stage manifest SHA-256 `c5136f9dd78cae61407571537fb5e2993d1bafbb119bb964d6a552f591de564f`
- Inherited E284 complete aggregate SHA-256 `d3b04385a7dbf8706db004b2247f1ff239ce81e0810740252a8b3cf1d7ffa75e`
- E292 lock SHA-256 `12fdb6fe940554187449b32cc34342ce0fad2ad83487b6b28b0f22a4ffc7350e`
- CPU lane aggregate SHA-256 `261723f5c30cfd0598b50bb77ce4406226b4725022609993701371d482bc9842`

## L4 admission and timing

Use fresh source and mode-0700 output directories. `STAGE` contains this overlay and `INHERITED` is the verified E265 source directory. The first submission uses one UF DSI NVIDIA L4 and writes an exact admission or a measured density stop.

```sh
sbatch --parsable "$STAGE/e292_l4.sbatch" "$STAGE" "$E292_STAGE_PIN" "$INHERITED" "$WORK" admit
```

The expected terminal is `$WORK/run-<job>-0/terminal.json`. Supply its SHA-256 to the independent collector and verify admission before launching timing. Use the pinned PyTorch 2.8.0 environment with the inherited source on `PYTHONPATH`.

```sh
export PYTHONPATH="$INHERITED:$INHERITED/scripts"
python -B "$STAGE/collect_e292.py" --admission "$ADMISSION" --admission-pin "$ADMISSION_PIN" \
  --lock-sha256 12fdb6fe940554187449b32cc34342ce0fad2ad83487b6b28b0f22a4ffc7350e \
  --output "$WORK/verified-admission.json"
```

A terminal of `sealed-l4-pass-admission` requires exact isolated CUDA controls, exact training at both widths, and at least 80% median and 75% minimum last-layer zero rows over all 16 audited graph updates at each width. The timing runner requires that exact checked admission terminal. A density stop is a measured stop with no timing promotion. A mismatch writes a separate sealed stop receipt.

```sh
sbatch --parsable --array=0-1%2 "$STAGE/e292_l4.sbatch" "$STAGE" "$E292_STAGE_PIN" \
  "$INHERITED" "$WORK" timing "$ADMISSION" "$ADMISSION_PIN"
```

Timing uses two slots in seed order and two balanced width orders. Supply timing terminals and their digests in slots 0 then 1. The verifier replays the generated tape commitment, measured layer counts, audited optimizer ages, paired arm permutations and all timing arithmetic.

```sh
python -B "$STAGE/collect_e292.py" --admission "$ADMISSION" --admission-pin "$ADMISSION_PIN" \
  --timing "$SLOT0_TERMINAL" "$SLOT1_TERMINAL" --timing-pin "$SLOT0_PIN" "$SLOT1_PIN" \
  --lock-sha256 12fdb6fe940554187449b32cc34342ce0fad2ad83487b6b28b0f22a4ffc7350e \
  --output "$WORK/verified-e292-aggregate.json"
```

No cluster action or GPU result is embedded in this source handoff. The compact E284 input is the previously verified aggregate profile receipt.
