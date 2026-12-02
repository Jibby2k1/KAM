# Custodian handoff for E358

Run in the existing E342 custody host with Python 3 and the immutable E342 stage directory. CUDA, a scheduler allocation, and any transfer of original private wires are unnecessary. Write to a fresh owner-only folder. Preserve the original job output.

Set `e342_stage` to the original extracted stage and `e342_run` to the existing private 53815700 output with `control.private.tsv`, `trace.private.tsv`, and `aggregate.json`. Set `e358_stage` to this package and `e358_out` to a fresh folder. Pin the original two wire hashes in the owner record once. Those pins identify the copies available when the diagnostic starts. The generated original E342 stop hash authenticates the expected artifact but provides no commitment to the E342 wires by itself.

```bash
umask 077
mkdir "$e358_out"
cd "$e358_stage"
sha256sum -c E358_STAGE.sha256
python3 -B fixture_e358.py "$e342_stage"
trace_pin=$(sha256sum "$e342_run/trace.private.tsv" | cut -d' ' -f1)
control_pin=$(sha256sum "$e342_run/control.private.tsv" | cut -d' ' -f1)
printf '%s\n%s\n' "$trace_pin" "$control_pin" > "$e358_out/wire-pins.private.txt"
python3 -B verify_e358.py \
  --original-stage "$e342_stage" --trace "$e342_run/trace.private.tsv" \
  --trace-sha256 "$trace_pin" seal-domain --output "$e358_out/executable-domain.private.json"
domain_pin=$(sha256sum "$e358_out/executable-domain.private.json" | cut -d' ' -f1)
printf '%s\n' "$domain_pin" > "$e358_out/domain-pin.private.txt"
python3 -B verify_e358.py \
  --original-stage "$e342_stage" --trace "$e342_run/trace.private.tsv" \
  --trace-sha256 "$trace_pin" verify \
  --control "$e342_run/control.private.tsv" --control-sha256 "$control_pin" \
  --domain "$e358_out/executable-domain.private.json" --domain-sha256 "$domain_pin" \
  --parent-stop "$e342_run/aggregate.json" --output "$e358_out/diagnostic.safe.json"
```

The `diagnostic.safe.json` report carries only scoped booleans and unavailable check markers. Keep original wires, original byte pins and the domain seal inside custody. Original E342 stage digest `47a1eafe244b2bd8437a6a03e5636fe3e41516f255c6e2e280b6ec5950f8a0ac`.
