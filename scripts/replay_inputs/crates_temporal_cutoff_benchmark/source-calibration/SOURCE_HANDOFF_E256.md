# E256 offline replay and calibration-only controls

The sealed E253 data and E250 identity roster enter as separate owner-only inputs. The E256 replay authenticates the entire source-code manifest, both source receipts, the complete transport ledger, all 216 HTTP response bodies, and the original private roster digest before structural interpretation. It opens zero network or transport routes. Use only the original E253 source bodies and E250 sealed roster. The renderer keeps no case-level native file. Trace atom and count attestations stay exact. This workflow is retrospective over observed retained source, without historical availability claims.

```sh
python3.11 -B fixture_e256.py
python3.11 -B e256_benchmark.py \
  --stage "$E253_VERIFIED_SOURCE_CODE" \
  --capture "$E253_OWNER_ONLY_NATIVE_CAPTURE" \
  --roster "$E250_OWNER_ONLY_SEALED_ROSTER" \
  --output "$FRESH_PRIVATE_AGGREGATE"
```

The default command runs independent typed source and evidence checks. The separately prespecified `--calibration-baselines` switch adds only calibration aggregate comparisons. The program has no command for held lexical/model scoring or held prompt release. Under a future authorized held evaluation, implement and verify that separate custody gate before exposing the held evidence. This initial source gate can report maximum table bytes and native distractor count while all case-level outputs stay closed.
