# Outcome-free Native NQ dose diagnostics

The geometry reducer consumes only BF16 activation banks provided by an independently authorized and checked geometry worker. The protocol is `nq_source_matched_dose/PROTOCOL.md`, SHA-256 `41642a5d5fa6cedd1cf43d114d4a4090fa185d1a19b503213a1bdff2315244d1`. The code binds the original crossed-source result `df861528b8b3947a9b558e1244d24a01bd9a3b9578d9e044a8a4e80cf986c98a` as a predecessor. It does not deserialize that result, case wires or native scores. The separate native worker must authenticate the actual prior roles, engineering-only handoff, state and archive and all exact BF16 corner/placement controls. The helper's SHA should be independently pinned to the fixed global earliest-grid tie implementation before creating a production receipt.

## Seed API

The seed API is in `summarize_feasibility.py`. Call `summarize_seed(records, seed, protocol_sha256=..., role_sha256=..., helper_sha256=...)`. The `role_sha256` is the identical independently authenticated engineering-role digest in every seed. The function verifies the actual helper's bytes. The calling stage independently verifies the protocol bytes and original role against its supplied commitments.

`records` is the original ordered list of 16 dictionaries with `id`, `width`, and `banks`. Each `id` is an opaque 64-lowercase-hex case handle and `width` is the original prompt width. Keep the first eight articles at 2K–4K and the last eight at 4K–8K. The bank structure is `banks[arm][age][bank][host]` with two arms `top4-linear` and `top4-silu`, integer ages `64` and `256`, banks `W` and `C`, hosts `removed` and `sham`. Each leaf has exactly `stock`, `x` and `u` captured BF16 arrays on one device, shaped either `[rows,4096]` or `[1,rows,4096]`. All banks of one article share shape. An alternate `hidden` argument exists for generated fixtures.

The common target is 3/8 and 3/4 of the minimum represented endpoint RMS over all 32 rays. The helper matches each Frobenius target after multiplying the common RMS by the square root of the row count. The seed report checks positive represented movement, every RMS error within 7.5%, every own-ray cosine at least .95, and different low and high BF16 words. Candidate activation coordinates can themselves be negative or zero. A zero full displacement blocks common targets and stays in the denominator. Same-dose X and U words can coincide and are counted descriptively. Direction cosines, radial cosines, neighboring bracket distances and lower plateau index spans are descriptive and carry no advance condition beyond the stated screen. Setting `within_state_minimum_diagnostic=True` asks for an optional same-state-only analysis with the same fixed fractions, computed from the state's own minimum. It does not change primary feasibility.

The result is `(private, safe)`. Use `reduce_feasibility.write_once()` to emit canonical JSON with mode 0600, save the independently recorded SHA-256 for both files, and retain the private result in owner custody. The private result has case handles, widths, first failure, booleans, and technical counts. It retains no activation tensors. The safe result has pooled geometry distributions, aggregate failure counts by axis, exact source commitments, and the private digest. The signed alignment of X and U or of each to its host is a descriptive physical quantity.

## Three-seed aggregate

```sh
python3.11 -B reduce_feasibility.py \
  --protocol "$protocol" --protocol-sha256 "$protocol_sha" \
  --role-sha256 "$exact_engineering_role_sha" --helper-sha256 "$fixed_helper_sha" \
  --report 731201 "$first_private" "$first_private_sha" "$first_safe" "$first_safe_sha" \
  --report 731211 "$second_private" "$second_private_sha" "$second_safe" "$second_safe_sha" \
  --report 731221 "$third_private" "$third_private_sha" "$third_safe" "$third_safe_sha" \
  --out "$new_private_output_directory/pooled.safe.json"
```

The reducer uses Python standard library only. It authenticates all bytes and exact case/width order, independently repeats the private count and band rollups, and intersects pass sets. Advance requires 12/16 overall and at least 6/8 in each width band. Per-fit detailed geometry remains in authenticated aggregate receipts. The pooled result has no case IDs, activation values, profile rows or answer outputs. Source or file integrity failures leave no result. A completed scientific capacity miss has a valid safe receipt and a false `geometry_advance` flag.

## Generated replay

```sh
cd "$kam_checkout/scripts/replay_inputs/nq_source_matched_dose"
  python3.11 -B -W error fixture_feasibility.py
```

The generated tensors cover both batch shapes, zero endpoints, unrepresentable low doses, nonfinite endpoints, same X/U issued words, optional within-state counts, wrong helper pin, rehashed mismatched widths, a scientific width-gate miss despite meeting the pooled count, and immutable output. No native model, case or score is opened.
