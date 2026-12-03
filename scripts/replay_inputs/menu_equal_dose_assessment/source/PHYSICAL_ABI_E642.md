# E642 physical paired-dose worker

The E638 source prospect and registered constants are pinned byte-for-byte. The E642 worker inherits the E632 one-device runtime, forced MATH BF16 mask, exactly 68 original positions, fixed B8, layer 16 prehook, model registry and full-logit numerical canaries. The E632 assessment technical receipt was `3774be2ef189e6ec06c56b2a6d8bfb7f2b64b1132035cede1a023e15d9cf892b`. The same PyTorch 2.8.0+cu128, Transformers 5.14.0, tokenizers 0.22.2, and RTX PRO 6000 identities are enforced. E642's matcher and source roster are distinct.

The worker stages full captured host rectangles locally. A match receives only the two captured host rows, opposite-world host rows from the same layouts, and the shared two orthogonal maps for the absolute position. The selected six represented rows are rebuilt from their scalar contractions and compared bit for bit before study scoring. An independent exact check attests the intended direction, as well as the six-way common cap, actual dose ratio, sign alignment, original norm and paired no-op. Each hook then verifies the complete unedited 68-row input and all issued and off-band bits. The role recomputes the prospect's source-stratum hash order without owner keys. The engine stops before edited timing and study scores if the dose engagement gate fails. That stop includes the complete safe dose census.

The fixed 384 commissioning and 2,176 assessment forwards use the inherited exact call book. Commissioning returns baseline only. Timing separately records total and worst-family CPU preparation including exact verification. The inherited projection includes preparation inside the capture phase. The `projected_assessment_matching_s` diagnostic is `128*max_family_s`, before the outer 1.25. It is already inside the combined wall projection and must not be added a second time. Assessment also needs the original passing commissioning gate and a passing live engineering projection before scoring. See the prospect for hard wall and reserve caps.

## Command and outputs

Run from the combined stage with its `E642_STAGE.sha256`. The stage must pin both copied E632 source helpers and the three copied E638 prospect/matcher inputs alongside the independent E642 source and physical files. The CLI requires the exact E632 aggregate and the original ancestor/runtime paths. The output path must be fresh.

```sh
python3 -B source/run_e642.py --role commissioning \
  --worker "$blind_dir" --worker-sha256 "$blind_receipt_sha" \
  --source-sha256 "$e642_source_manifest_sha" --stage-sha256 "$combined_stage_sha" \
  --e568-source "$fixed_e568" --e500 "$fixed_e500" --parent "$fixed_original_parent" \
  --e632-safe "$pinned_e632_assessment_grade" --model "$registered_model" --output "$fresh_output"
```

For assessment set `--role assessment` and give `--commissioning-grade` and `--commissioning-grade-sha256`. Stock passes and exact custody are checked via the source helper. Physical input and output protocols expose no key argument.

On completion, `technical.safe.json`, `score.safe.json`, and `compact.private.npz` are the exact three output files. The only NPZ member is BF16-expanded `<f4` `menu_logits` of shape `[1|7,F,2,2,2,2,2]`. The axes, stable ascending menu token order and seven arm names are byte-compatible with E632. The score receipt pairs this payload with the independently pinned technical SHA and code/source ancestry. Worker success prints the SHA of `score.safe.json` only.

The two safe receipts share the E632 common contract with `study=kam-e642-menu-equal-dose-v1` and `e638_protocol_sha256`, `e638_registration_sha256`, `e632_safe_assessment_sha256` in place of the old ancestor fields. The technical receipt adds `matching_timing` and replaces `dose` with the exact E642 aggregate.

- `dose` records total, matched, zero-original-cap and renderer-miss pairs, by absolute coordinate and source stratum. The SHA of the opaque sequence of three-bit strata binds those per-stratum counts to the independently retained ordinal roster. Each coordinate contains `8F` groups and each stratum contains `112F/8` groups.
- `target_percent_counts` counts successful groups assigned to the four locked ratios. `checks` bind exactly six writes for each matching outcome and six no-op writes for each unmatched outcome. The outward-safe integers are ceiling of `1e9*max(E_hi/E_lo)` and floor of `1e9*min(cosine²)`, with positive alignment checked before reduction. They use squared quantities. The exact required bounds are `1020100000` and `960400000`, respectively.
- `by_layout_position` records the occupying fragment and per-direction moments for original active norm, issued norm, applied alpha, direction cosine and radial dot. Norm, alpha and radial moments include the matching misses as issued zero when applicable. Direction cosine is defined and summarized only for positively matched writes. The checksum covers the opaque pairing order, original BF16 host bits, transforms, statuses, selected scalars and issued bits. It releases none of those arrays.

## Generated numerical replay

```sh
shasum -a 256 -c E642_PHYSICAL.sha256
python3 -B fixture_physical_e642.py > /tmp/e642-physical-replay.json
cmp physical-generated.safe.json /tmp/e642-physical-replay.json
```

The generated fixture runs full CPU BF16 preparation and the actual hook logic against mock tensors, checks issued norms independently with exact fractions, and exercises both complete mock physical role schedules. It also checks that engagement can fail separately by coordinate or stratum, checks bad captured host and written target bits, and verifies one-member score archives. The fixture uses no GPU or model files.
