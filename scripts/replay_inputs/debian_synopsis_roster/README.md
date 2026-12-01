# Signed Debian synopsis eligibility

The audit joins the frozen fit and development roster to its two adjacent signed `sid/main/amd64` catalogs. Each accepted target has a nonempty short `Description` that is byte-identical across the transition and uniquely identifies a package under exact normalization in each full catalog. The cue has at least four words, lacks the complete normalized package and source names, and omits the complete before and after binary and source Version spellings. Digit-free and name-substring filters are reported separately. The scope follows actual `Architecture: amd64` records.

These checks establish stability and exact lexical uniqueness for the intact signed synopsis. They give a deterministic normalized-lookup reference for this input representation. Semantic disambiguation, paraphrases, and partial identifier or version clues need independently qualified language tests.

Fit and development retained 366 and 749 eligible targets. The verified role-disjoint witness subset contained 58 and 119 cases. Enforcing disjoint effective capture endpoints reduced those maxima to 40 and 73 across three and two blocks. Each phase still formed one conservative dependency component. The counts describe source eligibility and dependency structure.

## Verify the public receipt

```sh
python3 -B scripts/replay_inputs/debian_synopsis_roster/verify_receipt.py
```

Add `--canonical-inputs PRIVATE_DIRECTORY` to verify the `fit-inputs.jsonl.gz` and `development-inputs.jsonl.gz` streams against the public canonical decompressed JSONL digests and counts. Repeat that option for independently located copies. The verifier consumes the two input streams only and reports a single aggregate verification status. The compressed bytes may differ when the canonical streams match.

## Reproduce the exact aggregate in private scratch

The original runner requires Python 3.11 with `lzma` and the verified private inputs listed below. It checks the exact archived compressed object fingerprints and both canonical stream lineages.

| Variable | Required private files |
| --- | --- |
| `ARCHIVE_CACHE` | Registered `plan.json`, `main-qualification.json`, `bounded-fetch-ledger.json`, `snapshots/signed-budget.json`, and the signed `indexes/<sha256>.xz` objects selected by the fit and development roster. |
| `MATERIALIZED` | Original fit/development `aggregate-receipt.json` with SHA-256 `6fbe7545…`, its `readback-receipt.json` with SHA-256 `4f12fd17…`, and the two original `*-inputs.jsonl.gz` streams. |
| `SCORER_SIDECAR` | Verified private `aggregate-receipt.json` with SHA-256 `dd6c6a4c…` and the digest-pinned fit and development `*-scorer-sidecar.jsonl.gz` files. |
| `SIDECAR_REPLAY` | The verified independent replay used to build that sidecar, with `replay-verification.json` at SHA-256 `65ed1c68…`, `fit-development/aggregate-receipt.json` at `2bb58163…`, and the replayed fit/development input streams. |

The sidecar was recreated from the registered source-component coalescing and the independently materialized fit/development episodes. The original coalescing uses the signed Source projections for all registered windows to preserve role exclusions. This synopsis replay consumes the existing verified sidecar and preserves those component assignments. It opens signed binary package catalogs and input rows only in fit and development. [Signed audit and private replay layout](../debian_snapshot_audit/README.md)

Run from the repository root with the four variables pointing to the pinned private directories.

```sh
umask 077
work=$(mktemp -d)
python3.11 -B scripts/replay_inputs/debian_synopsis_roster/roster_synopsis.py \
  --archives "$ARCHIVE_CACHE" \
  --materialized "$MATERIALIZED" \
  --public-receipt results/general_benchmarks_evidence_loss/ld-debian-snapshot-fit-development-materialization.json \
  --sidecar "$SCORER_SIDECAR" \
  --sidecar-replay "$SIDECAR_REPLAY" \
  --output "$work/synopsis-aggregate.json"
cmp "$work/synopsis-aggregate.json" \
  results/general_benchmarks_evidence_loss/ld-debian-synopsis-roster-summary.json
```

The public aggregate contains counts, gate flags, and artifact-level SHA-256 commitments. Synopsis text, case and group identifiers, and source rows stay in their private input files.
