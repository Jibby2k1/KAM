# E389 TimeDial source handoff

The archive extracts under stage-v1/. The owner verifies the manifest against its independent SHA-256 and then the local tokenizer fixture. The fixture reads no author rows.

    shasum -a 256 -c E389_SOURCE_STAGE.sha256
    python3.11 -B fixture_project_e389.py --tokenizer /absolute/pinned-llama/tokenizer

Use local Python 3.11 and tokenizers 0.22.2. On the current owner workstation the immutable original tokenizer is at /private/tmp/kam-day-nov30/llama-tokenizer/model. The fixture was replayed using the existing pydeps in /private/tmp/kam-dec01/drop-scalar-benchmark-prospective/pydeps.

The exact author acquisition policy and object hash are in the pinned source lock. This stage reads only the separately authorized owner copy of the exact Git object, with owner-only permissions and no symlink. It does not perform the acquisition itself. For the approved noncommercial study, carry the publisher attribution and dataset license with the private compute transfer as described in the prospect.

    python3.11 -B project_e389.py \
      --input /absolute/owner-only/author-object.json \
      --tokenizer /absolute/pinned-llama/tokenizer \
      --output /absolute/fresh/owner-directory \
      --authorization authorized-owner-E389-TimeDial-noncommercial-blind-projection

The projector prints the local custody receipt SHA-256. Keep owner-private/grade-key.private.json and owner-private/custody.private.json local. Transfer only the authorized numeric files reader-stage/blind-wire.json and reader-stage/reader-receipt.json to the approved compute tenancy. The source safe receipt contains provenance and denominator only. The cluster receipt matches the inherited E380 numeric field layout, with source lock and Git blob pins added. Geometry contains occupied cells in mode × width order.

The native response order is ordinal then full-native, full-mirror, hide-native and hide-mirror. Numerical margins are four A–D values per row as delivered by the frozen reader. After all seven reader seals, the owner reverses the half-turn mirror before ranking. Stable ties choose the lower canonical randomized candidate index. [Exact source](SOURCE_LOCK_E389.json) · [Frozen inference and grade rules](PROSPECTIVE_E389.md)
