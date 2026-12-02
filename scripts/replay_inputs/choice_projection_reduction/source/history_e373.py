"""Reconstruct the count-only E355 stock replay commitments from pinned safe aggregates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from head_e355 import require
from projection_e355 import BATCHES, CANDIDATE_COUNTS, CANDIDATE_IDS, FAMILIES, LANES, SEED
from run_e355 import PROTOCOL, STUDY, canonical


PARENT_SHA = {
    "l4": "ba46b4d4b515d06a4c9316ff5e176b002b3bcb08e83dc4e019ce9ee51c843633",
    "rtx": "a5701fa0292dba65684bb6a5cecc8cd6ebda9bc4e8e905902c564e6cfc7a8007",
}
PROVENANCE = (
    "lm_head_shape", "lm_head_storage_dtype", "model_configuration_sha256", "model_index_sha256",
    "owning_shard_safetensors_header_sha256", "owning_shard_sha256",
    "only_lm_head_tensor_payload_decoded", "whole_owning_shard_streamed_for_digest",
)
METRICS = (
    "compared_values", "raw_BF16_bit_mismatch_count", "numeric_mismatch_count",
    "signed_zero_only_mismatch_count", "positive_delta_count", "negative_delta_count",
    "maximum_absolute_delta", "minimum_signed_delta", "maximum_signed_delta", "orders",
    "same_shape_alternative_repeat_exact", "stock_before_and_after_exact",
)


def extract(folder, device):
    path = folder / f"{device}-v1.safe.json"
    with path.open("rb") as stream:
        raw = stream.read((1024 << 10) + 1)
    require(0 < len(raw) <= (1024 << 10) and sha256(raw).hexdigest() == PARENT_SHA[device],
            "E355_safe_parent_sha256_mismatch")
    source = json.loads(raw)
    require(source["study"] == STUDY and source["protocol_sha256"] == PROTOCOL
            and source["generated_only"] is True and source["benchmark_text_activations_or_labels_opened"] is False
            and source["candidate_token_ids_ABCD"] == list(CANDIDATE_IDS)
            and source["generated_base_seed"] == SEED and source["generated_family_order"] == [list(x) for x in FAMILIES]
            and source["runtime"]["device"] == device and source["runtime"]["BF16_reduced_precision_reduction_setting"] is True
            and source["runtime"]["TF32_matmul_setting"] is False, "E355_safe_parent_scope_mismatch")
    row_digests = {}
    totals = {alt: 0 for alt in LANES[1:]}
    for k in CANDIDATE_COUNTS:
        for b in BATCHES:
            rows = source["candidate_count_and_batch"][str(k)][str(b)]["numerics"]
            require([(row["family"], row["scale"]) for row in rows] == list(FAMILIES), "E355_case_order_mismatch")
            digests = []
            for row in rows:
                comp = {alt: {metric: row["lanes"][alt][metric] for metric in METRICS} for alt in LANES[1:]}
                require(all(comp[alt]["compared_values"] == k * b for alt in LANES[1:]), "E355_case_denominator_mismatch")
                for alt in LANES[1:]:
                    totals[alt] += comp[alt]["raw_BF16_bit_mismatch_count"]
                digests.append(sha256(canonical(comp)).hexdigest())
            row_digests[f"{k}:{b}"] = digests
    require(all(v > 0 for v in totals.values()), "E355_original_geometry_miss_not_preserved")
    return {
        "parent_safe_aggregate_sha256": PARENT_SHA[device],
        "runtime": {name: source["runtime"][name] for name in ("device", "gpu", "torch", "cuda", "capability")},
        "model_and_owning_shard": {k: source["weight_provenance"][k] for k in PROVENANCE},
        "tokenizer_sha256": source["pinned_model"]["tokenizer_sha256"],
        "generated_input_hashes_by_batch": source["generated_input_hashes_in_family_order_by_batch"],
        "numerical_case_signature_sha256": row_digests,
        "total_parent_BF16_mismatches": totals,
    }


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--parent-safe-dir", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    report = {"study": "kam-e373-E355-count-ledger-v1", "contains_raw_activations_logits_or_labels": False,
              "comparison_signature_fields": list(METRICS), "devices": {dev: extract(args.parent_safe_dir, dev)
              for dev in PARENT_SHA}}
    with args.output.open("xb") as out:
        out.write(canonical(report))


if __name__ == "__main__":
    main()
