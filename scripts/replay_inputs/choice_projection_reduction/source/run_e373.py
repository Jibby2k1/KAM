"""Owner-only generated BF16 reduction diagnostic on the pinned E355 operator and head."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from head_e355 import HEAD_SHAPE, MODEL_ID, PARENT_E314_STAGE_SHA, REGISTRY_SHA, REVISION, is_sha
from head_e355 import load_head, parse, pin_metadata, require, verify_registry
from history_e373 import PARENT_SHA, PROVENANCE
from projection_e355 import BATCHES, CANDIDATE_COUNTS, CANDIDATE_IDS, FAMILIES, MAX_GPU_BYTES, MAX_RUN_S, SEED
from projection_e355 import make_states, pack, same_bits
from reduction_e373 import FRESH_SEED, MODES, PANEL_NAMES, classify, fresh_states, grade_cell
from reduction_e373 import historical_signature, observe_case, reduction_sweep, totals
from run_e355 import RUNTIMES, authenticate_runtime, canonical, check_envelope, fingerprint, verify_token_vocabulary


HERE = Path(__file__).resolve().parent
STUDY = "kam-e373-BF16-reduction-projection-isolation-v1"
PROTOCOL = "f62c14460fee5eeae7f4429868ff8e9122b7a260b7c496f459eca0e0cd47100d"
HISTORY = "846098050a81e9d41235a79abcae1bd23b0b2acd9049cccb2b073317e738132e"


def check_local_fixture(path, digest):
    receipt = parse(pin_metadata(path, digest))
    require(receipt == {"study": STUDY, "protocol_sha256": PROTOCOL, "generated_only": True,
                        "native_weights_and_benchmark_inputs_opened": False,
                        "original_E355_CPU_regression_passed": True, "checks": 6},
            "frozen_generated_reviewer_fixture_changed")


def lock_history(device, runtime):
    report = parse(pin_metadata(HERE / "HISTORY_E355.safe.json", HISTORY, cap=128 << 10))
    require(report.get("study") == "kam-e373-E355-count-ledger-v1"
            and report.get("contains_raw_activations_logits_or_labels") is False,
            "frozen_history_receipt_scope")
    entry = report["devices"][device]
    require(entry["parent_safe_aggregate_sha256"] == PARENT_SHA[device]
            and all(runtime[metric] == value for metric, value in entry["runtime"].items()),
            "frozen_runtime_or_predecessor_ledger_identity")
    return entry


def gpu_panel(torch, weight, expected_original_hashes):
    xy = weight.index_select(0, torch.tensor(CANDIDATE_IDS[:2], device="cuda")).cpu()
    cpu = {
        "original": {b: make_states(torch, b, weight.shape[1], xy) for b in BATCHES},
        "fresh": {b: fresh_states(torch, b, weight.shape[1], xy) for b in BATCHES},
    }
    digests = {name: {str(b): [fingerprint(x, torch) for x in cells.values()]
                     for b, cells in group.items()} for name, group in cpu.items()}
    require(digests["original"] == expected_original_hashes, "exact_original_E355_CPU_input_hashes_changed")
    require(all(old[i] != digests["fresh"][batch][i] for batch, old in digests["original"].items()
                for i, (family, _) in enumerate(FAMILIES) if family in {"random", "factorized"}),
            "fresh_dense_generation_reuses_original_inputs")
    gpu = {name: {b: {key: x.to("cuda", non_blocking=False) for key, x in cells.items()}
                  for b, cells in group.items()} for name, group in cpu.items()}
    require(all(same_bits(torch, gpu[name][b][key].cpu(), x) for name, group in cpu.items()
                for b, cells in group.items() for key, x in cells.items()), "cuda_input_transfer_changed_bits")
    return gpu, digests


def run(args, torch, start):
    require(sha256((HERE / "PROSPECTIVE_E373.md").read_bytes()).hexdigest() == PROTOCOL, "frozen_e373_protocol_changed")
    check_local_fixture(HERE / "GENERATED_E373.safe.json", args.fixture_sha256)
    runtime = authenticate_runtime(torch, args.device)
    require(runtime["BF16_reduced_precision_reduction_setting"] is True and runtime["TF32_matmul_setting"] is False,
            "expected_original_stock_math_settings")
    historical = lock_history(args.device, runtime)
    preferred = torch.backends.cuda.preferred_blas_library()
    base = args.model_root / "model"
    pins = verify_registry(args.e314_stage)
    token_ids = verify_token_vocabulary(base / "tokenizer.json", pins["tokenizer.json"])
    require(pins["tokenizer.json"] == historical["tokenizer_sha256"], "exact_original_tokenizer_pin_changed")
    torch.cuda.reset_peak_memory_stats()
    weight, provenance = load_head(torch, base, pins, device="cuda", shape=HEAD_SHAPE)
    require({key: provenance[key] for key in PROVENANCE} == historical["model_and_owning_shard"],
            "exact_original_Llama_head_provenance_changed")
    check_envelope(torch, start)
    panels, panel_pins = gpu_panel(torch, weight, historical["generated_input_hashes_by_batch"])
    geometry = [(name, count, batch, i, family, scale) for name in PANEL_NAMES
                for count in CANDIDATE_COUNTS for batch in BATCHES for i, (family, scale) in enumerate(FAMILIES)]
    packs = {}
    pack_receipts = {}
    for count in CANDIDATE_COUNTS:
        packs[count], metadata = pack(torch, weight, CANDIDATE_IDS[:count], synchronize=torch.cuda.synchronize)
        pack_receipts[str(count)] = {key: metadata[key] for key in (
            "original_token_ids", "padded_mod128_rows", "prepacked_selected_weight_bit_identity",
            "other_padded_rows_positive_zero")}

    def run_block(mode):
        values = {}
        for name, count, batch, index, family, scale in geometry:
            if not index:
                check_envelope(torch, start)
            x = panels[name][batch][family, scale]
            values[(name, count, batch, index)] = observe_case(torch, x, weight, packs[count])
        require(torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cuda.preferred_blas_library() == preferred,
                "nonregistered_BLAS_runtime_setting_drift")
        return values

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        blocks = reduction_sweep(torch.backends.cuda.matmul, torch.cuda.synchronize, run_block)

    rows = []
    for name, count, batch, index, family, scale in geometry:
        key = (name, count, batch, index)
        cell = {mode: blocks[mode][key][0] for mode in MODES}
        history_ok = None
        if name == "original":
            on_diagnostic = historical_signature(blocks["on_initial"][key][1])
            digest = sha256(canonical(on_diagnostic)).hexdigest()
            history_ok = digest == historical["numerical_case_signature_sha256"][f"{count}:{batch}"][index]
        rows.append({"panel": name, "choice_count": count, "batch": batch, "family": family, "scale": scale,
                     "in_mode_repeats_exact": {mode: blocks[mode][key][2] for mode in MODES},
                     "original_E355_on_signature_exact": history_ok, "contrasts": grade_cell(torch, cell)})
    require(len(rows) == 312, "generated_cartesian_geometry_incomplete")
    all_metrics = totals(row["contrasts"] for row in rows)
    per_panel = {name: totals(row["contrasts"] for row in rows if row["panel"] == name) for name in PANEL_NAMES}
    original_matches = sum(row["original_E355_on_signature_exact"] is True for row in rows)
    original_seen = sum(row["original_E355_on_signature_exact"] is not None for row in rows)
    stable = all(all(r["in_mode_repeats_exact"].values()) for r in rows)
    peak = check_envelope(torch, start)
    decision = classify(all_metrics, stable, original_matches == original_seen == 156)
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "generated_only": True,
        "checkpoint_registry_sha256": REGISTRY_SHA, "parent_E314_stage_sha256": PARENT_E314_STAGE_SHA,
        "cpu_fixture_sha256": args.fixture_sha256, "parent_E355": {
            "aggregate_sha256": historical["parent_safe_aggregate_sha256"], "count_ledger_sha256": HISTORY,
            "known_original_BF16_mismatches": historical["total_parent_BF16_mismatches"],
            "current_on_exact_count_ledger_cells": original_matches, "eligible_original_cells": original_seen,
            "exposes_historical_raw_logits": False,
        },
        "runtime": {**runtime, "preferred_blas": str(preferred), "reduction_sequence_verified": [True, False, True]},
        "pinned_model": {"model_id": MODEL_ID, "revision": REVISION, "tokenizer_sha256": pins["tokenizer.json"]},
        "weight_provenance": provenance, "packing": pack_receipts, "candidate_token_ids_ABCD": token_ids,
        "input": {"original_seed": SEED, "fresh_seed": FRESH_SEED, "generated_hashes": panel_pins,
                  "batches": BATCHES, "choices": CANDIDATE_COUNTS, "families": FAMILIES,
                  "complete_shape_panel_cells": len(rows), "BF16_hidden_shape": [None, 1, HEAD_SHAPE[1]]},
        "pooled_contrasts": all_metrics, "panel_contrasts": per_panel, "case_count_only_contrasts": rows,
        "decision": decision, "resource": {"allocator_high_water": peak, "application_wall_s": perf_counter() - start,
                    "allocator_high_water_limit": MAX_GPU_BYTES, "application_wall_limit_s": MAX_RUN_S},
        "benchmarks_labels_and_native_activations_opened": False,
        "only_authentic_native_output_head_decoded": True, "raw_generated_states_or_logits_exported": False,
        "operator_latency_measured": False, "fp32_assay_included": False,
    }


def main():
    import torch

    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--e314-stage", type=Path, required=True)
    arg.add_argument("--model-root", type=Path, required=True)
    arg.add_argument("--device", choices=tuple(RUNTIMES), required=True)
    arg.add_argument("--fixture-sha256", required=True)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    require(is_sha(args.fixture_sha256) and args.output.parent.is_dir() and not args.output.exists()
            and not args.output.is_symlink(), "unavailable_fresh_owner_output_or_fixture_pin")
    torch.set_num_threads(1)
    report = run(args, torch, perf_counter())
    with args.output.open("xb") as out:
        out.write(canonical(report))


if __name__ == "__main__":
    main()
