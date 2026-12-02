"""Generated-only E232 RTX checks, with no native input or role path."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import os

from causal_e225 import check_e222, sha
from common import require, validate_public, write
from distal_geometry import build
from legacy_runner import peaks, runtime
from normalizer_e232 import HERE, setup, suite
from probe import timing_rows
from run_crossover import opened


E222_GPU_PIN = "9f34a56b2bf52be34ad9612737478db9caa2cced0091ac859a59935936ed87d7"
REGISTERED_WIDTHS = [(64, 1), (96, 2), (128, 2), (192, 1)]


def run(args):
    import torch

    torch.set_num_threads(1)
    start = monotonic()
    lock, rms_source, (cfg, _, e214, source, base, models, e222, e225_lock) = setup()
    require(args.e222_sha == E222_GPU_PIN and
            e225_lock["model"] == lock["model"] and cfg["batch"] == 8,
            "Wrong historical GPU prerequisite or generated assignment")
    prerequisite = check_e222(args.e222_receipt, E222_GPU_PIN, cfg, e214, source, e222, e225_lock)
    observed = runtime(torch, args.model_root, cfg, base)
    shapes = [(r["ceiling"], r["max_target_tokens"]) for r in validate_public(source, cfg)]
    require(shapes == REGISTERED_WIDTHS, "E225 fixed B8 shape receipt changed")
    by_width = {}
    def guard():
        memory = peaks(torch)
        require(monotonic() - start < lock["gpu_call_timeout_seconds"] and
                max(memory.values()) <= lock["allocator_cap_bytes"], "E232 generated resource cap failed")
        return memory

    with torch.inference_mode():
        guard()
        dec, pad, model_meta, load_s = opened(args, lock["model"], cfg, models)
        try:
            require(model_meta["adapter_sha256"] is None, "Generated E232 had a live adapter")
            for j, (width, target_width) in enumerate(shapes):
                guard()
                rows = timing_rows([(width + 1 - target_width, target_width)] * cfg["batch"],
                                   lock["b8_cohort_generated_seed"] + j)
                b = build(torch, rows, width, pad, "cuda")
                torch.cuda.synchronize()
                before = monotonic()
                _, report = suite(dec, b, e222["limits"])
                torch.cuda.synchronize()
                report["elapsed_s"] = monotonic() - before
                require(report["full_shape"] == [8, width] and report["target_steps"] == 8*target_width and
                        report["hidden_width"] == dec.model.config.hidden_size, "Generated all-predecessor shape changed")
                by_width[str(width)] = report
                guard()
        finally:
            dec.stack.close()
    all_pass = all(z["all_numeric_gates"] for z in by_width.values())
    digest = write(args.output, {
        "study": lock["study"], "status": "generated-qualified" if all_pass else "generated-precision-stop",
        "generated_only": True, "native_fill": None, "native_wire_available": False, "roles_available": False,
        "saved_hidden_or_logit_tensors": False, "checkpoint": lock["model"], "runtime": observed,
        "model_load_s": load_s, "proof_scope": "fixed late Norm and original stock head",
        "elapsed_s": monotonic() - start, "peak_device_bytes": guard(),
        "rms_source": rms_source, "protocol_sha256": sha(HERE / "PROTOCOL_E232.md"),
        "lock_sha256": sha(HERE / "LOCK_E232.json"),
        "source_pin_repair_sha256": sha(HERE / "SOURCE_PIN_REPAIR.md"), "e222_prerequisite": prerequisite,
        "by_width": by_width, "generated_all_raw_and_numeric_gates_passed": all_pass}, sync=True)
    print(digest, flush=True)
    if not all_pass:
        raise SystemExit(2)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("model-root", "e222-receipt", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--e222-sha", required=True)
    args = p.parse_args()
    os.umask(0o077)
    try:
        run(args)
    except (RuntimeError, ValueError, OSError) as error:
        if not args.output.exists():
            write(args.output, {"status": "generated-technical-stop", "error_type": type(error).__name__,
                                "native_fill": None, "native_wire_available": False, "roles_available": False,
                                "generated_all_raw_and_numeric_gates_passed": False}, sync=True)
        raise
