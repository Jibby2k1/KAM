"""Run the exact inherited E192 protocol with a single admitted NVIDIA L4."""
import runpy

import legacy_runner
from common import require


original_runtime = legacy_runner.runtime


def l4_runtime(torch, root, cfg, source):
    require(cfg["runtime"]["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "Unexpected inherited GPU admission")
    replacement = {**cfg, "runtime": {**cfg["runtime"], "gpu": "NVIDIA L4"}}
    observed = original_runtime(torch, root, replacement, source)
    require(torch.cuda.get_device_properties(0).total_memory >= 22 * 2**30,
            "L4 does not have the registered physical device capacity")
    return observed


if __name__ == "__main__":
    legacy_runner.runtime = l4_runtime
    try:
        runpy.run_module("run_projection", run_name="__main__")
    finally:
        legacy_runner.runtime = original_runtime
