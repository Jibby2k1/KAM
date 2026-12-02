"""Admit one exact NVIDIA L4 to the otherwise unchanged E207 runner."""
import runpy

import legacy_runner
from common import require


_original_runtime = legacy_runner.runtime


def l4_runtime(torch, root, cfg, source):
    require(cfg["runtime"]["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "Inherited hardware condition changed")
    updated = {**cfg, "runtime": {**cfg["runtime"], "gpu": "NVIDIA L4"}}
    observed = _original_runtime(torch, root, updated, source)
    require(torch.cuda.get_device_properties(0).total_memory >= 22 * 2**30, "Wrong admitted L4 capacity")
    return observed


if __name__ == "__main__":
    legacy_runner.runtime = l4_runtime
    try:
        runpy.run_module("run_fixed_projection", run_name="__main__")
    finally:
        legacy_runner.runtime = _original_runtime
