"""Read fixed installed CUDA release assets. No device probing or network."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from verify_e342 import Stop, require
from verify_e366 import save
from verify_e372 import MODES, STUDY


MARKERS = (
    b"CUpti_GraphData", b"CUpti_ResourceData", b"resourceDescriptor",
    b"CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED", b"originalNode", b"originalGraph",
    b"CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED", b"graphExec",
)


def pin(path, cap):
    with path.open("rb") as stream:
        data = stream.read(cap + 1)
    require(0 < len(data) <= cap, "toolchain-artifact-size")
    return sha256(data).hexdigest(), data


def metadata(root, include, library, version, mode):
    root = root.resolve()
    includes = [root / "targets/x86_64-linux/include", root / "include"]
    driver = next((folder / "cuda.h" for folder in includes if (folder / "cuda.h").is_file()), None)
    require(driver is not None, "cuda-driver-header-missing")
    version_pin, nvcc_version = pin(version, 4096)
    expected = b"12.8" if mode == "clone128" else b"13.4"
    require(re.search(rb"release " + re.escape(expected) + rb"(?:,|\s|$)", nvcc_version),
            "nvcc-minor-version-mismatch")
    callback_pin, callback_header = pin(include / "cupti_callbacks.h", 4 << 20)
    activity_pin, activity_header = pin(include / "cupti_activity.h", 4 << 20)
    version_header_pin, _ = pin(include / "cupti_version.h", 1 << 20)
    driver_header_pin, _ = pin(driver, 4 << 20)
    require(all(token in callback_header for token in (MARKERS[0], MARKERS[3], MARKERS[6])),
            "typed-callback-header-missing")
    expected_fields = (b"CUpti_ActivityKernel9", b"CUpti_ActivityMemcpy6") if mode == "clone128" else (
        b"CUpti_ActivityKernel13", b"CUpti_ActivityMemcpy7", b"sourceGraphId", b"sourceGraphNodeId")
    require(all(token in activity_header for token in expected_fields), "expected-activity-schema-missing")
    lib_pin, _ = pin(library, 128 << 20)
    possible = [root / p for p in ("extras/CUPTI/samples/cuda_graphs_trace",
                                  "samples/cuda_graphs_trace",
                                  "targets/x86_64-linux/samples/cuda_graphs_trace")]
    sample_dirs = [folder for folder in possible if folder.is_dir()]
    sample_sources = []
    if len(sample_dirs) == 1:
        sample_sources = [p for p in sorted(sample_dirs[0].iterdir())
                          if p.is_file() and p.suffix in {".cu", ".cpp", ".h", ".hpp"}]
    require(len(sample_sources) <= 16, "publisher-sample-source-count")
    sample_commitments = []
    markers = [False] * len(MARKERS)
    for path in sample_sources:
        checksum, data = pin(path, 1 << 20)
        sample_commitments.append(checksum)
        markers = [a or marker in data for a, marker in zip(markers, MARKERS)]
    return {
        "study": STUDY, "mode": mode, "generated_only": True, "gpu_probed": False,
        "official_toolchain_inventory_valid": True, "cuda_runtime_expected": MODES[mode],
        "compiler_version_sha256": version_pin, "cuda_driver_header_sha256": driver_header_pin,
        "cupti_activity_header_sha256": activity_pin, "cupti_callback_header_sha256": callback_pin,
        "cupti_version_header_sha256": version_header_pin, "cupti_library_sha256": lib_pin,
        "installed_vendor_sample_source_count": len(sample_commitments),
        "installed_vendor_sample_source_sha256": sorted(sample_commitments),
        "installed_vendor_sample_literal_markers": {
            token.decode("ascii"): value for token, value in zip(MARKERS, markers)
        },
        "installed_sample_marker_scan_authenticates_payload": False,
    }


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--mode", choices=tuple(MODES), required=True)
    for name in ("root", "include", "library", "version", "output"):
        arg.add_argument("--" + name, type=Path, required=True)
    args = arg.parse_args()
    try:
        report = metadata(args.root, args.include, args.library, args.version, args.mode)
    except (Stop, OSError, ValueError) as failure:
        report = {
            "study": STUDY, "mode": args.mode, "generated_only": True, "gpu_probed": False,
            "official_toolchain_inventory_valid": False,
            "reason": str(failure) if isinstance(failure, Stop) else "toolchain-artifact-unreadable",
        }
    save(args.output, report)
    return 0 if report["official_toolchain_inventory_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
