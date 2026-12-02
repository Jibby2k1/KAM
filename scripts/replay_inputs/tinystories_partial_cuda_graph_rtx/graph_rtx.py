"""Re-run the exact E244 generated graph comparison on the RTX device."""

from argparse import ArgumentParser
from pathlib import Path

import partial_graph as baseline
from source_qualify import digest, require


DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
L4_RECEIPT = "360bb6bac81ef540365c01701d7422ed9ef0a2559cf1a7da720938d43c2f3de5"


def main(args):
    original_locks, original_write = baseline.locks, baseline.write
    require(digest(Path(baseline.__file__)) == args.e244_reader_sha256, "E244 comparison source changed")

    def rtx_locks(pin):
        lock, cfg = original_locks(pin)
        require(cfg["timing"]["gpu"] == "NVIDIA L4", "unexpected inherited device")
        return lock, {**cfg, "timing": {**cfg["timing"], "gpu": DEVICE}}

    def rtx_write(path, result):
        require(result["runtime"]["gpu"] == DEVICE and result["generated_only"] is True, "wrong device scope")
        updated = {**result, "study": "kam-e246-partial-cuda-graph-rtx-generated",
                   "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")),
                   "inherited_e244_protocol_sha256": result["protocol_sha256"],
                   "inherited_e244_source_sha256": args.e244_reader_sha256,
                   "inherited_l4_aggregate_sha256": L4_RECEIPT}
        return original_write(path, updated)

    baseline.locks = rtx_locks
    baseline.write = rtx_write
    try:
        baseline.main(args)
    finally:
        baseline.locks = original_locks
        baseline.write = original_write


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit-lock", required=True)
    parser.add_argument("--e244-reader-sha256", required=True)
    for name in ("history", "ld02", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
