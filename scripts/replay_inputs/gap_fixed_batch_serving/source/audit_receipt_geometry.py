"""Audit timing nesting, tail sizes and the only finite BF16 numeric equality alias."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import copysign, isfinite
from pathlib import Path


def check(test, message):
    if not test:
        raise ValueError(message)


def load(path, pin):
    content = path.read_bytes()
    check(sha256(content).hexdigest() == pin, "receipt hash mismatch")
    return json.loads(content)


def report(row):
    summary = {}
    for count, result in row["batches"].items():
        sizes = defaultdict(list)
        zero = negative_zero = comparisons = inverted = 0
        largest_excess = 0.0
        for block in result["work_units"]:
            sizes[block["width"]].append(block["items"])
            for route in block["paths"].values():
                for _, _, raw in route["predictions"]:
                    for fields in raw:
                        for value in fields:
                            check(isfinite(value), "nonfinite score")
                            zero += value == 0.0
                            negative_zero += value == 0.0 and copysign(1.0, value) < 0
                for x in route["timing"]:
                    comparisons += 1
                    excess = x["prefill_s"] - x["host_s"]
                    inverted += excess > 0
                    largest_excess = max(largest_excess, excess)
        check(all(group[:-1] == [int(count)] * (len(group) - 1) and 0 < group[-1] <= int(count)
                  for group in sizes.values()), "non-final partial batch")
        summary[count] = {
            "frozen_nesting_comparisons": comparisons,
            "prefill_above_host": inverted,
            "max_excess_s": largest_excess,
            "exact_full_chunks_except_one_tail_per_width": True,
            "initial_label_logit_zeros": zero,
            "initial_label_logit_negative_zeros": negative_zero,
            "finite_numeric_equality_implies_raw_repeat_parity": zero == 0,
        }
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--index-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = load(args.index, args.index_sha)
    check(len(index) == 7, "wrong checkpoint cardinality")
    values = {}
    for tag, info in index.items():
        terminal_path = Path(info["path"])
        terminal = load(terminal_path, info["sha256"])
        check(terminal["status"] == "sealed-complete" and terminal["tag"] == tag, "wrong closeout")
        raw = load(terminal_path.parent / "private-frozen-batched-scores.json", terminal["private_receipt_sha256"])
        check(raw["tag"] == tag and raw["study"] == "kam-e226-gap-serving-latency-v1", "wrong receipt")
        values[tag] = report(raw)
    with args.output.open("x") as fp:
        json.dump({"source_role_opened": False, "bit_parity_check_scope": "finite BF16 label logits",
                   "by_checkpoint": values, "index_sha256": args.index_sha}, fp, sort_keys=True, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    main()
