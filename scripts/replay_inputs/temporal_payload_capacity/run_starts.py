"""Independently certify exact payload retention with a chronological run scan."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from prepare_kam_vintage_revisions import read_series


ROOT = Path(__file__).resolve().parent


def shortlist(records):
    retained = []
    for cutoff, value in records:
        if not retained or retained[-1][1] != value:
            retained.append((cutoff, value))
    return retained


def summarize(sources):
    summary = {}
    for row in (ROOT / "SOURCES.sha256").read_text().splitlines():
        expected, filename = row.split()
        path = sources / filename
        assert sha256(path.read_bytes()).hexdigest() == expected
        series = path.stem.split("-", 1)[1]
        timeline = read_series(path, series)
        keys = [key for key, events in timeline.items() if 1992 <= key // 4 <= 2010 and len(events) >= 40]
        keys = sorted(keys, key=lambda key: sha256(f"payload-frontier-v1:{series}:{key}".encode()).digest())[:32]
        sizes = Counter()
        maximum = 0
        correct = 0
        for key in keys:
            native = sorted(timeline[key].items())[:40]
            kept = shortlist(native)
            sizes[len(kept)] += 1
            maximum = max(maximum, len(kept))
            cutoffs, values = zip(*kept, strict=True)
            assert bisect_right(cutoffs, native[0][0] - 1) == 0
            for t, value in native:
                index = bisect_right(cutoffs, t) - 1
                assert index >= 0 and values[index] == value
                correct += 1
        summary[series] = {"histories": len(keys), "correct_numeric": correct,
                           "max_run_starts": maximum, "history_count_by_run_starts": sizes,
                           "retained_rows": sum(count * size for size, count in sizes.items())}

    locked = json.loads((ROOT / "receipts/width40.json").read_bytes())["archive"]["per_series"]
    for series, result in summary.items():
        previous = locked[series]["recorded"]["8"]
        assert result["correct_numeric"] == previous["payload_optimal_numeric"]
        assert result["retained_rows"] == previous["payload_optimal_rows"]
    return {"scope": "same pinned 192-histories already used for the forty-record capacity study",
            "per_series": summary, "total_histories": sum(item["histories"] for item in summary.values()),
            "total_retained_rows": sum(item["retained_rows"] for item in summary.values()),
            "max_run_starts": max(item["max_run_starts"] for item in summary.values()),
            "solver": "one chronological pass, independent as-of binary search"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as output:
        json.dump(summarize(args.source), output, sort_keys=True, indent=2)
        output.write("\n")
