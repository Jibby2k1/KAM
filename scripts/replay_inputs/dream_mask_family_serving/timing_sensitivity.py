"""Deterministic sensitivity over the seven E405 readers and eight fixed windows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summarize(inputs):
    pins = {}
    for line in (inputs / "SEVEN.sha256").read_text().splitlines():
        digest, name = line.split()
        assert name not in pins
        pins[name] = digest
    assert set(pins) == {f"slot-{i}.safe.json" for i in range(7)}
    readers = []
    for slot in range(7):
        name = f"slot-{slot}.safe.json"
        raw = (inputs / name).read_bytes()
        assert sha256(raw).hexdigest() == pins[name]
        reader = json.loads(raw)
        windows = reader["clock_windows"]
        assert reader["slot"] == slot and reader["all_prespecified_fidelity_checks_pass"]
        assert [row["ordinal_window"] for row in windows] == list(range(8))
        assert sum(row["six"]["window_rows"] for row in windows) == 2040
        assert all(row["six"]["window_rows"] == row["staged"]["window_rows"] and
                   row["clock_order"] in (["six","staged"], ["staged","six"])
                   for row in windows)
        readers.append(reader)

    def saving(reader, indices, planner_fraction=1.0):
        window = [reader["clock_windows"][index] for index in indices]
        six = sum(row["six"]["ready_window_s"] for row in window)
        staged = sum(row["staged"]["ready_window_s"] for row in window)
        return 100 * (1 - (staged + planner_fraction * reader["planning"]["seconds"]) / six)

    default = [saving(reader, range(8)) for reader in readers]
    for reader, value in zip(readers, default, strict=True):
        assert abs(value / 100 - reader["adjusted_wall_saving"]) < 2e-15
    all_pairs = [saving(reader, [index]) for reader in readers for index in range(8)]
    leave_one_reader = [median(default[:i] + default[i+1:]) for i in range(7)]
    leave_one_window = [median(saving(reader,[j for j in range(8) if j!=i])
                               for reader in readers) for i in range(8)]
    by_first = {}
    for first in ("six","staged"):
        per_reader = []
        for reader in readers:
            indices = [i for i,row in enumerate(reader["clock_windows"]) if row["clock_order"][0]==first]
            assert len(indices)==4
            per_reader.append(saving(reader,indices))
        by_first[first] = {"reader_range": [min(per_reader),max(per_reader)],
                           "reader_median": median(per_reader)}
    return {"reader_count":7, "fixed_shared_window_count":8, "paired_clock_observations": len(all_pairs),
            "terminal_manifest_sha256":sha256((inputs/"SEVEN.sha256").read_bytes()).hexdigest(),
            "paired_observations_positive_even_charging_full_planning":sum(v>0 for v in all_pairs),
            "paired_window_saving_pct_range_charging_full_plan": [min(all_pairs),max(all_pairs)],
            "reader_median_saving_pct":median(default),
            "leave_one_reader_out_median_range_pct":[min(leave_one_reader),max(leave_one_reader)],
            "leave_one_window_out_median_range_pct":[min(leave_one_window),max(leave_one_window)],
            "stratified_elapsed_order_pct_with_full_planner_charge":by_first,
            "inference_scope":"fixed panel and fixed readers, descriptive sensitivity only"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.inputs),sort_keys=True,separators=(",",":")))
