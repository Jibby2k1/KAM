"""Compare aligned compiled buffer search with the bounded-store reference."""
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns
import json
import platform
import sys

import debian_revision_codec as v1
from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Put


class BufferSearchStore(DeleteEnabledStore):
    """Prefilter on the variable frame, then check alignment and every key byte."""
    def locate(self, exact_key):
        stride = self.codec.record_bytes
        width = self.codec.key_bytes
        unpadded = exact_key[:2 + exact_key[1]]
        position = self.state.find(unpadded)
        while position >= 0:
            if position % stride == 0 and self.state[position:position + width] == exact_key:
                return position
            position = self.state.find(unpadded, position + 1)
        return None


def get_address(index):
    package = f"libgen-{index:04d}-runtime".encode()
    return v1.Address(package, b"sid")


def make_workload(codec, capacity, seed, count):
    rng = Random((capacity << 64) | seed)
    addresses = [get_address(i) for i in range(capacity)]
    absent = get_address(capacity)
    baseline = DeleteEnabledStore(codec, capacity)
    present = [True] * capacity
    for i, address in enumerate(addresses):
        initial = Put(address, f"0.{i}-1+gen1".encode())
        baseline.write(codec.encode(initial, padded=True), padded=True)
    events = []
    for step in range(count):
        i = rng.randrange(capacity)
        operation = rng.randrange(10)
        if operation == 0:
            event = Delete(absent)
        elif operation <= 3 and present[i]:
            event = Delete(addresses[i])
            present[i] = False
        else:
            payload = f"{rng.randrange(30)}.{step}-1+gen{rng.randrange(1000)}".encode()
            event = Put(addresses[i], payload)
            present[i] = True
        query = addresses[rng.randrange(capacity)] if operation < 9 else absent
        events.append((event, codec.encode(event, padded=True), query))
    return bytes(baseline.state), events


def check(codec, capacity, snapshot, events):
    reference = DeleteEnabledStore(codec, capacity, snapshot)
    candidate = BufferSearchStore(codec, capacity, snapshot)
    for _, frame, query in events:
        assert candidate.write(frame, padded=True) == reference.write(frame, padded=True)
        assert candidate.read(query) == reference.read(query)
        assert candidate.state == reference.state
    # A byte occurrence before the aligned row must never select the wrong row.
    forged = BufferSearchStore(codec, capacity)
    stride = codec.codec.record_bytes
    key = codec.codec.encode_key(get_address(0), padded=True)
    forged.state[1:1 + len(key)] = key
    assert forged.locate(key) is None
    forged.state[stride:stride + len(key)] = key
    assert forged.locate(key) == stride
    forged.state[stride + len(key) - 1] = 1
    assert forged.locate(key) is None


def timed(store_type, codec, capacity, snapshot, events, mode):
    store = store_type(codec, capacity, snapshot)
    t0 = perf_counter_ns()
    if mode == "encode_write_read":
        for event, _, query in events:
            store.write(codec.encode(event, padded=True), padded=True)
            store.read(query)
    else:
        for _, padded, query in events:
            store.write(padded, padded=True)
            store.read(query)
    return perf_counter_ns() - t0


def main():
    if not __debug__:
        raise RuntimeError("assertions must remain enabled")
    root = Path(__file__).resolve().parent
    protocol = root / "protocol.json"
    spec = json.loads(protocol.read_bytes())
    codec = ObservationCodec()
    rows = []
    steps, blocks = spec["events_per_block"], spec["paired_blocks_per_cell"]
    for capacity in spec["row_capacities"]:
        for seed in spec["seeds"]:
            snapshot, events = make_workload(codec, capacity, seed, steps)
            check(codec, capacity, snapshot, events)
            for mode in spec["modes"]:
                readings = []
                for block in range(-2, blocks):
                    order = (DeleteEnabledStore, BufferSearchStore)
                    if (block + seed) % 2:
                        order = order[::-1]
                    values = {arm.__name__: timed(arm, codec, capacity, snapshot, events, mode) for arm in order}
                    if block >= 0:
                        readings.append(values)
                ref = [x["DeleteEnabledStore"] for x in readings]
                new = [x["BufferSearchStore"] for x in readings]
                savings = [(a - b) / a for a, b in zip(ref, new, strict=True)]
                center = median(savings)
                mad = median(abs(value - center) for value in savings)
                positive = sum(value > 0 for value in savings)
                rows.append({"capacity": capacity, "seed": seed, "mode": mode, "timings_ns": readings,
                             "reference_median_us_per_event": median(ref) / steps / 1e3,
                             "candidate_median_us_per_event": median(new) / steps / 1e3,
                             "median_fraction_saving": center, "paired_mad": mad,
                             "positive_blocks": positive, "speed_pass": positive >= 10 and center > max(.05, 2*mad)})
    result = {"protocol": spec["protocol"], "protocol_sha256": sha256(protocol.read_bytes()).hexdigest(),
              "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "v1_source_sha256": sha256(Path(v1.__file__).read_bytes()).hexdigest(),
              "adapter_source_sha256": sha256(Path(sys.modules["delete_adapter"].__file__).read_bytes()).hexdigest(),
              "environment": {"python": sys.version, "machine": platform.machine(), "system": platform.system()},
              "tested_stepwise_state_comparisons": steps * len(spec["seeds"]) * len(spec["row_capacities"]),
              "fidelity_gate_passed": True, "rows": rows,
              "primary_speed_gate_passed": all(x["speed_pass"] for x in rows if x["capacity"] == 131)}
    with Path(sys.argv[1]).open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")
    print(result["primary_speed_gate_passed"])


if __name__ == "__main__":
    main()
