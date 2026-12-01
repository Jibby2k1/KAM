"""Time the bounded exact store on signed, canonical fit/development inputs."""
from collections import Counter
from hashlib import sha256, file_digest
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
import gzip
import json
import platform
import sys

from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Put
from locator_probe import BufferSearchStore
from replay_fit_development import PUBLIC_RECEIPT, PUBLIC_RECEIPT_SHA, address


def select(path, protocol, expected):
    with gzip.open(path, "rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == expected["canonical_jsonl_sha256"]
    with gzip.open(path, "rt", encoding="ascii") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == expected["records"]
    assert len({row["case_id"] for row in rows}) == len(rows)
    ranked = sorted(rows, key=lambda row: sha256(
        f"{protocol['selector_seed']}/{row['case_id']}".encode("ascii")).digest())
    return ranked[:protocol["case_count_per_role"]]


def pack(rows, codec, spec):
    panel = []
    for row in rows:
        query = address(row["common_query"])
        prefix = [Put(address(key), data.encode("ascii")) for key, data in row["common_prefill"]]
        assert len(prefix) == 99
        suffix = [Put(address(key), data.encode("ascii")) for key, data in row["common_suffix"]]
        assert len(suffix) == 32
        for view in spec["views"]:
            operation, key, value = row["view_intervention"][view]
            if operation == "put":
                event = Put(address(key), value.encode("ascii"))
            else:
                assert operation == "delete"
                event = Delete(address(key))
            operations = [*prefix, event, *suffix]
            frames = [codec.encode(item, padded=True) for item in operations]
            panel.append((operations, frames, query))
    return panel


def verify(panel, codec, spec):
    count = 0
    for _, frames, query in panel:
        a = DeleteEnabledStore(codec, spec["capacity"])
        b = BufferSearchStore(codec, spec["capacity"])
        for frame in frames:
            assert a.write(frame, padded=True) == b.write(frame, padded=True)
            assert a.state == b.state
            count += 1
        assert a.read(query) == b.read(query)
    return count


def measure(panel, arm, mode, codec, spec):
    wall_start, cpu_start = perf_counter_ns(), process_time_ns()
    for events, frames, query in panel:
        store = arm(codec, spec["capacity"])
        if mode == "encode_write_read":
            for event in events:
                store.write(codec.encode(event, padded=True), padded=True)
        else:
            for frame in frames:
                store.write(frame, padded=True)
        store.read(query)
    return {"wall_ns": perf_counter_ns() - wall_start, "cpu_ns": process_time_ns() - cpu_start}


def main(root, output):
    if not __debug__:
        raise RuntimeError("assertions required")
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = json.loads(protocol_path.read_bytes())
    assert sha256(PUBLIC_RECEIPT.read_bytes()).hexdigest() == PUBLIC_RECEIPT_SHA
    manifest = json.loads(PUBLIC_RECEIPT.read_bytes())["serialized_stream_commitments"]
    codec = ObservationCodec()
    result, step_counts = {}, {}
    for role in protocol["roles"]:
        rows = select(root / f"{role}-inputs.jsonl.gz", protocol, manifest[f"{role}_inputs"])
        panel = pack(rows, codec, protocol)
        step_counts[role] = verify(panel, codec, protocol)
        cells = {}
        for mode in protocol["modes"]:
            samples = []
            for i in range(-1, protocol["paired_blocks"]):
                order = DeleteEnabledStore, BufferSearchStore
                if i % 2:
                    order = order[::-1]
                readings = {arm.__name__: measure(panel, arm, mode, codec, protocol) for arm in order}
                if i >= 0:
                    samples.append(readings)
            savings = {}
            for field in ("wall_ns", "cpu_ns"):
                refs = [r["DeleteEnabledStore"][field] for r in samples]
                candidates = [r["BufferSearchStore"][field] for r in samples]
                savings[field] = [(ref - new) / ref for ref, new in zip(refs, candidates, strict=True)]
            cells[mode] = {"paired_blocks": samples, "median_savings": {k: median(v) for k, v in savings.items()},
                           "positive_wall_blocks": sum(value > 0 for value in savings["wall_ns"]),
                           "gate_passed": min(savings["wall_ns"]) > 0 and median(savings["wall_ns"]) > .2}
        result[role] = cells
    evidence = {"protocol": protocol["protocol"], "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
                "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "runtime": {"machine": platform.machine(), "python": sys.version}, "rows": result,
                "exact_stepwise_receipts_and_state_checks": step_counts,
                "all_role_and_mode_gates_passed": all(s["gate_passed"] for group in result.values() for s in group.values())}
    with output.open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
