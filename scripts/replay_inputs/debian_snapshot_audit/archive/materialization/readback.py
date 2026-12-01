"""Independently check sealed fit/development materialization structure and replay."""
import argparse
from hashlib import sha256
from itertools import zip_longest
import gzip
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")


def encoded(value, width):
    payload = canonical(value)
    assert len(payload) < width - 1
    return (len(payload).to_bytes(2, "little") + payload).ljust(width, b"\0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    source = opt.output
    plan = json.loads((Path(__file__).resolve().parent / "plan.json").read_bytes())
    sealed = source / "aggregate-receipt.json"
    manifest = json.loads(sealed.read_bytes())
    width = plan["wire_fixture_bytes_per_record"]
    evidence = {}
    for phase in plan["phases"]:
        inputs, oracles = [source / (phase + "-" + role + ".jsonl.gz") for role in ("inputs", "oracles")]
        adopted = manifest["cohorts"][phase]
        assert sha256(inputs.read_bytes()).hexdigest() == adopted["input_receipt_sha256"]
        assert sha256(oracles.read_bytes()).hexdigest() == adopted["oracle_receipt_sha256"]
        checked, maximum, views, max_event_bytes = 0, 0, 0, 0
        with gzip.open(inputs, "rt", encoding="utf-8") as stream, gzip.open(oracles, "rt", encoding="utf-8") as gold:
            for a, b in zip_longest(stream, gold):
                assert a and b
                row, target = json.loads(a), json.loads(b)
                assert target["case_id"] == row["case_id"]
                query = tuple(row["common_query"])
                assert len(query) == 5 and query[2:] == ("main", "amd64", "Version")
                prefix = [(tuple(key), value) for key, value in row["common_prefill"]]
                tail = [(tuple(key), value) for key, value in row["common_suffix"]]
                assert len(prefix + tail) == len(dict(prefix + tail))
                assert query in dict(prefix) and query not in dict(tail)
                visible_bytes = b"".join(encoded(("put", *entry), width) for entry in tail)
                visible_bytes += encoded(("query", query), width)
                assert sha256(visible_bytes).hexdigest() == row["common_visible_wire_sha256"]
                event_payloads = {}
                for view, (op, key, version) in row["view_intervention"].items():
                    assert len(prefix) + 1 + len(tail) == adopted["fixed_write_events_per_view"]
                    event = (op, key, version)
                    event_payloads[view] = encoded(event, width)
                    max_event_bytes = max(max_event_bytes, len(canonical(event)))
                    state = dict(prefix)
                    target_key = tuple(key)
                    assert target_key in state
                    if op == "delete":
                        assert version is None and view == "withheld" and target_key == query
                        del state[target_key]
                    else:
                        assert op == "put"
                        state[target_key] = version
                        maximum = max(maximum, len(version.encode("ascii")))
                    state.update(tail)
                    assert state.get(query) == target["target"][view]
                    views += 1
                assert len(set(event_payloads.values())) == len(plan["views"])
                assert target["target"]["previous"] == target["target"]["sham"] == target["target"]["no_op"]
                assert target["target"]["previous"] != target["target"]["current"]
                maximum = max(maximum, max(len(value.encode("ascii")) for _, value in prefix + tail))
                checked += 1
        assert checked == adopted["cases"] and len(plan["views"]) == views // checked
        assert views == adopted["archive_and_sql_views"]
        evidence[phase] = {
            "independent_readback_cases": checked,
            "independent_typed_memory_replay_views": views,
            "maximum_observed_version_ascii_bytes": maximum,
            "maximum_unpadded_intervention_ascii_bytes": max_event_bytes,
        }
    result = {
        "protocol": "kam-ld06-debian-main-materialization-readback-v1",
        "materialization_receipt_sha256": sha256(sealed.read_bytes()).hexdigest(),
        "readback_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cohorts": evidence,
    }
    (source / "readback-receipt.json").write_bytes(canonical(result)+b"\n")
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
