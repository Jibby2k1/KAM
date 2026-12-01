"""Verify fit/development memory inputs without constructing an evaluation example."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
PLAN_SHA = "f98a51cb3dfa194e4d6b838903940ecbb23e998987ce9f1ebb70cb70f2cc7333"
MAIN = Path("/private/tmp/kam-debian-main-expansion")
sys.path.insert(0, str(MAIN))
from audit_main import Indexes, changes_for, group_shams, read_budget
from fetch_indexes import file_hash


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def wire(event, width):
    data = canonical(event)
    assert len(data) + 2 <= width
    fixed = len(data).to_bytes(2, "little") + data
    padded = fixed.ljust(width, b"\0")
    assert json.loads(padded[2:2 + int.from_bytes(padded[:2], "little")]) == json.loads(data)
    return padded


def reconstruction(indexes, phases, receipt, allowed_phases):
    groups = indexes.components
    excluded = set()
    protected, material, stats = {}, {}, {}
    for phase, times in reversed(tuple(phases.items())):
        case_total, block_count = 0, 0
        seen, eligible_groups, target_groups, donor_groups = set(), set(), set(), set()
        for left, right in zip(times, times[1:]):
            before, _, _ = indexes.state(left)
            after, _, _ = indexes.state(right)
            changes, pairs, _ = changes_for(before, after, seen, groups)
            live = {key: row for key, row in pairs.items() if row["source_group"] not in excluded}
            pool = {key: group for key, group in changes.items() if group not in excluded}
            found = group_shams(live, pool)
            case_total += len(found)
            block_count += bool(found)
            eligible_groups.update(row["source_group"] for row in live.values())
            target_groups.update(live[key]["source_group"] for key in found)
            donor_groups.update(pool[donor] for donor in found.values())
            if phase in allowed_phases:
                material.setdefault(phase, {})[left, right] = [
                    (key, live[key]["control"], donor) for key, donor in sorted(found.items())
                ]
        expected = receipt["cohorts"][phase]
        assert (case_total, block_count, len(target_groups), len(donor_groups)) == (
            expected["matched_sham_target_addresses"], expected["sampled_blocks_with_matched_shams"],
            expected["distinct_coalesced_target_groups"], expected["distinct_coalesced_sham_groups"],
        )
        these = eligible_groups | donor_groups
        assert not these & excluded and target_groups <= these and donor_groups <= these
        protected[phase] = these
        excluded.update(these)
        stats[phase] = {
            "protected_group_count": len(these),
            "protected_group_set_sha256": digest(sorted(these)),
            "registered_target_and_sham_group_count": len(target_groups | donor_groups),
            "registered_target_and_sham_group_set_sha256": digest(sorted(target_groups | donor_groups)),
        }
    assert set(material) == set(allowed_phases)
    return protected, material, excluded, stats


def assigned_aux(group):
    value = sha256(b"kam-debian-main-materialization-aux-v1:" + group.encode()).digest()[0]
    return ("fit", "development")[value & 1]


def auxiliary_ring(before, after, grouping, exclude, phase, left, right):
    preferred = {}
    for key, (value, source) in sorted(before.items()):
        if after.get(key) != (value, source):
            continue
        group = grouping.find(source)
        if group in exclude or assigned_aux(group) != phase:
            continue
        preferred.setdefault(group, (key, value, group))
    return sorted(preferred.values(), key=lambda item: digest((phase, left, right, item[2])))


def encoded_key(key):
    package, codename, architecture = key
    return package, codename, "main", architecture, "Version"


def sql_verify(prefill, tail, query, events, expected, key, control, donor, plan):
    query_bytes = wire(("query", query), plan["wire_fixture_bytes_per_record"])
    tail_bytes = b"".join(wire(("put", *row), plan["wire_fixture_bytes_per_record"]) for row in tail)
    visible = sha256(tail_bytes + query_bytes).hexdigest()
    encode_row = lambda key, value: (canonical(key).decode("ascii"), value)
    keys = [canonical(thing).decode("ascii") for thing in (key, control, donor)]
    prefill_rows = [encode_row(*row) for row in prefill]
    tail_rows = [encode_row(*row) for row in tail]
    sql = sqlite3.connect(":memory:")
    before_wrap = "insert into archive values (?,?)"
    upsert = "insert or replace into archive values (?,?)"
    costs, writer_hashes = set(), set()
    try:
        sql.execute("create table archive (typed_key text primary key, exact_version text not null)")
        sql.executemany(before_wrap, prefill_rows)
        for view, event in events.items():
            sequence = [("put", *row) for row in prefill] + [event] + [("put", *row) for row in tail]
            event_bytes = [wire(item, plan["wire_fixture_bytes_per_record"]) for item in sequence]
            costs.add((len(sequence), sum(map(len, event_bytes))))
            writer_hashes.add(sha256(b"".join(event_bytes)).hexdigest())
            latest_visible = b"".join(event_bytes[-len(tail):]) + query_bytes
            assert sha256(latest_visible).hexdigest() == visible
            sql.execute("savepoint view")
            operation, address, payload = event
            if operation == "delete":
                assert payload is None
                assert sql.execute("delete from archive where typed_key=?", (encode_row(address, None)[0],)).rowcount == 1
            else:
                assert operation == "put"
                sql.execute(upsert, encode_row(address, payload))
            sql.executemany(upsert, tail_rows)
            answers = []
            for item in keys:
                result = sql.execute("select exact_version from archive where typed_key=?", (item,)).fetchone()
                answers.append(None if result is None else result[0])
            assert tuple(answers) == expected[view]
            sql.execute("rollback to view")
            sql.execute("release view")
    finally:
        sql.close()
    expected_count = len(prefill) + 1 + len(tail)
    assert costs == {(expected_count, expected_count * plan["wire_fixture_bytes_per_record"])}
    # Previous and no-op ground truth agree, but touch different natural address keys.
    assert len(writer_hashes) == len(events)
    return visible, expected_count


def case_data(case, phase, left, right, before, after, before_oracle, after_oracle, ring, indexes, plan):
    key, control, donor = case
    grouping = indexes.components
    groups = [grouping.find(before[address][1]) for address in case]
    assert groups[0] == groups[1] and groups[0] != groups[2]
    old, new = before_oracle[key], after_oracle[key]
    control_value = before_oracle[control]
    donor_old, donor_new = before_oracle[donor], after_oracle[donor]
    assert (old != new and control_value == after_oracle[control]
            and control_value not in {old, new} and donor_old != donor_new)
    case_id = digest((phase, left, right, key))
    prefill_num = plan["auxiliary_prefill_records"]
    tail_num = plan["visible_suffix_records"]
    count = prefill_num + tail_num
    assert len(ring) >= count
    start = int(case_id[:16], 16) % len(ring)
    selected = (ring + ring)[start:start + count]
    assert len(selected) == len({record[2] for record in selected}) == count
    assert not set(groups) & {record[2] for record in selected}
    a, c, d = map(encoded_key, case)
    prefill = [(encoded_key(record), version) for record, version, _ in selected[:prefill_num]]
    prefill += [(a, old), (c, control_value), (d, donor_old)]
    prefill.sort(key=lambda row: digest((case_id, row[0])))
    tail = [(encoded_key(record), version) for record, version, _ in selected[prefill_num:]]
    assert len(prefill) == prefill_num + plan["essential_prefill_records"]
    assert len({row[0] for row in prefill + tail}) == len(prefill) + len(tail)
    for record, version, _ in selected:
        assert before_oracle[record] == after_oracle[record] == version
    actions = {
        "previous": ("put", a, old),
        "current": ("put", a, new),
        "sham": ("put", d, donor_new),
        "no_op": ("put", c, control_value),
        "withheld": ("delete", a, None),
    }
    expected = {
        "previous": (old, control_value, donor_old),
        "current": (new, control_value, donor_old),
        "sham": (old, control_value, donor_new),
        "no_op": (old, control_value, donor_old),
        "withheld": (None, control_value, donor_old),
    }
    assert list(actions) == plan["views"]
    visibility, count = sql_verify(prefill, tail, a, actions, expected, a, c, d, plan)
    visible_aux = {group for _, _, group in selected[prefill_num:]}
    prefill_aux = {group for _, _, group in selected[:prefill_num]}
    writers = {
        "case_id": case_id, "publication_block_id": digest((phase, left, right)),
        "common_prefill": prefill, "common_suffix": tail, "common_query": a,
        "view_intervention": actions, "common_visible_wire_sha256": visibility,
    }
    checker = {"case_id": case_id, "target": {view: value[0] for view, value in expected.items()}}
    return writers, checker, (set(groups), prefill_aux, visible_aux, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = (ROOT / "plan.json").read_bytes()
    assert sha256(raw).hexdigest() == PLAN_SHA
    plan = json.loads(raw)
    registered_path = MAIN / "main-qualification.json"
    witness_path = MAIN / "group-unique-witness.json"
    assert file_hash(registered_path) == plan["registered_source_receipt_sha256"]
    assert file_hash(witness_path) == plan["registered_source_group_witness_sha256"]
    registered = json.loads(registered_path.read_bytes())
    releases, _, phases, _ = read_budget(False)
    indexes = Indexes(releases)
    protected, material, reserved, group_counts = reconstruction(indexes, phases, registered, plan["phases"])
    args.output.mkdir(mode=0o700)
    phase_summaries = {}
    used_by_phase = {}
    for phase in plan["phases"]:
        core_used, ctx_used, suffix_used = set(), set(), set()
        seen_cases = set()
        counts = Counter()
        minimum_aux_pool = None
        shape = set()
        paths = {role: args.output / (phase + "-" + role + ".jsonl.gz") for role in ("inputs", "oracles")}
        with ExitStack() as stack:
            streams = {
                role: stack.enter_context(gzip.GzipFile(filename="", mode="wb",
                            fileobj=stack.enter_context(path.open("xb")), mtime=0))
                for role, path in paths.items()
            }
            for (left, right), cases in material[phase].items():
                before, before_oracle, _ = indexes.state(left)
                after, after_oracle, _ = indexes.state(right)
                if not cases:
                    continue
                counts["publication_blocks"] += 1
                ring = auxiliary_ring(before, after, indexes.components, reserved, phase, left, right)
                if minimum_aux_pool is None or len(ring) < minimum_aux_pool:
                    minimum_aux_pool = len(ring)
                for case in cases:
                    writers, oracle, (core, prefix, suffix, writes) = case_data(
                        case, phase, left, right, before, after, before_oracle, after_oracle, ring, indexes, plan
                    )
                    assert core <= protected[phase] and not (prefix | suffix) & reserved
                    assert all(assigned_aux(group) == phase for group in prefix | suffix)
                    core_used.update(core)
                    ctx_used.update(prefix)
                    suffix_used.update(suffix)
                    assert writers["case_id"] not in seen_cases
                    seen_cases.add(writers["case_id"])
                    streams["inputs"].write(canonical(writers)+b"\n")
                    streams["oracles"].write(canonical(oracle)+b"\n")
                    counts["cases"] += 1
                    counts["archive_and_sql_views"] += len(plan["views"])
                    counts["natural_auxiliary_prefill_record_uses"] += plan["auxiliary_prefill_records"]
                    counts["natural_visible_suffix_record_uses"] += plan["visible_suffix_records"]
                    shape.add(writes)
        assert counts["cases"] == registered["cohorts"][phase]["matched_sham_target_addresses"]
        assert len(shape) == 1
        used = core_used | ctx_used | suffix_used
        assert all(not used & values for other, values in protected.items() if other != phase)
        used_by_phase[phase] = used
        # Reopen serialized streams once and verify case IDs, common input shape and scoped targets.
        with (gzip.open(paths["inputs"], "rt", encoding="utf-8") as inputs,
              gzip.open(paths["oracles"], "rt", encoding="utf-8") as oracles):
            readback = 0
            for in_line, truth_line in zip(inputs, oracles):
                row, labels = json.loads(in_line), json.loads(truth_line)
                assert row["case_id"] == labels["case_id"]
                assert set(row["view_intervention"]) == set(labels["target"]) == set(plan["views"])
                assert set(row) == {"case_id", "publication_block_id", "common_prefill",
                                    "common_suffix", "common_query", "view_intervention",
                                    "common_visible_wire_sha256"}
                assert len(row["common_prefill"]) == plan["auxiliary_prefill_records"] + plan["essential_prefill_records"]
                assert len(row["common_suffix"]) == plan["visible_suffix_records"]
                readback += 1
            assert readback == counts["cases"]
            assert not inputs.readline() and not oracles.readline()
        phase_summaries[phase] = {
            **counts,
            "fixed_write_events_per_view": next(iter(shape)),
            "fixed_wire_bytes_per_view": next(iter(shape)) * plan["wire_fixture_bytes_per_record"],
            "distinct_role_assigned_primary_or_sham_groups_in_writer_context": len(core_used),
            "distinct_auxiliary_prefill_groups": len(ctx_used),
            "distinct_visible_suffix_groups": len(suffix_used),
            "minimum_stable_role_safe_auxiliary_group_pool_per_block": minimum_aux_pool,
            "observed_family_set_sha256": digest(sorted(used)),
            "input_receipt_sha256": file_hash(paths["inputs"]),
            "oracle_receipt_sha256": file_hash(paths["oracles"]),
        }
    assert not used_by_phase["fit"] & used_by_phase["development"]
    assert not (used_by_phase["fit"] | used_by_phase["development"]) & protected["evaluation"]
    assert set(path.name.split("-")[0] for path in args.output.glob("*.jsonl.gz")) == set(plan["phases"])
    output = {
        "protocol": plan["protocol"] + "-receipt",
        "plan_sha256": PLAN_SHA,
        "registered_source_receipt_sha256": plan["registered_source_receipt_sha256"],
        "registered_source_group_witness_sha256": plan["registered_source_group_witness_sha256"],
        "materializer_sha256": file_hash(Path(__file__)),
        "scope": "Fit/development materialization only. No evaluation inputs, cases or labels serialized.",
        "source_component_protection": group_counts,
        "gates": {
            "all_source_groups_disjoint_between_fit_and_development_observations": True,
            "no_registered_evaluation_protected_group_in_any_materialized_observations": True,
            "auxiliary_context_and_visible_suffix_have_only_role_safe_groups": True,
            "exact_natural_controls_and_independent_sql_agreement_for_all_views": True,
            "equal_write_event_counts_and_wire_bytes_all_five_views": True,
            "exact_identical_current_query_and_suffix_for_all_five_views": True,
            "version_bytes_preserved_and_independent_oracles_in_separate_streams": True,
        },
        "cohorts": phase_summaries,
    }
    target = args.output / "aggregate-receipt.json"
    target.write_bytes(canonical(output)+b"\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
