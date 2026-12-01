"""Compare irreversible release-time compression with exact historical retention."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys


E165_AGGREGATE = "aa94efd733a0ed35e1a06b584c8f4f92b81a0245f9f2d96f28a02ee374539b64"
E165_LOCK = "1b9afd9d2fa6f523c2615578cbdb2046f2c796498dcac3cf432b1a0c0877925a"
PROTOCOL = "0e0ead787b197268d13e652570082d1705ec56ac8d27f373e8258e4991867bdd"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def required_today(rows, keep, time):
    """Rows whose arrival-visible payload changes an adjacent original prefix."""
    previous = None
    kept = set()
    for index, (_, release, value) in enumerate(rows):
        if index in keep and release <= time:
            if value != previous:
                kept.add(index)
            previous = value
    return kept


def reference_at(rows, keep, time):
    return tuple(
        next((rows[j][2] for j in range(prefix, -1, -1)
              if j in keep and rows[j][1] <= time), None)
        for prefix in range(-1, len(rows))
    )


def compare(reference, result):
    return {"queries": len(reference),
            "mismatch": sum(a != b for a, b in zip(reference, result)),
            "false_absence": sum(a is not None and b is None for a, b in zip(reference, result)),
            "false_presence": sum(a is None and b is not None for a, b in zip(reference, result))}


def aggregate(counts):
    total = Counter()
    for item in counts:
        total.update(item)
    return dict(total)


def retained_only(rows, release_steps, quarantine):
    permanent, buffered = set(), {}
    snapshots, sizes = [], []
    for time_step, release in enumerate(release_steps):
        for index, (_, appear, _) in enumerate(rows):
            if appear == release:
                buffered[index] = time_step
        current = permanent | set(buffered)
        permanent |= required_today(rows, current, release)
        buffered = {i: born for i, born in buffered.items()
                    if i not in permanent and time_step - born < quarantine}
        snapshots.append(permanent | set(buffered))
        sizes.append((len(current), len(permanent), len(buffered)))
    return snapshots, sizes


def summarize(rows, releases, baseline):
    full = set(range(len(rows)))
    times = (baseline, *releases)
    exact = [reference_at(rows, full, time) for time in times]
    first, oracle = {}, set()
    optimal, oracle_snapshots = [set()], [set()]
    by_release = []
    for step, current in enumerate(releases):
        needed = required_today(rows, full, current)
        for index in needed:
            first.setdefault(index, step)
        birth = {i for i in needed if rows[i][1] == current}
        oracle |= birth
        optimal.append(set(first))
        oracle_snapshots.append(set(oracle))
        by_release.append({"cumulative_hot_rows": len(first),
                           "visible_cold_rows": sum(row[1] <= current for row in rows),
                           "newly_promoted_on_birth": len(birth)})
        hindsight = set(first)
        assert all(reference_at(rows, hindsight, past) == row for past, row in zip(times[:step+2], exact))
    mapped = {release: index for index, release in enumerate(releases)}
    delayed = Counter(step - mapped[rows[i][1]] for i, step in first.items() if rows[i][1] < releases[step])
    assert sum(delayed.values()) == len(first) - len(oracle)

    policies = {"arrival_oracle": (oracle_snapshots, None), "exact_cold_copy_reference": (optimal, None)}
    for wait in (0, 1, 2):
        chosen, capacity = retained_only(rows, releases, wait)
        policies[f"quarantine_{wait}"] = ([set(), *chosen], capacity)
    report = {}
    for name, (snapshots, capacity) in policies.items():
        issued = [reference_at(rows, retained, time) for retained, time in zip(snapshots, times)]
        retrospective = [reference_at(rows, snapshots[-1], time) for time in times]
        exact_issued = aggregate(compare(a, b) for a, b in zip(exact, issued))
        exact_final = aggregate(compare(a, b) for a, b in zip(exact, retrospective))
        report[name] = {"as_issued": exact_issued, "retrospective_from_final": exact_final,
                        "retained_at_final": len(snapshots[-1]), "candidate_state_by_release": capacity}
    return {"rows": len(rows), "delayed_first_witness_waits": dict(delayed), "delayed_necessary_rows": sum(delayed.values()),
            "newly_observed_capacity": by_release, "policy_results": report}


def fixture():
    checks = 0
    for size in range(6):
        for sequence in product(product(range(3), range(2)), repeat=size):
            rows = [(i, release, val) for i, (release, val) in enumerate(sequence)]
            all_rows = set(range(size))
            required = set()
            for time in (-1, 0, 1, 2):
                required |= required_today(rows, all_rows, time)
                target = tuple(reference_at(rows, all_rows, t) for t in range(-1, time + 1))
                for candidate_size in range(size + 1):
                    accepted = []
                    for combo in combinations(all_rows, candidate_size):
                        keep = set(combo)
                        current = tuple(reference_at(rows, keep, t) for t in range(-1, time + 1))
                        if current == target:
                            accepted.append(keep)
                    if accepted:
                        assert accepted == [required]
                        break
                checks += 1
    witness = summarize([(0, 0, 0), (1, 1, 1), (2, 0, 0)], (0, 1), -1)
    assert witness["delayed_first_witness_waits"] == {1: 1}
    assert witness["policy_results"]["arrival_oracle"]["as_issued"]["mismatch"] == 1
    assert witness["policy_results"]["quarantine_0"]["as_issued"]["mismatch"] == 1
    assert witness["policy_results"]["quarantine_1"]["as_issued"]["mismatch"] == 0
    return {"generated_history_cutoffs": checks, "late_predecessor_witness": True}


def prepare_native(source):
    assert digest(source / "aggregate.json") == E165_AGGREGATE
    assert digest(source / "pre-native-lock.json") == E165_LOCK
    sys.path.insert(0, str(source))
    from verify import inspect_edition, month_range

    design = read(source / "design.json")
    native = read(source / "native-receipt.json")
    meta = read(source / "metadata-receipt.json")
    assert native["pre_native_lock_sha256"] == E165_LOCK
    objects = {obj["name"]: obj for obj in native["objects"]}
    codes = sorted(design["series"])
    samples = {}
    for block in design["blocks"]:
        label = block["name"]
        editions = [record for record in meta["editions"] if record["block"] == label]
        assert len(editions) == 6
        months = month_range(block["first_reference_month"], editions[-1]["reference_through"])
        rows_by_code = defaultdict(list)
        releases = []
        for edition in editions:
            release = datetime.fromisoformat(edition["release_utc"])
            releases.append(release)
            entries, _, _ = inspect_edition(edition, objects, set(codes))
            for month in months:
                for code in codes:
                    value = entries.get(month, {}).get(code)
                    assert (value is not None) == (month <= edition["reference_through"])
                    if value is not None:
                        rows_by_code[code].append((month, release, value))
        assert releases == sorted(set(releases))
        samples[label] = {code: summarize(sorted(rows), releases, releases[0] - timedelta(seconds=1))
                          for code, rows in sorted(rows_by_code.items())}
    return samples


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--fixture", action="store_true")
    args = cli.parse_args()
    checks = fixture()
    if args.fixture:
        print(json.dumps(checks, sort_keys=True))
        return
    assert digest(Path(__file__).with_name("PROTOCOL.md")) == PROTOCOL
    samples = prepare_native(args.source)
    flat = [row for cohort in samples.values() for row in cohort.values()]
    assert len(flat) == 8 and sum(row["rows"] for row in flat) == 216
    policies = {name: {metric: aggregate(row["policy_results"][name][metric] for row in flat)
                       for metric in ("as_issued", "retrospective_from_final")}
                for name in flat[0]["policy_results"]}
    assert all(all(metric["queries"] == 1568 for metric in policy.values()) for policy in policies.values())
    delayed = aggregate(row["delayed_first_witness_waits"] for row in flat)
    assert not policies["exact_cold_copy_reference"]["retrospective_from_final"]["mismatch"]
    receipt = {"E165_source_aggregate_sha256": E165_AGGREGATE, "protocol_sha256": PROTOCOL,
               "generated_fixture": checks, "total_rows": 216, "native_panels": samples,
               "pooled_earliest_delayed_promotion_waits": delayed,
               "pooled_policies": policies, "publisher_release_clock": True}
    with args.output.open("x") as out:
        json.dump(receipt, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
