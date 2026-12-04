"""Check entire-family partitions and one-way order on invented identity maps."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import reserve_triad_pool as reserve


PLAN = reserve.PartitionPlan(original_roots=12, original_tables=15, first_prefix=3, second_prefix=2, triad_pool=4)


def reject(run, message):
    try:
        run()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid family reservation was accepted")


def fixture_families():
    roots = [("test", f"generated_{i:02d}") for i in range(12)]
    return {root: [root, ("test", f"{root[1]}_alias")] if i in (2, 4, 8) else [root]
            for i, root in enumerate(roots)}


def check_partition():
    families = fixture_families()
    from qualify_held import ordering

    ranked = sorted(families, key=lambda root: ordering("family", root))
    assert all(reserve.family_order(root) == ordering("family", root) for root in ranked)
    groups = reserve.partition_families(families, plan=PLAN)
    first, second, half, triad = (groups[name] for name in reserve.GROUPS)
    assert [[row["root"] for row in members] for members in (first, second, half, triad)] == [
        ranked[:3], ranked[3:5], ranked[5:8], ranked[8:]]
    assert tuple(reserve.triad_trial_families(groups)) == tuple(reversed(ranked[8:]))
    assert tuple(reserve.half_trial_families(groups)) == tuple(ranked[5:8])
    every_table = [member for group in groups.values() for row in group for member in row["members"]]
    assert set(every_table) == {member for members in families.values() for member in members}
    assert len(every_table) == len(set(every_table)) == PLAN.original_tables

    earlier, later = (reserve.member_keys(group) for group in (first, second))
    assert earlier.isdisjoint(later)
    assert reserve.partition_families(dict(reversed(list(families.items()))), first_reserved_members=earlier,
                                      second_reserved_members=later, plan=PLAN) == groups
    reject(lambda: reserve.partition_families(families, first_reserved_members=earlier | {half[0]["root"]}, plan=PLAN),
           "historical prefix reservation")
    reject(lambda: reserve.partition_families(families, second_reserved_members=earlier, plan=PLAN),
           "historical prefix reservation")
    fewer = families.copy()
    fewer.pop(ranked[-1])
    reject(lambda: reserve.partition_families(fewer, plan=PLAN), "original eligible family count")
    higher_count = reserve.PartitionPlan(12, 16, 3, 2, 4)
    reject(lambda: reserve.partition_families(families, plan=higher_count), "historical table population")

    duplicate = deepcopy(families)
    shared = ("test", "zz_shared")
    duplicate[ranked[0]].append(shared)
    duplicate[ranked[1]].append(shared)
    reject(lambda: reserve.partition_families(duplicate, plan=PLAN), "belongs to multiple")
    wrong_root = deepcopy(families)
    wrong_root[ranked[-1]].append(("test", "aa_replacing_root"))
    reject(lambda: reserve.partition_families(wrong_root, plan=PLAN), "first canonical table")
    fake_role = deepcopy(families)
    fake_role[ranked[-1]].append(("dev", "zz_generated_dev"))
    reject(lambda: reserve.partition_families(fake_role, plan=PLAN), "official-test table identity")

    new_root = ("test", "aa_new_root")
    joined = {new_root: [new_root, *first[0]["members"], *triad[0]["members"]], triad[1]["root"]: triad[1]["members"]}
    assert set(reserve.exclude_components(joined, earlier | later)) == {triad[1]["root"]}
    return groups


def check_release(groups):
    with TemporaryDirectory(prefix="invented-triad-pool-") as temporary:
        root = Path(temporary)
        bundle, pin, summary = reserve.write_reservation(root, groups, plan=PLAN)
        assert reserve.load_reservation(bundle, pin, plan=PLAN) == (summary, groups)
        assert summary["root_counts"] == {"first_held_prefix": 3, "second_held_prefix": 2, "half_pool": 3, "triad_pool": 4}
        assert summary["remaining_root_count"] == 7 and sum(summary["table_counts"].values()) == PLAN.original_tables
        safe = (bundle / reserve.MANIFEST).read_text()
        assert "generated_" not in safe and '"root"' not in safe and '"members"' not in safe
        assert set(json.loads((bundle / reserve.CAPSULE).read_text())) == {"study", "groups"}
        reject(lambda: reserve.load_reservation(bundle, "0" * 64, plan=PLAN), "authority changed bytes")
        reject(lambda: reserve.write_reservation(root, groups, plan=PLAN), "fresh owner destination")
        with (bundle / reserve.CAPSULE).open("ab") as capsule:
            capsule.write(b" ")
        reject(lambda: reserve.load_reservation(bundle, pin, plan=PLAN), "authority changed bytes")

        malformed = root / "reject"
        malformed.mkdir(mode=0o700)
        leaking = deepcopy(groups)
        leaking["triad_pool"][0]["question"] = "invented payload must not enter a table-identity capsule"
        reject(lambda: reserve.write_reservation(malformed, leaking, plan=PLAN), "only roots and table members")
        assert not any(malformed.iterdir())
        swapped = deepcopy(groups)
        swapped["triad_pool"].reverse()
        reject(lambda: reserve.write_reservation(malformed, swapped, plan=PLAN), "family ordering")
        assert not any(malformed.iterdir())


def check():
    source_dir = Path(__file__).resolve().parents[2] / "wikisql_held_edge_source"
    sys.path.insert(0, str(source_dir))
    first = source_dir / "capacity.safe.json"
    second = source_dir / "qualification-band-confirmation.safe.json"
    assert reserve.digest((source_dir / "qualify_held.py").read_bytes()) == reserve.FAMILY_ORDER_CODE_SHA256
    # The only actual receipts used here are published source-capacity counts.
    one, two = reserve.authenticate_capacities(first, second)
    assert one["qualified_independent_components"] == two["qualified_independent_components"] == 48
    assert tuple(reserve.FROZEN_PLAN.counts().values()) == (123, 109, 1796, 384)
    reject(lambda: reserve.authenticate_capacities(second, first), "authority changed bytes")
    check_release(check_partition())
    print("Verified invented complete-family reservations, reverse triad order, and both published source-only authorities.")


if __name__ == "__main__":
    check()
