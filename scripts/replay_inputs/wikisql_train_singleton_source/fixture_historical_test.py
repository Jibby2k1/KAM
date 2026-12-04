"""Generated full-sized capsule and source-authority tests. No real capsule is used."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import historical_test as test_history
import reserve_triad_pool as reservation
from source_graph import KINDS


PUBLISHER = "generated-wikisql"


def rejects(action, reason):
    try:
        action()
    except ValueError as exc:
        assert reason in str(exc), str(exc)
    else:
        raise AssertionError(f"incorrectly admitted {reason}")


def fake_first_and_second(root):
    plan = reservation.FROZEN_PLAN
    common = dict(status="source-capacity-pass", source_only=True, model_evaluated=False,
                  required_independent_components=48, qualified_independent_components=48,
                  population={"test_components_after_all_exclusions": plan.original_roots,
                              "remaining_test_tables": plan.original_tables},
                  publisher_revision="generated-fixture", publisher_archive_sha256="a" * 64,
                  tokenizer_sha256="b" * 64, transport={}, prior_component_match_reasons={})
    first = common | dict(study=reservation.FAMILY_ORDER_STUDY, searched_exhaustively=False,
                         private_candidate_rows_or_roles_written=False,
                         code_sha256={"qualify_held.py": reservation.FAMILY_ORDER_CODE_SHA256},
                         selected_search_counts={"unreserved_test_components_inspected": plan.first_prefix})
    first_path = root / "first.safe.json"
    first_pin = reservation.write_private(first_path, first)
    second = common | dict(study="kam-wikisql-publisher-test-band-confirmation-handoff-v1", nominee="9-16",
                          prior_capacity_sha256=first_pin, prefix_manifest_sha256=reservation.FIRST_PREFIX_MANIFEST_SHA256,
                          confirmation_protocol_sha256=reservation.CONFIRMATION_PROTOCOL_SHA256,
                          selected_reserved_family_overlap=0, old_pool_components=plan.original_roots,
                          prior_prefix_excluded_components=plan.first_prefix,
                          remaining_test_identity_components=plan.original_roots-plan.first_prefix,
                          selected_search_counts={"unreserved_test_components_inspected": plan.second_prefix})
    second_path = root / "second.safe.json"
    second_pin = reservation.write_private(second_path, second)
    return first, first_path, first_pin, second_path, second_pin


def fake_capsule(root):
    plan = reservation.FROZEN_PLAN
    all_roots = [("test", f"generated-root-{i:04d}") for i in range(plan.original_roots)]
    all_members = {node: (node, ("test", f"generated-sibling-{i:04d}")) if i < plan.original_tables-plan.original_roots
                   else (node,) for i, node in enumerate(all_roots)}
    groups = reservation.partition_families(all_members)
    bundle = root / "reservation"
    bundle.mkdir(mode=0o700)
    capsule_pin = reservation.write_private(bundle / reservation.CAPSULE, {"study": reservation.STUDY, "groups": groups})
    manifest = reservation.summarize_groups(groups, plan, capsule_pin)
    manifest_pin = reservation.write_private(bundle / reservation.MANIFEST, manifest)
    return bundle, manifest_pin, all_members


def third_capacity(root, earlier, first_pin, second_pin, partition_pin, inspected=101):
    plan = reservation.FROZEN_PLAN
    fields = {key: earlier[key] for key in ("publisher_revision", "publisher_archive_sha256", "tokenizer_sha256")}
    third = fields | dict(study="kam-wikisql-publisher-test-half-confirmation-handoff-v1",
        status="source-capacity-pass", source_only=True, model_evaluated=False, nominee="9-12", parent_band="9-16",
        confirmation_protocol_sha256=test_history.THIRD_PROTOCOL_SHA256,
        prefix_manifest_sha256=reservation.FIRST_PREFIX_MANIFEST_SHA256, prior_capacity_sha256=first_pin,
        second_capacity_sha256=second_pin, pool_partition_sha256=partition_pin, required_independent_components=48,
        qualified_independent_components=48, selected_reserved_family_overlap=0,
        historic_inspected_prefix_components=[plan.first_prefix, plan.second_prefix],
        separate_triad_reserved_components=plan.triad_pool, half_pool_components=plan.counts()["half_pool"],
        selected_search_counts={"unreserved_test_components_inspected": inspected})
    path = root / f"third-{inspected}.safe.json"
    pin = reservation.write_private(path, third)
    return path, pin


def verify_roles(rows, components, roles, all_members, partition_pin):
    plan = reservation.FROZEN_PLAN

    def original_rank(ref):
        data = json.dumps((reservation.FAMILY_ORDER_STUDY, "family", (ref,)), separators=(",", ":"),
                          ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        return sha256(data).digest()

    original = sorted(all_members, key=original_rank)
    first_end = plan.first_prefix
    second_end = first_end + plan.second_prefix
    half_end = second_end + test_history.THIRD_PREFIX_COUNT
    expected_roots = (original[:first_end], original[first_end:second_end], original[second_end:half_end],
                      original[-plan.triad_pool:])
    assert tuple(role.name for role in roles) == test_history.TEST_ROLE_NAMES
    assert len(rows) == plan.original_tables and len(components) == plan.original_roots
    assert all(row.ref.publisher == PUBLISHER and row.ref.split == "test" and
               {key.kind for key in row.aliases} == {"table-id"} for row in rows)
    assert all(group.authority_sha256 == partition_pin for group in components)
    assert sum(map(lambda group: len(group.members), components)) == len(rows)
    assert frozenset(row.ref for row in rows) == frozenset(ref for group in components for ref in group.members)
    for role, roots in zip(roles, expected_roots, strict=True):
        assert {ref.table_id for ref in role.members} == {key[1] for tree in roots for key in all_members[tree]}
        assert role.expected_members == len(role.members) and role.status == "partial" and partition_pin in role.authority_sha256
        assert role.identity_coverage == dict.fromkeys(KINDS, "unavailable") | {"table-id": "complete"}
    untouched = original[half_end]
    assert all(untouched[1] not in {ref.table_id for ref in role.members} for role in roles)
    assert any(untouched[1] in {ref.table_id for ref in group.members} for group in components)


def fixture():
    with TemporaryDirectory() as temporary, ExitStack() as stack:
        root = Path(temporary).resolve()
        first, first_path, first_pin, second_path, second_pin = fake_first_and_second(root)
        stack.enter_context(patch.object(reservation, "FIRST_CAPACITY_SHA256", first_pin))
        stack.enter_context(patch.object(reservation, "SECOND_CAPACITY_SHA256", second_pin))
        bundle, partition_pin, all_members = fake_capsule(root)
        protocol = root / "COUNT_PROTOCOL.md"
        protocol.write_text("Invented permitted source boundary.\n")
        protocol_pin = sha256(protocol.read_bytes()).hexdigest()
        third_path, third_pin = third_capacity(root, first, first_pin, second_pin, partition_pin)
        for name, pin in (("PARTITION_SHA256", partition_pin), ("THIRD_CAPACITY_SHA256", third_pin),
                          ("COUNT_PROTOCOL_SHA256", protocol_pin)):
            stack.enter_context(patch.object(test_history, name, pin))
        options = dict(first_receipt=first_path, second_receipt=second_path, count_protocol=protocol)
        rows, components, roles, lineage = test_history.load_historical_test(PUBLISHER, bundle, third_path, **options)
        verify_roles(rows, components, roles, all_members, partition_pin)
        assert lineage["historical_test_partition_sha256"] == partition_pin and lineage["count_protocol_sha256"] == protocol_pin
        assert all(len(value) == 64 for value in lineage.values()) and "generated-root" not in json.dumps(lineage)

        with patch.object(reservation, "load_reservation", side_effect=AssertionError("unexpected owner access")):
            no_rows, no_components, missing, no_lineage = test_history.load_historical_test(
                PUBLISHER, None, root / "missing-safe.json", **options)
        assert no_rows == no_components == () and len(missing) == 4
        assert all(role.status == "unavailable" and not role.members and not role.authority_sha256 for role in missing)
        assert set(no_lineage) == {"count_protocol_sha256", "historical_test_loader_sha256"}
        rejects(lambda: test_history.load_historical_test(PUBLISHER, bundle, first_path, **options), "changed bytes")

        bad_third_path, bad_third_pin = third_capacity(root, first, first_pin, second_pin, partition_pin, inspected=102)
        with patch.object(test_history, "THIRD_CAPACITY_SHA256", bad_third_pin):
            rejects(lambda: test_history.load_historical_test(PUBLISHER, bundle, bad_third_path, **options), "prefix-counts")
        capsule = bundle / reservation.CAPSULE
        capsule.write_bytes(capsule.read_bytes().replace(b"generated-root", b"corrupted-root", 1))
        rejects(lambda: test_history.load_historical_test(PUBLISHER, bundle, third_path, **options), "changed bytes")
        corrupt_protocol = root / "wrong-protocol.md"
        corrupt_protocol.write_text("different scope\n")
        rejects(lambda: test_history.load_historical_test(PUBLISHER, None, count_protocol=corrupt_protocol), "protocol-pin")


if __name__ == "__main__":
    fixture()
    print("Generated historical test-ID capsule, immutable prefix, absence and tamper fixtures passed.")
