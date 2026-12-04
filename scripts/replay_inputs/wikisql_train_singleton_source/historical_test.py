"""Admit only verified historical WikiSQL test table IDs and component memberships."""

from hashlib import sha256
from pathlib import Path

import reserve_triad_pool as reservation
from source_graph import HistoricalComponent, KINDS, Ref, Role, Row, is_slug, require, table_alias


COUNT_PROTOCOL_SHA256 = "186f7c6102eefb590de1df7945deea40283424482ba607e4ec8ff8d919a6c99c"
PARTITION_SHA256 = "ea76826ef78b953a8727cdd8139645dfb79ab5d42391fc615666fae9b8f73477"
THIRD_CAPACITY_SHA256 = "b0cfaf43039f10e265a425f48cb2b19648e32577e345f07b2cc867483d0d5ba5"
RESERVATION_CODE_SHA256 = "7ac61f910f3f698b8302649ff7b4a1853da8a4d2a692a4e6d1d85db6e2fbe595"
THIRD_PROTOCOL_SHA256 = "b544ee0dd5db0ff87fba6ddb0aef952dd6eaf94876e59ba9850cd07183abceef"
THIRD_PREFIX_COUNT = 101
TEST_ROLE_NAMES = ("prior-test-first-prefix", "prior-test-second-prefix", "prior-test-half-prefix", "prior-test-triad-reserve")


def canonical_file(path, limit):
    path = Path(path)
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and 0 < path.stat().st_size <= limit, "invalid-historical-test-authority-path")
    return path


def pinned_code(path, pin):
    with canonical_file(path, 1_000_000).open("rb") as src:
        data = src.read(1_000_001)
    require(len(data) <= 1_000_000 and sha256(data).hexdigest() == pin, "historical-test-code-or-protocol-pin")


def authenticate_public_history(first_path, second_path, third_path):
    """Replay the exact three public capacity authorities without reading an owner capsule."""
    pinned_code(reservation.__file__, RESERVATION_CODE_SHA256)
    first_path, second_path, third_path = (canonical_file(path, 128_000)
                                           for path in (first_path, second_path, third_path))
    first, second = reservation.authenticate_capacities(first_path, second_path)
    third = reservation.read_pinned(third_path, THIRD_CAPACITY_SHA256)
    plan = reservation.FROZEN_PLAN
    require(third["study"] == "kam-wikisql-publisher-test-half-confirmation-handoff-v1"
            and third["status"] == "source-capacity-pass" and third["source_only"] is True
            and third["model_evaluated"] is False and third["nominee"] == "9-12" and third["parent_band"] == "9-16"
            and third["confirmation_protocol_sha256"] == THIRD_PROTOCOL_SHA256
            and third["prefix_manifest_sha256"] == reservation.FIRST_PREFIX_MANIFEST_SHA256
            and third["prior_capacity_sha256"] == reservation.FIRST_CAPACITY_SHA256
            and third["second_capacity_sha256"] == reservation.SECOND_CAPACITY_SHA256
            and third["pool_partition_sha256"] == PARTITION_SHA256
            and all(third[key] == first[key] for key in ("publisher_revision", "publisher_archive_sha256", "tokenizer_sha256")),
            "wrong-third-test-source-authority")
    require(third["required_independent_components"] == third["qualified_independent_components"] == reservation.PUBLISHED
            and third["selected_reserved_family_overlap"] == 0 and
            third["historic_inspected_prefix_components"] == [plan.first_prefix, plan.second_prefix]
            and third["separate_triad_reserved_components"] == plan.triad_pool
            and third["half_pool_components"] == plan.counts()["half_pool"]
            and third["selected_search_counts"]["unreserved_test_components_inspected"] == THIRD_PREFIX_COUNT,
            "wrong-historical-test-prefix-counts")
    return first, second, third


def unavailable_roles():
    return tuple(Role(name, "unavailable", (), None, (), dict.fromkeys(KINDS, "unavailable"),
                      frozenset({"source_unavailable", "metadata_only", "test_questions_sealed"}))
                 for name in TEST_ROLE_NAMES)


def roles_from_memberships(publisher, groups):
    """Convert authenticated component rows to graph references. Never pass inferred groups."""
    plan = reservation.FROZEN_PLAN
    # Preserve the exact ascending half trial order authenticated by load_reservation.
    half = groups["half_pool"]
    half_trials = reservation.half_trial_families(groups)
    require(tuple(half_trials) == tuple(row["root"] for row in half) and len(half) >= THIRD_PREFIX_COUNT,
            "historical-half-test-order-changed")
    keys = {key: Ref(publisher, "test", key[1]) for name in reservation.GROUPS
            for row in groups[name] for key in row["members"]}
    require(len(keys) == plan.original_tables, "historical-test-table-inventory-changed")
    rows = tuple(Row(ref, frozenset({table_alias(ref)})) for ref in sorted(keys.values()))
    components = tuple(HistoricalComponent(PARTITION_SHA256, tuple(keys[key] for key in row["members"]))
                       for name in reservation.GROUPS for row in groups[name])
    require(len(components) == plan.original_roots, "historical-test-component-inventory-changed")
    cohorts = (groups["first_held_prefix"], groups["second_held_prefix"], half[:THIRD_PREFIX_COUNT], groups["triad_pool"])
    counts = (plan.first_prefix, plan.second_prefix, THIRD_PREFIX_COUNT, plan.triad_pool)
    authority_pins = (reservation.FIRST_CAPACITY_SHA256, reservation.SECOND_CAPACITY_SHA256, THIRD_CAPACITY_SHA256,
                      reservation.SOURCE_PROTOCOL_SHA256)
    roles, seen = [], set()
    for name, cohort, count, pin in zip(TEST_ROLE_NAMES, cohorts, counts, authority_pins, strict=True):
        require(len(cohort) == count, "historical-test-role-component-count-changed")
        members = tuple(sorted(keys[key] for key in reservation.member_keys(cohort)))
        require(len(members) >= count and seen.isdisjoint(members), "historical-test-role-members-overlap")
        seen.update(members)
        roles.append(Role(name, "partial", (PARTITION_SHA256, pin), len(members), members,
                          dict.fromkeys(KINDS, "unavailable") | {"table-id": "complete"},
                          frozenset({"alias_projection_partial", "metadata_only", "test_questions_sealed"})))
    return rows, components, tuple(roles)


def load_historical_test(publisher, bundle, third_receipt=None, *, first_receipt=None, second_receipt=None,
                         count_protocol=None):
    """Resolve an optional complete old test-ID capsule for the phase-2 source census."""
    require(is_slug(publisher), "publisher-namespace-required-for-historical-test")
    replay_root = reservation.HERE.parents[1]
    old_source = replay_root / "wikisql_held_edge_source"
    protocol = count_protocol or replay_root / "wikisql_train_singleton_source/COUNT_PROTOCOL.md"
    pinned_code(protocol, COUNT_PROTOCOL_SHA256)
    lineage = {"count_protocol_sha256": COUNT_PROTOCOL_SHA256,
               "historical_test_loader_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    if bundle is None:
        return (), (), unavailable_roles(), lineage
    bundle = Path(bundle)
    require(bundle.is_absolute() and bundle.resolve(strict=True) == bundle and bundle.is_dir(),
            "historical-test-bundle-path")
    authenticate_public_history(first_receipt or old_source / "capacity.safe.json",
                                second_receipt or old_source / "qualification-band-confirmation.safe.json",
                                third_receipt or replay_root / "oracle_value_path/wikisql_held_half_confirmation/qualification.safe.json")
    manifest, groups = reservation.load_reservation(bundle, PARTITION_SHA256)
    require(manifest["source_only"] is True and manifest["contains_case_rows_or_answer_roles"] is False
            and manifest["half_trial_order"] == "original family order", "unsafe-or-different-test-membership-capsule")
    rows, components, roles = roles_from_memberships(publisher, groups)
    lineage.update(historical_test_partition_sha256=PARTITION_SHA256,
                   historical_test_first_capacity_sha256=reservation.FIRST_CAPACITY_SHA256,
                   historical_test_second_capacity_sha256=reservation.SECOND_CAPACITY_SHA256,
                   historical_test_third_capacity_sha256=THIRD_CAPACITY_SHA256,
                   historical_test_reservation_code_sha256=RESERVATION_CODE_SHA256)
    return rows, components, roles, lineage
