"""Partition authenticated WikiSQL test families without any source or model reads."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-three-fact-family-reservation-v1"
FAMILY_ORDER_STUDY = "kam-wikisql-official-test-held-edge-source-v1"
SOURCE_PROTOCOL_SHA256 = "bb24af71e8d3e3c6f7612f162d5e74fcbc5b9e0e9538b37da84f70d9c4b8eaa8"
FIRST_CAPACITY_SHA256 = "cbd2ee08522175752cf5553828ab1e0c6b529ae4b2a5330287bea8ebe840a282"
SECOND_CAPACITY_SHA256 = "5a8fb26b1f23d609ad71844f9c9309be03f7c61ef97d98108e0b837f6fd5bec4"
FIRST_PREFIX_MANIFEST_SHA256 = "5dd38efb94bfa4987f608ea9132d7544b5bf33ee465212b0f9fccc3cdab831af"
FAMILY_ORDER_CODE_SHA256 = "67106a87f78da5fd77e44af6d45736ffa8b4c0968c3aecc0b9284a16a57b6864"
CONFIRMATION_PROTOCOL_SHA256 = "8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb"
MANIFEST = "triad-family-reservation.safe.json"
CAPSULE = "triad-family-reservation.private.json"
GROUPS = ("first_held_prefix", "second_held_prefix", "half_pool", "triad_pool")
PUBLISHED = 48


@dataclass(frozen=True)
class PartitionPlan:
    original_roots: int
    original_tables: int
    first_prefix: int
    second_prefix: int
    triad_pool: int

    def counts(self):
        numbers = (self.original_roots, self.original_tables, self.first_prefix, self.second_prefix, self.triad_pool)
        require(all(type(value) is int and value > 0 for value in numbers)
                and self.original_roots <= self.original_tables
                and self.first_prefix + self.second_prefix + self.triad_pool < self.original_roots,
                "invalid original population, inspected-prefix, or triad-pool counts")
        half = self.original_roots - self.first_prefix - self.second_prefix - self.triad_pool
        return dict(zip(GROUPS, (self.first_prefix, self.second_prefix, half, self.triad_pool), strict=True))


FROZEN_PLAN = PartitionPlan(2412, 2537, 123, 109, 384)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def family_order(root):
    """Byte-identical original qualify_held.ordering("family", root)."""
    return digest(canonical((FAMILY_ORDER_STUDY, "family", (root,))))


def table_key(item):
    require(isinstance(item, (list, tuple)) and len(item) == 2 and item[0] == "test"
            and type(item[1]) is str and bool(item[1]) and "\x00" not in item[1],
            "expected one official-test table identity")
    return tuple(item)


def family_row(root, members):
    root = table_key(root)
    members = sorted(table_key(member) for member in members)
    require(members and root == members[0] and len(set(members)) == len(members),
            "the family root must be its first canonical table and membership must be unique")
    return {"root": root, "members": members}


def validate_groups(groups, plan):
    counts = plan.counts()
    require(set(groups) == set(GROUPS) and all(len(groups[name]) == size for name, size in counts.items()),
            "source family group counts changed")
    roots, all_members = [], set()
    canonical_groups = {}
    for name in GROUPS:
        normalized = []
        for row in groups[name]:
            require(type(row) is dict and set(row) == {"root", "members"},
                    "the private family capsule may contain only roots and table members")
            normalized_row = family_row(row["root"], row["members"])
            require([table_key(key) for key in row["members"]] == normalized_row["members"],
                    "source family members lost their canonical order")
            roots.append(normalized_row["root"])
            members = normalized_row["members"]
            require(all_members.isdisjoint(members), "a table identity belongs to multiple reserved components")
            all_members.update(members)
            normalized.append(normalized_row)
        canonical_groups[name] = normalized
    ranks = [family_order(root) for root in roots]
    require(ranks == sorted(set(ranks)) and len(all_members) == plan.original_tables,
            "original family ordering or complete historical table population changed")
    return canonical_groups


def member_keys(rows):
    return frozenset(table_key(key) for row in rows for key in row["members"])


def exclude_components(families, reserved_members):
    """After an additional join, block every current component touching any prior table."""
    reserved = frozenset(table_key(key) for key in reserved_members)
    return {root: members for root, members in families.items()
            if reserved.isdisjoint(table_key(member) for member in members)}


def partition_families(families, *, first_reserved_members=None, second_reserved_members=None, plan=FROZEN_PLAN):
    """Use the original archive identity mapping and form four disjoint ordered pools."""
    counts = plan.counts()
    require(len(families) == plan.original_roots, "the original eligible family count changed")
    ordered = [family_row(root, families[root]) for root in sorted(families, key=family_order)]
    groups, offset = {}, 0
    for name in GROUPS:
        stop = offset + counts[name]
        groups[name] = ordered[offset:stop]
        offset = stop
    groups = validate_groups(groups, plan)
    for name, recorded in zip(GROUPS[:2], (first_reserved_members, second_reserved_members), strict=True):
        if recorded is not None:
            expected = frozenset(table_key(key) for key in recorded)
            require(expected == member_keys(groups[name]), "a sealed historical prefix reservation disagrees with the exact replay")
    return groups


def triad_trial_families(groups):
    """Return the reserved triad candidates in reverse original family order."""
    return {row["root"]: tuple(row["members"]) for row in reversed(groups["triad_pool"])}


def half_trial_families(groups):
    """Return the opposite safe pool in the original family order."""
    return {row["root"]: tuple(row["members"]) for row in groups["half_pool"]}


def read_pinned(path, pin):
    raw = Path(path).read_bytes()
    require(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin) and digest(raw) == pin,
            "a family reservation authority changed bytes")
    return json.loads(raw)


def authenticate_capacities(first_path, second_path):
    """Read only the two published source-capacity receipts and verify both prefix counts."""
    first = read_pinned(first_path, FIRST_CAPACITY_SHA256)
    second = read_pinned(second_path, SECOND_CAPACITY_SHA256)
    require(first.get("study") == FAMILY_ORDER_STUDY
            and first.get("searched_exhaustively") is False
            and first.get("private_candidate_rows_or_roles_written") is False
            and first["code_sha256"]["qualify_held.py"] == FAMILY_ORDER_CODE_SHA256
            and second.get("study") == "kam-wikisql-publisher-test-band-confirmation-handoff-v1"
            and second.get("nominee") == "9-16"
            and second.get("prior_capacity_sha256") == FIRST_CAPACITY_SHA256
            and second.get("prefix_manifest_sha256") == FIRST_PREFIX_MANIFEST_SHA256
            and second.get("confirmation_protocol_sha256") == CONFIRMATION_PROTOCOL_SHA256
            and second.get("selected_reserved_family_overlap") == 0,
            "unexpected prior source-capacity authority or disjointness lineage")
    for receipt, inspected in ((first, FROZEN_PLAN.first_prefix), (second, FROZEN_PLAN.second_prefix)):
        population = receipt["population"]
        require(receipt.get("status") == "source-capacity-pass" and receipt.get("source_only") is True
                and receipt.get("model_evaluated") is False
                and receipt["required_independent_components"] == receipt["qualified_independent_components"] == PUBLISHED
                and population["test_components_after_all_exclusions"] == FROZEN_PLAN.original_roots
                and population["remaining_test_tables"] == FROZEN_PLAN.original_tables
                and receipt["selected_search_counts"]["unreserved_test_components_inspected"] == inspected,
                "a prior capacity or inspected-prefix count changed")
    require(all(first[name] == second[name] for name in ("publisher_revision", "publisher_archive_sha256",
                                                         "tokenizer_sha256", "transport", "population",
                                                         "prior_component_match_reasons"))
            and second["old_pool_components"] == FROZEN_PLAN.original_roots
            and second["prior_prefix_excluded_components"] == FROZEN_PLAN.first_prefix
            and second["remaining_test_identity_components"] == FROZEN_PLAN.original_roots - FROZEN_PLAN.first_prefix,
            "the second inspected walk did not start from the same original post-history population")
    return first, second


def release_lineage():
    return {"study": STUDY, "source_protocol_sha256": SOURCE_PROTOCOL_SHA256,
            "first_capacity_sha256": FIRST_CAPACITY_SHA256, "second_capacity_sha256": SECOND_CAPACITY_SHA256,
            "first_prefix_manifest_sha256": FIRST_PREFIX_MANIFEST_SHA256,
            "family_order_code_sha256": FAMILY_ORDER_CODE_SHA256,
            "triad_trial_order": "reverse original family order", "half_trial_order": "original family order"}


def verify_protocol(path=HERE / "SOURCE_PROTOCOL.md"):
    require(digest(Path(path).read_bytes()) == SOURCE_PROTOCOL_SHA256, "the frozen three-fact source protocol changed")


def owner_path(path, directory=False):
    info = path.lstat()
    kind, mode = (stat.S_ISDIR, 0o700) if directory else (stat.S_ISREG, 0o600)
    require(kind(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode,
            "the family reservation requires private regular files and owner directories")


def write_private(path, value):
    raw = canonical(value) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
    return digest(raw)


def summarize_groups(groups, plan, capsule_sha256):
    return release_lineage() | {
        "source_only": True, "contains_case_rows_or_answer_roles": False, "capsule_sha256": capsule_sha256,
        "original_root_count": plan.original_roots, "original_table_count": plan.original_tables,
        "remaining_root_count": plan.original_roots - plan.first_prefix - plan.second_prefix,
        "root_counts": plan.counts(), "table_counts": {name: len(member_keys(rows)) for name, rows in groups.items()},
        "group_sha256": {name: digest(canonical(rows)) for name, rows in groups.items()},
    }


def load_reservation(bundle, manifest_sha256, *, plan=FROZEN_PLAN):
    """Load a frozen owner-only capsule and recheck its entire table partition."""
    bundle = Path(bundle)
    owner_path(bundle, directory=True)
    owner_path(bundle / MANIFEST)
    owner_path(bundle / CAPSULE)
    manifest = read_pinned(bundle / MANIFEST, manifest_sha256)
    capsule_pin = manifest["capsule_sha256"]
    capsule = read_pinned(bundle / CAPSULE, capsule_pin)
    require(set(capsule) == {"study", "groups"} and capsule["study"] == STUDY, "unexpected private family capsule schema")
    groups = validate_groups(capsule["groups"], plan)
    require(manifest == summarize_groups(groups, plan, capsule_pin), "family reservation summary did not replay")
    return manifest, groups


def write_reservation(out, groups, *, plan=FROZEN_PLAN):
    """Atomically seal the private root/membership partition and an aggregate manifest."""
    out = Path(out)
    owner_path(out, directory=True)
    require(not any(out.iterdir()), "family reservation needs a fresh owner destination")
    verify_protocol()
    verified = validate_groups(groups, plan)
    with TemporaryDirectory(prefix=".triad-reservation-", dir=out) as temporary:
        staged = Path(temporary)
        capsule_pin = write_private(staged / CAPSULE, {"study": STUDY, "groups": verified})
        receipt = summarize_groups(verified, plan, capsule_pin)
        manifest_pin = write_private(staged / MANIFEST, receipt)
        load_reservation(staged, manifest_pin, plan=plan)
        bundle = out / "reservation"
        staged.rename(bundle)
    return bundle, manifest_pin, receipt
