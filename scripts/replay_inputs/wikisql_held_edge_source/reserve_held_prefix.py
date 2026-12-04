"""Reconstruct the first WikiSQL held search prefix without grading or selecting a panel."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-official-test-held-prefix-reservation-v1"
CAPACITY_PIN = "cbd2ee08522175752cf5553828ab1e0c6b529ae4b2a5330287bea8ebe840a282"
NOMINEE_STUDY = "kam-wikisql-development-flash-layer-band-owner-grade-v1"
NOMINEE_PROTOCOL_PIN = "5accc10c5cac2a918f6169ef43642a1996438e9aca4d14b0cfc5d59e76f5f1f4"
NOMINEE_HELD_PIN = "8eb47a50537617d0a3b8cdb4a0f82548f62c4206d2d2068d118ed43aa28bb549"
BANDS = ("1-8", "9-16", "17-24", "25-32")
SEEDS = (731201, 731211, 731221)
PRIOR_QUALIFIED, PREFIX_COUNT, ORIGINAL_POOL = 48, 123, 2412
MANIFEST = "prefix-reservation.safe.json"
CAPSULE = "prefix-reservation.private.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(path, pin):
    data = path.read_bytes()
    require(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin) and sha256(data).hexdigest() == pin,
            "reservation input commitment mismatch")
    return json.loads(data)


def admit_nominee(path, pin):
    receipt = read_pinned(path, pin)
    nominee = receipt.get("nominee")
    require(receipt.get("study") == NOMINEE_STUDY and receipt.get("decision") == "one_band_nominated"
            and nominee in BANDS and nominee in receipt.get("eligible_bands", [])
            and receipt.get("sources_paired") == PRIOR_QUALIFIED
            and tuple(receipt.get("fixed_seeds", ())) == SEEDS
            and receipt.get("protocol_sha256") == NOMINEE_PROTOCOL_PIN
            and receipt.get("public_held_gate_sha256") == NOMINEE_HELD_PIN
            and receipt.get("audit", {}).get("held_worlds_used_in_selection") is False,
            "a pinned positive development nominee is required")
    gate = receipt["bands"][nominee]["gate"]
    directional = ("point_at_least_0p20", "simultaneous_lower_positive", "all_three_fixed_fits_positive")
    require(gate.get("passes") is True and gate.get("positive_retention_minus_all_cut") is True
            and all(gate[direction].get(check) is True for direction in ("cut", "retention") for check in directional),
            "the development nominee failed its registered gate")
    return nominee


def check_counts(receipt):
    require(receipt.get("source_only") is True and receipt.get("searched_exhaustively") is False
            and receipt["required_independent_components"] == receipt["qualified_independent_components"] == PRIOR_QUALIFIED
            and receipt["population"]["test_components_after_all_exclusions"] == ORIGINAL_POOL
            and receipt["selected_search_counts"]["unreserved_test_components_inspected"] == PREFIX_COUNT,
            "the frozen capacity or inspected-prefix counts changed")


def original_prefix(families, rank, *, pool_count, prefix_count):
    """Return the full connected-component membership of the already inspected prefix."""
    require(0 < prefix_count <= pool_count == len(families), "the original family population changed")
    ranks = {root: rank(root) for root in families}
    require(len(set(ranks.values())) == len(ranks), "the original family rank is ambiguous")
    roots = sorted(ranks, key=ranks.__getitem__)[:prefix_count]
    # Rows carry table IDs only. Keep every member in case a later closure changes the canonical root.
    rows = [{"root": root, "members": sorted(families[root])} for root in roots]
    reserved_members(rows, rank, prefix_count)
    return rows


def reserved_members(rows, rank, prefix_count):
    require(len(rows) == prefix_count, "reservation prefix count changed")
    seen, ranks = set(), []
    for row in rows:
        require(set(row) == {"root", "members"}, "invalid reservation row schema")
        root = tuple(row["root"])
        members = [tuple(member) for member in row["members"]]
        require(members and all(len(member) == 2 and member[0] == "test" and
                                isinstance(member[1], str) and member[1] for member in members),
                "reservation contains a non-test or invalid table identity")
        require(root == members[0] and sorted(set(members)) == members and not seen.intersection(members),
                "invalid or overlapping reserved component membership")
        seen.update(members)
        ranks.append(rank(root))
    require(ranks == sorted(set(ranks)), "reservation prefix ordering changed")
    return frozenset(seen)


def owner_path(path, mode, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode,
            "expected an owner-only reservation path")


def authenticate_source(args, frozen, release):
    # Original helper authenticates the capacity byte pin and every pinned qualification code file.
    require(release.CAPACITY_SHA256 == CAPACITY_PIN, "the original capacity pin changed")
    receipt = release.admit_capacity(HERE / "capacity.safe.json")
    check_counts(receipt)
    frozen.require_pin(frozen.FALLBACK / "qualification.safe.json", receipt["prior_source_receipt_sha256"])
    lock = frozen.load_e641()
    require(lock["publisher_revision"] == receipt["publisher_revision"]
            and lock["archive_sha256"] == receipt["publisher_archive_sha256"], "publisher archive identity changed")
    expected_named = receipt["reservation_receipt"]["source_sha256"]["named earlier question/document reservation artifacts"]
    require(sorted({frozen.file_sha(path) for path in args.reserve}) == expected_named,
            "named historical reservation contents changed")
    inventory, reservations = frozen.load_prior(args, frozen.file_sha)
    require(reservations == receipt["reservation_receipt"], "historical reservations changed")
    owner_path(args.archive, 0o600)
    with TemporaryDirectory(prefix="kam-wikisql-old-prefix-") as temporary:
        root = Path(temporary)
        transport = frozen.source_members(args.archive, root, lock)
        _, _, families, population, matches = frozen.identities(root, lock, inventory)
    require(transport == receipt["transport"] and population == receipt["population"]
            and matches == receipt["prior_component_match_reasons"], "original family population or archive transport changed")
    return families


def load_reserved_members(bundle, manifest_pin):
    """Verify an owner capsule before excluding any component intersecting its table IDs."""
    owner_path(bundle, 0o700, directory=True)
    owner_path(bundle / MANIFEST, 0o600)
    summary = read_pinned(bundle / MANIFEST, manifest_pin)
    owner_path(bundle / CAPSULE, 0o600)
    capsule = read_pinned(bundle / CAPSULE, summary["capsule_sha256"])
    require(all(doc.get("study") == STUDY and doc.get("prior_capacity_sha256") == CAPACITY_PIN
                for doc in (summary, capsule))
            and summary.get("reserved_inspected_components") == PREFIX_COUNT
            and summary.get("old_pool_components") == ORIGINAL_POOL
            and summary.get("old_pool_untouched_components") == ORIGINAL_POOL - PREFIX_COUNT
            and summary.get("prior_qualified_components_covered") == PRIOR_QUALIFIED,
            "reservation capsule provenance or counts changed")
    import qualify_held as frozen

    members = reserved_members(capsule["rows"], lambda root: frozen.ordering("family", root), PREFIX_COUNT)
    require(len(members) == summary["reserved_test_tables"], "reservation capsule table count changed")
    return members


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "out", "development-receipt", "reserve-wtq", "reserve-tabfact", "reserve-oracle-parent",
                 "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--development-receipt-sha256", required=True)
    for name in ("reserve-tabver", "reserve"):
        parser.add_argument("--" + name, required=True, type=Path, action="append")
    args = parser.parse_args()
    nominee = admit_nominee(args.development_receipt, args.development_receipt_sha256)
    os.umask(0o077)
    owner_path(args.out, 0o700, directory=True)
    require(not any(args.out.iterdir()), "a fresh owner output directory is required")

    import materialize_held as release
    import qualify_held as frozen

    families = authenticate_source(args, frozen, release)
    rows = original_prefix(families, lambda root: frozen.ordering("family", root),
                           pool_count=ORIGINAL_POOL, prefix_count=PREFIX_COUNT)
    with TemporaryDirectory(prefix=".old-prefix-", dir=args.out) as temporary:
        root = Path(temporary)
        scope = {"study": STUDY, "prior_capacity_sha256": CAPACITY_PIN}
        capsule_pin = frozen.write(root / CAPSULE, scope | {"rows": rows})
        summary = scope | {
            "development_nominee": nominee, "development_receipt_sha256": args.development_receipt_sha256,
            "old_pool_components": ORIGINAL_POOL, "reserved_inspected_components": PREFIX_COUNT,
            "old_pool_untouched_components": ORIGINAL_POOL - PREFIX_COUNT,
            "prior_qualified_components_covered": PRIOR_QUALIFIED,
            "reserved_test_tables": sum(len(row["members"]) for row in rows),
            "selection_helper_sha256": frozen.file_sha(Path(__file__)), "capsule_sha256": capsule_pin,
            "new_held_panel_drawn": False,
        }
        manifest_pin = frozen.write(root / MANIFEST, summary)
        load_reserved_members(root, manifest_pin)
        root.rename(args.out / "prefix-reservation")
    print(json.dumps({"manifest_sha256": manifest_pin, **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
