"""Rebuild the shared WikiSQL source population in owner-only custody."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from reserve_triad_pool import (
    FIRST_PREFIX_MANIFEST_SHA256, authenticate_capacities, partition_families, verify_protocol,
)


HELD_SOURCE = Path(__file__).resolve().parents[2] / "wikisql_held_edge_source"
sys.path.insert(0, str(HELD_SOURCE))
import materialize_held as release  # noqa: E402
import qualify_held as frozen  # noqa: E402
import reserve_held_prefix as prefix  # noqa: E402


def add_population_args(parser):
    for name in ("archive", "prefix-bundle", "reserve-wtq", "reserve-tabfact", "reserve-oracle-parent",
                 "reserve-twowiki-dev", "reserve-twowiki-train"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix-manifest-sha256", required=True)
    for name in ("reserve-tabver", "reserve"):
        parser.add_argument("--" + name, type=Path, required=True, action="append")


@contextmanager
def verified_population(args):
    verify_protocol()
    prefix.require(args.prefix_manifest_sha256 == FIRST_PREFIX_MANIFEST_SHA256,
                   "the original inspected-prefix manifest changed")
    cap_path = HELD_SOURCE / "capacity.safe.json"
    first, second = authenticate_capacities(cap_path, HELD_SOURCE / "qualification-band-confirmation.safe.json")
    prefix.require(release.admit_capacity(cap_path) == first, "the original source qualification code or authority changed")
    prefix.check_counts(first)
    locked_members = prefix.load_reserved_members(args.prefix_bundle, args.prefix_manifest_sha256)
    lock = frozen.load_e641()
    frozen.require_pin(frozen.FALLBACK / "qualification.safe.json", first["prior_source_receipt_sha256"])
    prefix.require(lock["publisher_revision"] == first["publisher_revision"]
                   and lock["archive_sha256"] == first["publisher_archive_sha256"], "publisher archive lineage changed")
    expected_named = first["reservation_receipt"]["source_sha256"]["named earlier question/document reservation artifacts"]
    prefix.require(sorted({frozen.file_sha(path) for path in args.reserve}) == expected_named,
                   "named historical reservation inputs changed")
    inventory, history = frozen.load_prior(args, frozen.file_sha)
    prefix.require(history == first["reservation_receipt"], "historical reservations changed")
    prefix.owner_path(args.archive, 0o600)
    with TemporaryDirectory(prefix="kam-wikisql-independent-source-") as work:
        directory = Path(work)
        transport = frozen.source_members(args.archive, directory, lock)
        tables, questions, families, population, matches = frozen.identities(directory, lock, inventory)
        prefix.require(transport == first["transport"] and population == first["population"]
                       and matches == first["prior_component_match_reasons"],
                       "the original source graph, transport or historical match reasons changed")
        groups = partition_families(families, first_reserved_members=locked_members)
        yield directory, tables, questions, groups, first, second
