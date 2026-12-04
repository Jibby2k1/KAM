"""Source-only disjoint Texas propagation enrollment with two fixed late-site indices."""

from argparse import ArgumentParser
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from unittest.mock import patch

import issue_replication as previous
import issue_texas_prefill as original_issuer
import membership
import projected_complement
import qualify_causal

import propagation_membership


STUDY = "kam-census-texas-propagation-source-v1"
ROLE_DOMAIN = "kam-census-texas-propagation-role-v1"
WIRE_STUDY = "kam-census-texas-propagation-wire-v1"
OWNER_STUDY = "kam-census-texas-propagation-owner-v1"
QUOTAS = (6, 6, 6, 6)
TOOL_FILES = {"PROSPECT.md", "propagation_membership.py", "issue_propagation.py", "fixture_propagation.py"}
SOURCE_PINS = {
    "membership": "008cc64b012c4600f2ee2f7bc54f378374e9ae9b7663567f994cc3fa04a45c0f",
    "projected_complement": "576ae0adeeb426e5c848875645b76974a6d5ce658845b7fb22746acc58056f90",
    "issue_replication": "fcd4e7656176867e018ede9ada0848d5954e7efd1aadeb70e8c78f519cca9d62",
    "issue_texas_prefill": "7e5d5cef6501c1cce86e148d1070b4bf000d94b67f4ffa45c018de0730d78111",
    "qualify_causal": "78ba0050602a52009771551c0eecf421510b19d036f21473e17c888504cd25e2",
}
require = membership.require


def project_fresh(args, ancestor, history, more_history, roles, previous_causal_key, previous_layer8_key):
    """Reuse the exact archive pipeline, extending its identity resolver before values."""
    def resolve_four(old_roles, locators, scope, causal_key):
        first_three = membership.resolve(old_roles, locators, scope, causal_key)
        return propagation_membership.extend(first_three, more_history, locators, scope, previous_layer8_key)

    with patch.object(projected_complement, "resolve", resolve_four):
        data, reserved = projected_complement.project_texas(
            args.archive_dir, args.acquisition, args.capacity, ancestor, history, roles, previous_causal_key)
    audit = dict(data.audit, expected_complement_if_retained_all_structurally_qualified=36,
                 previous_layer8_structurally_qualified_unissued=36)
    return projected_complement.Complement(data.tracts, audit), reserved


def late_sites(roles, grid, assistant_suffix):
    """Align the single final menu payload word and final assistant colon word."""
    first = grid.items[0]
    last_menu = first.menu_words[-1][1]-1
    colon = grid.answer_readout_index
    for item, prefixed in zip(grid.items, grid.input_ids, strict=True):
        if not (item.menu_words[-1][0] <= last_menu == item.menu_words[-1][1]-1
                and last_menu == len(item.ids)-len(assistant_suffix)-1
                and item.ids[-len(assistant_suffix):] == assistant_suffix
                and colon == len(prefixed)-1 and prefixed[-2:] == qualify_causal.PREFIX_IDS
                and grid.preoption_index < last_menu < grid.answer_prefix_start < colon
                and tuple(prefixed[last_menu+1:grid.answer_prefix_start]) == assistant_suffix):
            raise roles.GeometryStop("late_position_not_final_menu_or_assistant_colon")
    for left, right, _kind, _rows in grid.edges:
        if (grid.items[left].menu_words != grid.items[right].menu_words
                or grid.input_ids[left][grid.preoption_index+1:] != grid.input_ids[right][grid.preoption_index+1:]):
            raise roles.GeometryStop("paired_late_sites_or_menu_words_changed")
    return {"answer_prefix_colon": colon, "last_menu_token": last_menu}


def nominate(roles, data, reserved, codec, key, assistant_suffix):
    require(roles.STUDY == ROLE_DOMAIN and len(reserved) == 120
            and all(row.county not in reserved for row in data.tracts), "previous source role entered new numeric complement")
    bare = roles.qualify_grid

    def extended(views, native_codec, *, max_tokens):
        grid = qualify_causal.qualify_registered_grid(roles, bare, views, native_codec, max_tokens=max_tokens)
        late_sites(roles, grid, assistant_suffix)
        return grid

    with patch.object(roles, "qualify_grid", extended):
        assigned = roles.select_ohio(data.tracts, owner_key=key, codec=codec, candidate_limit=8,
                                     max_tokens=160, quotas=QUOTAS)
    require(reserved.isdisjoint(nominee.candidate.county for _, nominee in assigned.assigned),
            "selected propagation family overlaps an earlier source role")
    summary = dict(assigned.audit, state="Texas", excluded_before_numeric_decode=len(reserved))
    summary["qualified_unissued_counties"] = summary["eligible_counties"]-summary["selected_families"]
    return roles.Selection(assigned.assigned, summary)


def compile_new_role(roles, selected, key, assistant_suffix):
    independent = FunctionType(previous.compile_replication.__code__, previous.compile_replication.__globals__ | {
        "ROLE_DOMAIN": ROLE_DOMAIN, "WIRE_STUDY": WIRE_STUDY, "OWNER_STUDY": OWNER_STUDY,
    }, "compile_distinct_propagation_role")
    wire, orientation = independent(roles, selected, key)
    by_id = {roles.opaque(key, "family", nominee.candidate.county): late_sites(roles, nominee.positions[position], assistant_suffix)
             for position, nominee in selected.assigned}
    require(len(by_id) == 24, "one exact late-site binding per new case required")
    for case in wire["cases"]:
        case["late_sites"] = by_id[case["id"]]
    return wire, orientation


def check_stage(args):
    root = args.stage_manifest.parent.resolve()
    raw = original_issuer.read_signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    entries = {}
    for line in raw.splitlines():
        pin, name = line.split("  ")
        require(original_issuer.PIN.fullmatch(pin) and Path(name).name == name
                and name not in ("", ".", "..") and name not in entries, "invalid source protocol stage manifest")
        path = root / name
        require(path.is_file() and not path.is_symlink(), "stage has a nonregular member")
        original_issuer.read_signed(path, pin)
        entries[name] = pin
    require(Path(__file__).resolve().parent == Path(propagation_membership.__file__).resolve().parent == root
            and TOOL_FILES.issubset(entries) and args.protocol.resolve() == root / "PROSPECT.md"
            and entries["PROSPECT.md"] == args.protocol_sha256, "stage does not bind the propagation source-only prospect")
    for name, expected in SOURCE_PINS.items():
        spec = find_spec(name)
        require(spec is not None and spec.origin, "exact source-stage ancestor is unavailable")
        original_issuer.read_signed(Path(spec.origin), expected)


def publish(args, custody, source, selection, compiled):
    custody.owner_dir(args.out)
    final = args.out / f"texas-propagation-source-{args.job}"
    require(not os.path.lexists(final), "fresh source output stage required")
    with TemporaryDirectory(dir=args.out, prefix=".texas-propagation-") as temporary:
        stage = Path(temporary) / "seal"
        stage.mkdir(mode=0o700)
        hashes = {}
        if compiled is not None:
            wire, orient = compiled
            (stage / "propagation-worker").mkdir(mode=0o700)
            (stage / "propagation-owner").mkdir(mode=0o700)
            hashes = {
                "propagation_wire_sha256": custody.exclusive_write(stage / "propagation-worker" / "wire.private.json", wire),
                "propagation_orientation_sha256": custody.exclusive_write(stage / "propagation-owner" / "orientation.private.json", orient),
            }
        report = {
            "study": STUDY, "job_id": args.job, "stage_sha256": args.stage_sha256, "protocol_sha256": args.protocol_sha256,
            "previous_stock_issuance_sha256": membership.STOCK_RECEIPT,
            "previous_causal_issuance_sha256": membership.CAUSAL_RECEIPT,
            "previous_replication_issuance_sha256": propagation_membership.REPLICATION_RECEIPT,
            "original_confirmation_reservation_sha256": membership.CONFIRM_RESERVATION,
            "prior_roles_by_counties": [48,24,24,24], "source_projection": source.audit,
            "geometry": selection.audit, "geometry_pass": compiled is not None,
            "issued_families_by_target_row": list(QUOTAS) if compiled is not None else [0]*4,
            "issued_views": 864 if compiled is not None else 0,
            "target_swaps": 864 if compiled is not None else 0, "equal_target_swaps": 432 if compiled is not None else 0,
            "fixed_late_sites": ["answer_prefix_colon", "last_menu_token"],
            "old_orientation_label_arrays_decoded": False, "old_confirmation_geometry_read": False,
            "old_confirmation_reserved_membership_only": True, "old_confirmation_role_modified": False,
            "confirmation_model_inputs_opened_or_regenerated": False, "prediction_tape_opened": False,
            "model_run": False, "individual_records_exported": False, "artifacts": hashes,
        }
        fingerprint = custody.exclusive_write(stage / "issuance.safe.json", report)
        os.rename(stage, final)
    return final / "issuance.safe.json", fingerprint


def run(args):
    phase = "source and membership authority"
    try:
        require(original_issuer.JOB.fullmatch(args.job), "invalid source role job identity")
        check_stage(args)
        ancestor, custody, codec_authority, numerical = original_issuer.load_dependencies()
        old_roles = membership.load_prior_roles(args.stock_role, args.causal_role)
        replication = propagation_membership.admit_prior_replication(args.replication_role)
        old_causal_key = custody.signed_key(args.causal_key, membership.CAUSAL_KEY)
        old_layer8_key = custody.signed_key(args.replication_key, propagation_membership.REPLICATION_KEY)
        require(args.key_sha256 not in (membership.CAUSAL_KEY, old_roles.old_stock_key_sha256,
                                        propagation_membership.REPLICATION_KEY), "new role reuses an earlier commitment")
        new_key = custody.signed_key(args.key, args.key_sha256)
        roles = original_issuer.texas_roles()
        roles.STUDY = membership.CAUSAL_DOMAIN
        phase = "identifier-only exclusions and complementary source projection"
        data, reserved = project_fresh(args, ancestor, old_roles, replication, roles, old_causal_key, old_layer8_key)
        roles.STUDY = ROLE_DOMAIN
        phase = "fresh paired exact token and late-position qualification"
        codec = numerical.NumericalCodec(args.model_root)
        selection = nominate(roles, data, reserved, codec, new_key, codec_authority.ASSISTANT_SUFFIX)
        compiled = compile_new_role(roles, selection, new_key, codec_authority.ASSISTANT_SUFFIX) if selection.audit["source_passed"] else None
        return publish(args, custody, data, selection, compiled)
    except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas propagation source-only stop at {phase} ({type(error).__name__}).") from None


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "capacity", "stock-role", "causal-role", "replication-role",
                 "causal-key", "replication-key", "key", "model-root", "protocol", "stage-manifest", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("protocol-sha256", "stage-sha256", "key-sha256", "job"):
        parser.add_argument("--"+name, required=True)
    path, fingerprint = run(parser.parse_args())
    print(fingerprint, path.name)


if __name__ == "__main__":
    main()
