"""Source-only enrollment for the independent Texas layer-8 causal replication."""

from argparse import ArgumentParser
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import issue_texas_prefill as prior
import qualify_causal

import membership
import projected_complement
from projected_complement import project_texas


STUDY = "kam-census-texas-layer8-replication-source-v1"
ROLE_DOMAIN = "kam-census-texas-layer8-replication-role-v1"
WIRE_STUDY = "kam-census-texas-layer8-replication-wire-v1"
OWNER_STUDY = "kam-census-texas-layer8-replication-owner-v1"
QUOTAS = (6, 6, 6, 6)
CODE_PINS = {"issue_texas_prefill": "7e5d5cef6501c1cce86e148d1070b4bf000d94b67f4ffa45c018de0730d78111",
             "qualify_causal": "78ba0050602a52009771551c0eecf421510b19d036f21473e17c888504cd25e2"}
TOOL_FILES = {"membership.py", "projected_complement.py", "issue_replication.py",
              "fixture_replication.py", "SOURCE_PROSPECT.md", "REPLICATION_PROSPECT.md"}
require = membership.require


def qualify_complement(roles, projection, reserved, codec, key):
    require(roles.STUDY == ROLE_DOMAIN and len(reserved) == 96
            and all(row.county not in reserved for row in projection.tracts), "unexpected new role or excluded numeric row")
    bare = roles.qualify_grid

    def qualify(views, view_codec, *, max_tokens):
        return qualify_causal.qualify_registered_grid(roles, bare, views, view_codec, max_tokens=max_tokens)

    with patch.object(roles, "qualify_grid", qualify):
        selection = roles.select_ohio(projection.tracts, owner_key=key, codec=codec, candidate_limit=8,
                                      max_tokens=160, quotas=QUOTAS)
    require(reserved.isdisjoint(nominee.candidate.county for _, nominee in selection.assigned),
            "new matched county appeared in protected historical roles")
    summary = dict(selection.audit, state="Texas", excluded_before_numeric_decode=len(reserved))
    summary["qualified_unissued_counties"] = summary["eligible_counties"]-summary["selected_families"]
    return roles.Selection(selection.assigned, summary)


def compile_replication(roles, selection, key):
    """Use the established causal grid and emit a single independently scoped role."""
    require(roles.STUDY == ROLE_DOMAIN and selection.audit["source_passed"] is True
            and selection.audit["matched_position_counts"] == list(QUOTAS) and len(selection.assigned) == 24,
            "exact balanced layer-8 replication role did not qualify")
    views, cases, folders, labels = [], [], [], {}
    for position, nominee in selection.assigned:
        candidate = nominee.candidate
        family = roles.opaque(key, "family", candidate.county)
        grid = nominee.positions[position]
        local = []
        for item, words in zip(grid.items, grid.input_ids, strict=True):
            source = item.source
            identity = roles.opaque(key, "view", family, source.assignment_index, source.menu_order)
            local.append(identity)
            require(identity not in labels, "duplicate blind view identifier")
            views.append({"id": identity, "case_id": family, "input_ids": words})
            labels[identity] = {"id": identity, "family": family, "position": position,
                                "assignment_index": source.assignment_index, "menu_order": source.menu_order,
                                "answer_token_id": qualify_causal.ANSWER_IDS[source.answer_index]}
        edges = []
        for a, b, kind, physical_rows in grid.edges:
            left, right = sorted((local[a], local[b]))
            effect = roles.opaque(key, "edge", family, left, right, kind)
            edges.append({"id": effect, "left": left, "right": right, "kind": kind, "changed_rows": physical_rows})
        cases.append({"id": family, "target_row": position, "row_spans": grid.row_spans, "value_spans": grid.value_spans,
                      "preoption_index": grid.preoption_index, "answer_prefix_start": grid.answer_prefix_start,
                      "answer_readout_index": grid.answer_readout_index, "pairs": sorted(edges, key=lambda item: item["id"])})
        folders.append({"family": family, "position": position, "county": candidate.county,
                        "carrier_rows": [vars(row).copy() for row in candidate.carriers], "foil_row": vars(candidate.foil).copy()})
    views.sort(key=lambda item: (roles.opaque(key, "wire-order", item["id"]), item["id"]))
    require(len(views) == len(labels) == 864 and len({row["id"] for row in cases}) == len(folders) == 24,
            "the exact layer-8 source grid changed before issuance")
    wire = {"study": WIRE_STUDY, "rows": views, "cases": sorted(cases, key=lambda item: item["id"])}
    owner = {"study": OWNER_STUDY, "rows": [labels[view["id"]] for view in views],
             "source_families": sorted(folders, key=lambda item: item["family"])}
    return wire, owner


def check_stage(args):
    root = args.stage_manifest.parent.resolve()
    raw = prior.read_signed(args.stage_manifest, args.stage_sha256).decode("ascii", "strict")
    registered = {}
    for line in raw.splitlines():
        pin, name = line.split("  ")
        require(prior.PIN.fullmatch(pin) and Path(name).name == name and name not in ("", ".", "..")
                and name not in registered, "invalid prospective source stage")
        path = root / name
        require(path.is_file() and not path.is_symlink(), "stage contains a nonregular file")
        prior.read_signed(path, pin)
        registered[name] = pin
    for module in (membership, projected_complement):
        require(Path(module.__file__).resolve().parent == root, "imported numeric source module drifted from stage")
    require(Path(__file__).resolve().parent == root and TOOL_FILES.issubset(registered)
            and args.protocol.resolve() == root / "SOURCE_PROSPECT.md"
            and registered[args.protocol.name] == args.protocol_sha256, "new source prospect or implementation not sealed")
    for name, expected in CODE_PINS.items():
        spec = find_spec(name)
        require(spec is not None and spec.origin, "exact legacy source helper unavailable")
        prior.read_signed(Path(spec.origin), expected)
    return registered["REPLICATION_PROSPECT.md"]


def publish(args, custody, source, selection, compiled, role_prospect):
    custody.owner_dir(args.out)
    final = args.out / f"texas-layer8-replication-source-{args.job}"
    require(not os.path.lexists(final), "immutable owner source stage path required")
    with TemporaryDirectory(dir=args.out, prefix=".texas-layer8-source-") as temporary:
        stage = Path(temporary) / "sealed"
        stage.mkdir(mode=0o700)
        hashes = {}
        if compiled is not None:
            wire, owner = compiled
            (stage / "replication-worker").mkdir(mode=0o700)
            (stage / "replication-owner").mkdir(mode=0o700)
            hashes = {
                "replication_wire_sha256": custody.exclusive_write(stage / "replication-worker" / "wire.private.json", wire),
                "replication_orientation_sha256": custody.exclusive_write(stage / "replication-owner" / "orientation.private.json", owner),
            }
        report = {
            "study": STUDY, "job_id": args.job, "stage_sha256": args.stage_sha256, "protocol_sha256": args.protocol_sha256,
            "proposed_layer8_measurement_prospect_sha256": role_prospect,
            "old_stock_issuance_sha256": membership.STOCK_RECEIPT, "old_causal_issuance_sha256": membership.CAUSAL_RECEIPT,
            "old_confirmation_reservation_sha256": membership.CONFIRM_RESERVATION, "reserved_counts": [48,24,24],
            "old_label_arrays_decoded": False, "old_confirmation_geometry_read": False,
            "old_confirmation_handle_pointers_read": True, "old_confirmation_role_modified": False,
            "source_projection": source.audit, "geometry": selection.audit, "geometry_pass": compiled is not None,
            "families_by_position": list(QUOTAS) if compiled else [0]*4, "model_views_issued": 864 if compiled else 0,
            "target_swap_pairs_issued": 864 if compiled else 0, "equal_target_swap_pairs_issued": 432 if compiled else 0,
            "confirmation_opened_or_regenerated": False, "model_run": False, "prediction_tape_opened": False,
            "individual_records_exported": False, "artifacts": hashes,
        }
        digest = custody.exclusive_write(stage / "issuance.safe.json", report)
        os.rename(stage, final)
    return final / "issuance.safe.json", digest


def run(args):
    step = "source and membership authorities"
    try:
        require(prior.JOB.fullmatch(args.job), "invalid exact source job identity")
        measurement_prospect = check_stage(args)
        ancestor, custody, _, numerical = prior.load_dependencies()
        previous = membership.load_prior_roles(args.stock_role, args.causal_role)
        old_key = custody.signed_key(args.causal_key, membership.CAUSAL_KEY)
        require(args.key_sha256 not in (membership.CAUSAL_KEY, previous.old_stock_key_sha256),
                "new causal role reuses an earlier HMAC commitment")
        key = custody.signed_key(args.key, args.key_sha256)
        roles = prior.texas_roles()
        roles.STUDY = membership.CAUSAL_DOMAIN
        step = "identifier-only reservations and complement projection"
        projection, reserved = project_texas(args.archive_dir, args.acquisition, args.capacity, ancestor,
                                            previous, roles, old_key)
        roles.STUDY = ROLE_DOMAIN
        step = "replication-only exact tokenizer qualification"
        codec = numerical.NumericalCodec(args.model_root)
        chosen = qualify_complement(roles, projection, reserved, codec, key)
        compiled = compile_replication(roles, chosen, key) if chosen.audit["source_passed"] else None
        return publish(args, custody, projection, chosen, compiled, measurement_prospect)
    except (ValueError, OSError, TypeError, KeyError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Texas layer-8 source-only stop at {step} ({type(error).__name__}).") from None


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "capacity", "stock-role", "causal-role", "causal-key", "key",
                 "model-root", "protocol", "stage-manifest", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("protocol-sha256", "stage-sha256", "key-sha256", "job"):
        cli.add_argument(f"--{name}", required=True)
    path, digest = run(cli.parse_args())
    print(digest, path.name)


if __name__ == "__main__":
    main()
