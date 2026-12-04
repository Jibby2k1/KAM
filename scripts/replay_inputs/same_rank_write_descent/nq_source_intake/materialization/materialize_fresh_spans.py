"""Issue one exact, separately registered fresh NQ span capsule without inference."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from importlib.util import find_spec
import hmac
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import fresh_nq_geometry as geometry
import nq_parquet_source as parquet
import run_source_census as census
import source_components as graph
import train_annotation as annotation


FRESH_PROTOCOL_SHA256 = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
SOURCE_STUDY = "kam-nq-fresh-publisher-train-hf-parquet-source-v1"
WIRE_STUDY = "kam-nq-fresh-source-span-token-wire-v1"
RANGES_STUDY = "kam-nq-fresh-source-span-geometry-ranges-v1"
RECEIPT_STUDY = "kam-nq-fresh-source-span-materializer-receipt-v1"
BANDS = ("2k-4k", "4k-8k")
ROLES = {"engineering": 8, "confirmation": 48}
WORLDS = ("intact", "removed", "sham")
CONTROLS = ("removed", "sham", "donor")
KEY_DOMAIN = b"kam-nq-fresh-source:v1:membership-key:"
CASE_DOMAIN = b"kam-nq-fresh-source:v1:case:"
MODEL_STATES = {"seeds": [731201, 731211, 731221], "arms": ["top4-linear", "top4-silu"], "ages": [64, 256]}
LINEAGE = ("protocol_sha256", "metadata_sha256", "history_ledger_sha256", "tokenizer_sha256",
           "tokenizer_config_sha256", "graph_sha256", "geometry_sha256", "annotation_sha256")
MEMBERSHIP_FIELDS = set(LINEAGE) | {
    "study", "role", "candidate_scope", "first_passing_prefix", "membership_key_sha256", "rows"
}
ROW_FIELDS = {"case_hmac", "band", "source_member", "line_ordinal", "geometry_sha256"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(census.json_bytes(value)).hexdigest()


def case_id(key, source_id):
    return hmac.digest(key, CASE_DOMAIN + graph.canonical_id(source_id).encode("ascii"), "sha256").hex()


def registered_source(source, registered, metadata, key):
    require(source["study"] == SOURCE_STUDY and source["status"] == "provisional_capacity_pass"
            and source["provisional_membership_sealed"] is True and source["model_run"] is False
            and source["worker_tokens_materialized"] is False and source["mechanism_or_score_used"] is False
            and source["source_container"] == "official_hf_default_train_parquet"
            and source["overlap_scope"] == "authenticated_known_roles_only"
            and source["original_gcs_member_byte_equivalence_claimed"] is False,
            "fresh source receipt does not certify a provisional HF role seal")
    require(source["hf_revision"] == parquet.REVISION and source["hf_original_builder_sha256"] == parquet.BUILDER_SHA256
            and source["metadata_sha256"] == parquet.AUTHORITY_SHA256
            and source["registered_prefix_plan"] == list(parquet.PREFIX_PLAN)
            and source["tokenizer_sha256"] == census.TOKENIZER_PIN
            and source["tokenizer_config_sha256"] == census.TOKENIZER_CONFIG_PIN,
            "source registry or registered tokenizer differs")
    first = source["first_passing_prefix"]
    require(type(first) is int and first in parquet.PREFIX_PLAN, "unknown first-passing HF prefix")
    ladder = tuple(n for n in parquet.PREFIX_PLAN if n <= first)
    receipts = source["prefixes"]
    require(type(receipts) is list and len(receipts) == len(ladder)
            and [item["prefix"] for item in receipts] == list(ladder)
            and all(item["provisional_gate_passed"] is (i == len(ladder) - 1) for i, item in enumerate(receipts)),
            "recorded source did not stop at its first passing prefix")
    for width, item in zip(ladder, receipts, strict=True):
        require(item["shards"] == [name for name, _, _ in registered[:width]],
                "source receipt shard order does not reproduce its registry")
    names = receipts[-1]["shards"]
    require(source["source_metadata"] == [metadata[name] for name in names],
            "source receipt members do not match exact registered byte authority")
    require(type(key) is bytes and len(key) == 32 and sha256(KEY_DOMAIN + key).hexdigest() == source["membership_key_sha256"],
            "owner membership key commitment differs")
    counts = {}
    per_shard = receipts[-1]["by_shard"]
    require(set(per_shard) == set(names), "the source receipt omits a qualifying prefix row count")
    for name, report in per_shard.items():
        first_count, second_count = report["rows_first_pass"], report["rows_second_pass"]
        require(type(first_count) is int and first_count > 0 and first_count == second_count,
                "two-pass source row count does not reproduce before membership")
        counts[name] = first_count
    role_pins = source["membership_files_sha256"]
    require(set(role_pins) == set(ROLES) and all(graph.DIGEST.fullmatch(pin) for pin in role_pins.values())
            and len(set(role_pins.values())) == len(ROLES), "provisional roles lack distinct byte commitments")
    return counts


def admit_role_seals(source, seals, counts):
    require(set(seals) == set(ROLES), "both blind provisional membership roles are required")
    identities, references = set(), set()
    for role, members in seals.items():
        require(type(members) is dict and set(members) == MEMBERSHIP_FIELDS
                and members["study"] == census.MEMBERSHIP_STUDY and members["role"] == role
                and members["candidate_scope"] == "provisional_known_overlap_only"
                and members["membership_key_sha256"] == source["membership_key_sha256"]
                and members["first_passing_prefix"] == source["first_passing_prefix"]
                and all(members[k] == source[k] for k in LINEAGE),
                "sealed role differs from its source authority")
        rows = members["rows"]
        require(type(rows) is list and len(rows) == 2 * ROLES[role], "registered role size differs")
        for index, row in enumerate(rows):
            require(type(row) is dict and set(row) == ROW_FIELDS and row["band"] == BANDS[index // ROLES[role]]
                    and type(row["case_hmac"]) is str and graph.DIGEST.fullmatch(row["case_hmac"])
                    and type(row["geometry_sha256"]) is str and graph.DIGEST.fullmatch(row["geometry_sha256"])
                    and type(row["source_member"]) is str and row["source_member"] in counts
                    and type(row["line_ordinal"]) is int and 1 <= row["line_ordinal"] <= counts[row["source_member"]],
                    "sealed member ordering, digest or one-based reference differs")
            ref = (row["source_member"], row["line_ordinal"])
            require(row["case_hmac"] not in identities and ref not in references,
                    "two provisional roles share an identity or source row")
            identities.add(row["case_hmac"])
            references.add(ref)
    return seals


def pinned_modules(source):
    modules = {"base_driver_sha256": census, "graph_sha256": graph, "geometry_sha256": geometry,
               "annotation_sha256": annotation, "container_restoration_sha256": parquet}
    for field, module in modules.items():
        require(census.module_hash(module) == source[field], "loaded source machinery differs from source receipt")
    for field, name in (("driver_sha256", "run_hf_train_census"), ("history_projector_sha256", "history_inventory")):
        spec = find_spec(name)
        require(spec is not None and spec.origin is not None, "a source authority dependency is missing")
        census.pinned_bytes(Path(spec.origin), source[field], check_only=True)


def selected_parquet_rows(member, requested_ordinals, expected_count):
    """Open only selected groups and restore only the already committed row ordinals."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    require(census.snapshot(member.source) == member.initial, "authenticated publisher member changed before replay")
    member.source.seek(0)
    source = pq.ParquetFile(member.source)
    require(source.metadata.num_rows == expected_count
            and len(source.schema_arrow.names) == len(parquet.TRAIN_FIELD_ORDER)
            and set(source.schema_arrow.names) == set(parquet.TRAIN_FIELD_ORDER),
            "publisher schema or recorded exact row count differs")
    cuts = sorted(requested_ordinals)
    require(len(cuts) == len(set(cuts)) and all(type(i) is int and 1 <= i <= expected_count for i in cuts),
            "one-based selection is outside the authenticated member")
    rows, first, consumed = {}, 1, 0
    for group in range(source.num_row_groups):
        size = source.metadata.row_group(group).num_rows
        stop = first + size
        start_index = consumed
        while consumed < len(cuts) and cuts[consumed] < stop:
            consumed += 1
        if consumed > start_index:
            ordinals = cuts[start_index:consumed]
            physical = source.read_row_group(group, columns=list(parquet.TRAIN_FIELD_ORDER), use_threads=False)
            require(physical.num_rows == size, "publisher group row count differs from its footprint")
            selection = pa.array([i - first for i in ordinals], type=pa.int64())
            selected = physical.take(selection).to_pylist()
            for ordinal, original in zip(ordinals, selected, strict=True):
                rows[ordinal] = parquet.restore_example(original)
        first = stop
    require(first == expected_count + 1 and set(rows) == set(cuts)
            and census.snapshot(member.source) == member.initial,
            "selected publisher row count, address or file identity differs")
    return rows


def valid_words(values, limit):
    return type(values) is list and bool(values) and all(type(i) is int and 0 <= i < limit for i in values)


def represented_span_geometry(payload):
    geometry_receipt = payload["geometry"]
    width, receiver, target, views = (payload[name] for name in ("prompt_width", "receiver", "target", "views"))
    require(type(width) is int and geometry.LOWER < width <= geometry.UPPER
            and payload["band"] == (BANDS[0] if width <= geometry.DIVIDER else BANDS[1])
            and type(receiver) is int and 0 <= receiver < width and valid_words(target, 128000)
            and 1 <= len(target) <= 32 and width + len(target) <= 8192,
            "recorded band, native width or answer continuation differs")
    require(type(views) is dict and set(views) == set(WORLDS) and all(
        valid_words(view, 128256) and len(view) == width and tuple(view[:len(geometry.HEADER)]) == geometry.HEADER
        and tuple(view[-len(geometry.SUFFIX):]) == geometry.SUFFIX for view in views.values()
    ), "registered native words or chat width differ")
    require(payload["target_sha256"] == geometry.ids_sha(target)
            and payload["views_sha256"] == {name: geometry.ids_sha(views[name]) for name in WORLDS},
            "geometry word commitments differ")
    edits = geometry_receipt["edits_relative_to_intact_article"]
    require(set(edits) == set(CONTROLS) and geometry_receipt["canonical_visible_alias_counts"] == [1, 0, 1],
            "registered exact donor and literal geometry are missing")
    positions = {name: edits[name]["prompt_tokens"] for name in CONTROLS}
    rows = []
    for name in CONTROLS:
        interval = positions[name]
        require(type(interval) is list and len(interval) == 2 and all(type(i) is int for i in interval)
                and 0 <= interval[0] < interval[1] <= receiver, "an intervention reaches the native question receiver")
        rows.append(range(*interval))
    require(len({len(row) for row in rows}) == 1 and len(set().union(*map(set, rows))) == 3 * len(rows[0])
            and positions["removed"] == geometry_receipt["annotated_witness"]["prompt_tokens"],
            "authored and same-article spans differ or overlap")
    intact = views["intact"]
    donor = intact[rows[-1].start:rows[-1].stop]
    for name, rng in zip(CONTROLS[:2], rows[:2], strict=True):
        require(intact[rng.start:rng.stop] != donor
                and views[name] == intact[:rng.start] + donor + intact[rng.stop:],
                "native evidence or sham edits do not reproduce the same donor injection")
    return positions


def materialize(membership, source_reader, render, key, bindings):
    require(membership["role"] == bindings["role"], "selected role differs from the preregistered output")
    roster = membership["rows"]
    wanted = defaultdict(list)
    for row in roster:
        wanted[row["source_member"]].append(row["line_ordinal"])
    selected = {}
    for name, ordinals in wanted.items():
        originals = source_reader(name, tuple(ordinals))
        require(type(originals) is dict and set(originals) == set(ordinals), "source selector changed an opaque row ordinal")
        selected.update({(name, ordinal): originals[ordinal] for ordinal in ordinals})
    wire_rows, range_rows = [], []
    rates, witness_tokens = Counter(), 0
    for row in roster:
        ref = (row["source_member"], row["line_ordinal"])
        original = selected.pop(ref)
        require(row["case_hmac"] == case_id(key, original["example_id"]),
                "opaque case does not match its original publisher identity and sealed ordinal")
        status, payload = render(original)
        require(status == "eligible" and type(payload) is dict, "a sealed case cannot reproduce source qualification")
        replay = census.capture_geometry(payload, original, *ref)
        require(replay.band == row["band"] and replay.pitch == row["geometry_sha256"],
                "re-rendered target, width, bands or geometry digest differ from source membership")
        positions = represented_span_geometry(payload)
        common = {"id": row["case_hmac"], "prompt_width": payload["prompt_width"], "receiver": payload["receiver"]}
        wire_rows.append(common | {"views": payload["views"], "target": payload["target"]})
        range_rows.append(common | {"edit_ranges": [positions]})
        rates[row["band"]] += 1
        witness_tokens += positions["removed"][1] - positions["removed"][0]
    require(not selected and rates == dict.fromkeys(BANDS, ROLES[bindings["role"]]), "sealed width allocation changed")
    wire = {"study": WIRE_STUDY, **bindings, "rows": wire_rows}
    ranges = {"study": RANGES_STUDY, **bindings, "wire_sha256": digest(wire), "rows": range_rows}
    receipt = {
        "study": RECEIPT_STUDY, **bindings, "wire_sha256": digest(wire), "ranges_sha256": digest(ranges),
        "membership_key_sha256": membership["membership_key_sha256"], "first_passing_prefix": membership["first_passing_prefix"],
        "articles": len(roster), "articles_by_width": dict(rates), "authenticated_source_members_read": len(wanted),
        "exact_ordinal_case_and_geometry_replays": len(roster), "exact_same_donor_pairs": len(roster),
        "witness_tokens_total": witness_tokens, "model_state_roster": MODEL_STATES,
        "roles_disjoint_checks_passed": True, "source_scope": membership["candidate_scope"],
        "model_run": False, "outcomes_read": False, "unselected_source_rows_rendered": False,
    }
    return wire, ranges, receipt


def write_once(out, wires):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out), "materialization output already exists")
    pending = Path(mkdtemp(prefix=".nq-fresh-spans-", dir=out.parent))
    try:
        for name, payload in zip(("token-wire.private.json", "source-ranges.private.json", "materialization.safe.json"),
                                 wires, strict=True):
            census.write_private(pending / name, payload)
        require(not os.path.lexists(out), "materialization output already exists")
        os.rename(pending, out)
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def run(args):
    census.owner_directory(args.source_directory)
    census.owner_directory(args.out.parent)
    require(not os.path.lexists(args.out), "materialization output already exists")
    require(args.protocol_sha256 == FRESH_PROTOCOL_SHA256, "fresh materialization protocol is not the frozen design")
    census.pinned_bytes(args.protocol, FRESH_PROTOCOL_SHA256, check_only=True)
    census.pinned_bytes(args.source_protocol, args.source_protocol_sha256, check_only=True)
    source = census.decode_json(census.pinned_bytes(args.source_directory / "source-capacity.safe.json",
                                                    args.source_receipt_sha256, private=True))
    require(source["protocol_sha256"] == args.source_protocol_sha256, "source protocol differs from its sealed receipt")
    named_history = source["additional_known_history"]["named_sources"]
    require(graph.DIGEST.fullmatch(args.history_ledger_sha256)
            and source["history_ledger_sha256"] == args.history_ledger_sha256
            and type(named_history) is dict and bool(named_history),
            "source seal lacks the independently pinned expanded history projection")
    pinned_modules(source)
    registered, metadata = parquet.load_registry(args.authority)
    key = census.owner_key(args.hmac_key)
    counts = registered_source(source, registered, metadata, key)
    roles = {role: census.decode_json(census.pinned_bytes(args.source_directory / f"{role}.private.json",
                        source["membership_files_sha256"][role], private=True)) for role in ROLES}
    members = admit_role_seals(source, roles, counts)[args.role]
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = geometry.load_archived_helpers()
    bindings = {"protocol_sha256": args.protocol_sha256, "source_protocol_sha256": args.source_protocol_sha256,
                "source_receipt_sha256": args.source_receipt_sha256, "membership_sha256": source["membership_files_sha256"][args.role],
                "source_registry_sha256": parquet.AUTHORITY_SHA256, "role": args.role}
    with ExitStack() as stack:
        def read_source(name, ordinals):
            member = parquet.open_train_shard(stack, args.shard_root, name, metadata[name])
            return selected_parquet_rows(member, ordinals, counts[name])

        material = materialize(members, read_source, lambda row: geometry.render_candidate(row, tokenizer, helpers),
                               key, bindings)
    material[-1].update(history_ledger_sha256=args.history_ledger_sha256,
                        expanded_history_status_by_role={name: facts["status"] for name, facts in named_history.items()},
                        expanded_history_unavailable_roles=sorted(source["additional_known_history"]["unavailable"]))
    write_once(args.out, material)
    print(digest(material[-1]), "materialization.safe.json")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("protocol", "source-protocol", "source-directory", "authority", "shard-root",
                "tokenizer-root", "hmac-key", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    for key in ("protocol-sha256", "source-protocol-sha256", "source-receipt-sha256", "history-ledger-sha256"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--role", choices=tuple(ROLES), required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
