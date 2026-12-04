"""Reconstruct only the new protected NQ basis, optimizer and development roles."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import prefix45_intake as intake
import materialize_fresh_spans as legacy
import materialize_prefix27_role as custody


prefix, census, graph, parquet = intake.prefix, intake.census, intake.graph, intake.parquet
require = intake.require
REGISTRATION = "kam-nq-write-learning-materialization-registration-v1"
STUDY = "kam-nq-write-learning-role-materialization-v1"
TOKEN_STUDY = "kam-nq-write-learning-token-wire-v1"
RANGE_STUDY = "kam-nq-write-learning-range-wire-v1"
ORIENTATION_STUDY = "kam-nq-write-learning-development-orientation-v1"
INTAKE_PIN = "2f913591676c79ec1f3336a7a80a3a07a7f3734d173128ea4e6b890bf046c390"
LEGACY_PIN = "97247b34e6cdaf7c2e5445db05e91a5ec82a38e25b7025558e31f0e0328221fd"
CUSTODY_PIN = "018096a4794971074aef0e70292eddb1714805af7ef57b78f34c964ae7e9f827"
ID_DOMAIN = b"kam:nq:write-learning-materialization:v1:case:"
VIEW_DOMAIN = b"kam:nq:write-learning-materialization:v1:development-view:"
SHORT_NAMES = {"I": "intact", "S": "sham", "R": "removed"}
BANKS = {"W": "removed", "C": "sham", "D": "donor"}
ROLE_COUNTS = {role: dict.fromkeys(graph.BANDS,count) for role,count in intake.ROLE_COUNTS.items()}
POINTER_FIELDS = {"case_hmac","component_hmac","band","source_member","line_ordinal","geometry_sha256"}
LINEAGE = ("protocol_sha256","publisher_registry_sha256","original_source_seal_sha256","prefix27_capacity_sha256",
           "prefix27_reservation_sha256","prefix27_membership_sha256","history_ledger_sha256",
           "tokenizer_sha256","tokenizer_config_sha256","intake_key_sha256","expanded_source_roster_sha256",
           "implementation_sha256")
pin = intake.prior.pin
digest = intake.prefix.canon_digest


def exact_replay(actual, expected):
    return census.json_bytes(actual) == census.json_bytes(expected)


def admit_source(registered, safe, receipt_pin, key):
    require(len(registered) == 45 and len({row["path"] for row in registered}) == 45,
            "exact 45-object immutable registry is required")
    require(type(key) is bytes and len(key) == 32 and pin(receipt_pin) and digest(safe) == receipt_pin,
            "independent completed intake receipt or protected key differs")
    key_pin = sha256(intake.KEY_DOMAIN+key).hexdigest()
    fixed = {"study":intake.STUDY,"protocol_sha256":intake.PROTOCOL,"implementation_sha256":INTAKE_PIN,
             "publisher_registry_sha256":prefix.AUTHORITY,"original_source_seal_sha256":prefix.OLD_SEAL,
             "prefix27_capacity_sha256":intake.prior.CAPACITY_PIN,"history_ledger_sha256":prefix.LEDGER,
             "tokenizer_sha256":census.TOKENIZER_PIN,"tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN,
             "intake_key_sha256":key_pin,"expanded_source_roster_sha256":digest(list(registered)),
             "prefix":45,"new_member_first_rank":28,"new_member_last_rank":45,
             "compressed_bytes":intake.acquired.TOTAL_BYTES,"new_member_compressed_bytes":intake.acquired.NEW_BYTES,
             "overlap_scope":intake.prior.SCOPE,"predecessor_held_membership_changed":False,
             "prefix27_role_pointers_resolved":96,"original_role_pointers_resolved":112,
             "all_45_graph_rows_projected_before_geometry":True,"predecessor_graph_exact":True,
             "source_capacity_passed":True,"membership_issued":True,"sealed_by_role_and_width":ROLE_COUNTS,
             "required_components_by_width":dict.fromkeys(graph.BANDS,intake.MINIMUM), **intake.FLAGS}
    require(type(safe) is dict and exact_replay({name:safe.get(name) for name in fixed},fixed)
            and all(pin(safe.get(name)) for name in LINEAGE),
            "source intake scope, graph authority or exact fresh role counts differ")
    pointers = safe.get("membership_sha256_by_role", {})
    require(set(pointers) == set(ROLE_COUNTS) and all(pin(value) for value in pointers.values())
            and len(set(pointers.values())) == len(ROLE_COUNTS),
            "source case memberships must be the three distinct committed authority files")
    return {Path(member["path"]).name:member for member in registered[27:]}


def admit_registration(registration, safe, *, protocol_sha256, source_seal_sha256):
    require(pin(protocol_sha256) and pin(source_seal_sha256)
            and protocol_sha256 not in (intake.PROTOCOL,intake.PRIOR_PROTOCOL,prefix.PROSPECT),
            "materialization requires its own separately committed protocol")
    expected = {"study":REGISTRATION,"protocol_sha256":protocol_sha256,"source_seal_sha256":source_seal_sha256,
                "source_roster_sha256":safe["expanded_source_roster_sha256"],
                "intake_implementation_sha256":safe["implementation_sha256"],
                "membership_sha256_by_role":safe["membership_sha256_by_role"],"role_counts_by_width":ROLE_COUNTS,
                "authorize_training_labels_for":["basis","optimizer"],"development_orientation_owner_only":True,
                "model_execution_authorized":False,"scoring_authorized":False}
    require(exact_replay(registration,expected), "materialization registration authorizes a different source, role or purpose")


def admit_pointers(pointers, safe, appended):
    require(type(pointers) is dict and set(pointers) == set(ROLE_COUNTS), "exact new role set is required")
    published = safe["membership_sha256_by_role"]
    output, identities, references = {}, set(), set()
    for role, per_band in intake.ROLE_COUNTS.items():
        payload = pointers[role]
        expected = {"study":intake.POINTER_STUDY, **{name:safe[name] for name in LINEAGE}, "role":role, "prefix":45}
        require(type(payload) is dict and set(payload) == {*expected,"rows"}
                and exact_replay({name:payload[name] for name in expected},expected)
                and digest(payload) == published[role] and type(payload["rows"]) is list
                and len(payload["rows"]) == len(graph.BANDS)*per_band,
                "unexpected role, lineage, extent or exact pointer commitment")
        output[role] = tuple(payload["rows"])
        for index, row in enumerate(output[role]):
            require(type(row) is dict and set(row) == POINTER_FIELDS
                    and row["band"] == graph.BANDS[index//per_band]
                    and type(row["source_member"]) is str and row["source_member"] in appended
                    and type(row["line_ordinal"]) is int and row["line_ordinal"] > 0
                    and all(pin(row[name]) for name in ("case_hmac","component_hmac","geometry_sha256")),
                    "a selected pointer is outside the fixed appended source or width order")
            ref = (row["source_member"],row["line_ordinal"])
            handles = {row["case_hmac"],row["component_hmac"]}
            require(len(handles) == 2 and not identities.intersection(handles) and ref not in references,
                    "protected roles share a source ordinal or case/component commitment")
            references.add(ref)
            identities.update(handles)
    return output


def replay(raw, pointer, key, lineage, render):
    source_id = graph.canonical_id(raw["example_id"])
    case = hmac.digest(key,intake.CASE_DOMAIN+source_id.encode("ascii"),"sha256").hex()
    require(hmac.compare_digest(case,pointer["case_hmac"]), "committed source case HMAC did not reproduce")
    status,payload = render(raw)
    require(status == "eligible" and type(payload) is dict, "qualified source could not replay its exact geometry")
    observed = census.capture_geometry(payload,raw,pointer["source_member"],pointer["line_ordinal"])
    require(observed.band == pointer["band"] and hmac.compare_digest(observed.pitch,pointer["geometry_sha256"]),
            "committed target, width band or geometry did not reproduce")
    native = legacy.represented_span_geometry(payload)
    question = payload["geometry"]["question_first_prompt_token"]
    width, target, receiver = (payload[name] for name in ("prompt_width","target","receiver"))
    full_length = width+len(target)-1
    require(full_length <= 8192 and type(question) is int and 0 <= question <= receiver
            and all(span[1] <= question for span in native.values()),
            "qualified answer continuation or source bank exceeded the registered reader geometry")
    context = bytes.fromhex(lineage["protocol_sha256"])+bytes.fromhex(case)
    identifier = hmac.digest(key,ID_DOMAIN+context,"sha256").hex()
    common = {"id":identifier,"width_band":pointer["band"],"prompt_width":width}
    views = {short:payload["views"][native_name] for short,native_name in SHORT_NAMES.items()}
    spans = {short:native[native_name] for short,native_name in BANKS.items()}
    token_row = {**common}
    range_row = {**common,"receiver":receiver}
    if lineage["role"] in ("basis","optimizer"):
        token_row.update(views=views,target=target)
        range_row["spans"] = spans
        orientation = None
    else:
        require(lineage["role"] == "development", "unregistered materialization lane")
        view_order = sorted(SHORT_NAMES,key=lambda name: hmac.digest(key,VIEW_DOMAIN+context+name.encode("ascii"),"sha256"))
        span_order = sorted(BANKS,key=spans.__getitem__)
        token_row["views"] = [views[name] for name in view_order]
        range_row["spans"] = [spans[name] for name in span_order]
        orientation = {**common,"view_roles":view_order,"span_roles":span_order,
                       "target":target,"target_sha256":payload["target_sha256"]}
    return token_row,range_row,orientation,full_length


def materialize(rows, *, source_reader, render, key, lineage, safe):
    files, model_lengths, written_ids, globally_read = {}, [], set(), set()
    role_stats = {}
    for role,per_band in intake.ROLE_COUNTS.items():
        pointers = rows[role]
        require(len(pointers) == len(graph.BANDS)*per_band, "incomplete registered source role")
        wanted, decoded = defaultdict(list), {}
        for pointer in pointers:
            wanted[pointer["source_member"]].append(pointer["line_ordinal"])
        for member,ordinals in wanted.items():
            selected = source_reader(member,tuple(ordinals))
            require(type(selected) is dict and set(selected) == set(ordinals), "selected replay returned other ordinals")
            for ordinal,raw in selected.items():
                address = (member,ordinal)
                require(address not in globally_read, "a source row was opened across two roles")
                globally_read.add(address)
                decoded[address] = raw
        header = {**lineage,"membership_sha256":safe["membership_sha256_by_role"][role],"role":role}
        wire = {"study":TOKEN_STUDY,**header,"rows":[]}
        ranges = {"study":RANGE_STUDY,**header,"rows":[]}
        labels = {"study":ORIENTATION_STUDY,**header,"rows":[]}
        conditioned = []
        for pointer in pointers:
            address = (pointer["source_member"],pointer["line_ordinal"])
            token_row,range_row,orientation,bound = replay(decoded.pop(address),pointer,key,header,render)
            require(token_row["id"] not in written_ids, "materialized role handles collide")
            written_ids.add(token_row["id"])
            wire["rows"].append(token_row)
            ranges["rows"].append(range_row)
            if orientation is not None:
                labels["rows"].append(orientation)
            conditioned.append(bound)
        require(not decoded and Counter(row["width_band"] for row in wire["rows"]) == ROLE_COUNTS[role],
                "source role replay left residual rows or changed width membership")
        ranges["wire_sha256"] = digest(wire)
        if role == "development":
            require(len(labels["rows"]) == len(wire["rows"]), "development roles are not fully oriented")
            labels.update(wire_sha256=digest(wire),ranges_sha256=digest(ranges))
            files["development/worker/tokens.private.json"] = wire
            files["development/worker/ranges.private.json"] = ranges
            files["development/owner/orientation.private.json"] = labels
        else:
            require(not labels["rows"], "training scope unexpectedly constructed a development grade tape")
            files[f"{role}/tokens.private.json"] = wire
            files[f"{role}/ranges.private.json"] = ranges
        model_lengths.extend(conditioned)
        role_stats[role] = {"cases":len(conditioned),"sealed_by_width":ROLE_COUNTS[role],
                            "maximum_prompt_plus_target_minus_one":max(conditioned),"physically_over_limit":0}
    receipt = {"study":STUDY,**lineage,"protocol_source_sha256":intake.PROTOCOL,
               "materialized_by_role":role_stats,"roles_share_no_source_pointer":True,
               "predecessor_source_or_membership_opened":False,"all_opened_shard_ranks_inside_28_to_45":True,
               "source_component_authority":"authenticated_source_seal_and_distinct_component_commitments",
               "component_hmac_recomputed":False,"model_run":False,"scoring_authorized":False,
               "development_targets_owner_only":True,"training_targets_present_only_for_basis_and_optimizer":True,
               "fit_worker_can_read_development_labels_from_training_bundle":False,
               "max_native_input_length":max(model_lengths),"native_input_limit":8192,
               "materialized_cases":len(model_lengths),"technical_violations":0,
               "artifact_sha256":{path:digest(value) for path,value in files.items()}}
    return files,receipt


def publish(out, files, receipt):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out) and set(files) == set(receipt["artifact_sha256"]),
            "a fresh owner-only complete bundle is required")
    with TemporaryDirectory(prefix=".nq-learning-materialization-",dir=out.parent) as scratch:
        stage = Path(scratch)/"materialized"
        stage.mkdir(mode=0o700)
        for dirname in ("basis","optimizer","development","development/worker","development/owner"):
            (stage/dirname).mkdir(mode=0o700)
        for relative,value in files.items():
            recorded = census.write_private(stage/relative,value)
            require(recorded == receipt["artifact_sha256"][relative], "source artifact changed before release")
        recorded = census.write_private(stage/"materialization.safe.json",receipt)
        require(not os.path.lexists(out), "new output path was created concurrently")
        os.rename(stage,out)
    return recorded


def selected_authenticated_reader(root, appended, stack):
    """Open only newly selected compressed member files before choosing their recorded ordinals."""
    import pyarrow.parquet as pq

    opened = {}

    def read(name, ordinals):
        require(name in appended, "older or out-of-registry member is outside this materialization")
        if name not in opened:
            member = parquet.open_train_shard(stack,root,name,appended[name])
            info = os.fstat(member.source.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                    and not info.st_mode & 0o077, "selected publisher object lost owner custody")
            member.source.seek(0)
            # The exact pinned compressed bytes authenticate the footer count.
            row_count = pq.ParquetFile(member.source).metadata.num_rows
            require(row_count > 0 and census.snapshot(member.source) == member.initial,
                    "authenticated publisher footer changed")
            opened[name] = member,row_count
        member,count = opened[name]
        return legacy.selected_parquet_rows(member,ordinals,count)

    return read


def run(args):
    for path in (args.source_seal_dir,args.appended_shards,args.out.parent):
        census.owner_directory(path)
    original, shards, destination = (path.resolve() for path in (args.source_seal_dir,args.appended_shards,args.out))
    require(len({original,shards,destination}) == 3 and not os.path.lexists(args.out)
            and all(not destination.is_relative_to(path) for path in (original,shards)),
            "materialization requires fresh custody outside its source and previous role directories")
    census.pinned_bytes(args.protocol,args.protocol_sha256,check_only=True)
    for module,expected in ((intake,INTAKE_PIN),(intake.acquired,intake.ACQUIRE_IMPL),
                            (legacy,LEGACY_PIN),(custody,CUSTODY_PIN), *prefix.MODULES.values()):
        census.pinned_bytes(Path(module.__file__),expected,check_only=True)
    key = census.owner_key(args.intake_key)
    registry = intake.acquired.member_registry(args.authority)
    safe = custody.sealed_json(args.source_seal_dir/"source-intake.safe.json",args.source_seal_sha256)
    appended = admit_source(registry,safe,args.source_seal_sha256,key)
    registration = custody.sealed_json(args.registration,args.registration_sha256,private=False)
    admit_registration(registration,safe,protocol_sha256=args.protocol_sha256,source_seal_sha256=args.source_seal_sha256)
    pointers = {role:custody.sealed_json(args.source_seal_dir/f"{role}.private.json",pin)
                for role,pin in safe["membership_sha256_by_role"].items()}
    approved = admit_pointers(pointers,safe,appended)
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = prefix.geometry.load_archived_helpers()
    lineage = {"protocol_sha256":args.protocol_sha256,"registration_sha256":args.registration_sha256,
               "source_seal_sha256":args.source_seal_sha256,"source_roster_sha256":safe["expanded_source_roster_sha256"],
               "source_registry_sha256":prefix.AUTHORITY,"intake_implementation_sha256":INTAKE_PIN}
    with ExitStack() as stack:
        source = selected_authenticated_reader(args.appended_shards,appended,stack)
        files,receipt = materialize(approved,source_reader=source,key=key,lineage=lineage,safe=safe,
                                    render=lambda raw: prefix.geometry.render_candidate(raw,tokenizer,helpers))
    receipt.update({"materializer_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
                    "selected_parquet_reader_sha256":LEGACY_PIN,"tokenizer_sha256":census.TOKENIZER_PIN,
                    "tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN})
    return publish(args.out,files,receipt)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol","registration","source-seal-dir","authority","appended-shards","intake-key",
                 "tokenizer-root","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name in ("protocol-sha256","registration-sha256","source-seal-sha256"):
        parser.add_argument(f"--{name}",required=True)
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError,ValueError,TypeError,IndexError,KeyError,UnicodeError) as error:
        raise SystemExit(f"Selective materialization stopped before release ({type(error).__name__}).") from None
    print(result,"materialization.safe.json")


if __name__ == "__main__":
    main()
