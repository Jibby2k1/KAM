"""Run one fixed Natural Questions source-span confirmation state on its sealed role."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from itertools import product
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

import native_contract as native
import review_stock as old
import run_source_span as development
from run_upstream_stock import HIDDEN, SITE_INDEX, answer_likelihood, valid_ids
from span_exchange import CUTS, HOSTS, SETS


PROTOCOL = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
SOURCE_PROTOCOL = "afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68"
REGISTRY = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
PUBLISHER_REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
SOURCE_STUDY = "kam-nq-fresh-publisher-train-hf-parquet-source-v1"
WIRE = "kam-nq-fresh-source-span-token-wire-v1"
RANGES = "kam-nq-fresh-source-span-geometry-ranges-v1"
MATERIAL = "kam-nq-fresh-source-span-materializer-receipt-v1"
STUDY = "kam-nq-fresh-source-span-native-execution-v1"
TAPE = "kam-nq-fresh-source-span-native-scores-v1"
ENGINEERING_GATE = "kam-nq-fresh-source-span-engineering-roster-v1"
BANDS = ("2k-4k", "4k-8k")
ROLE_COUNTS = {"engineering": 8, "confirmation": 48}
SEEDS, ARMS, AGES = native.SEEDS, native.ARMS, (64, 256)
STATES = tuple(product(SEEDS, ARMS, AGES))
STATE_ROSTER = {"seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES)}
ROSTER_SCOPE = "provisional_known_overlap_only"
TAPE_IDENTITY = ("seed", "arm", "age", "protocol_sha256", "source_protocol_sha256", "source_receipt_sha256",
                 "source_registry_sha256", "role_materialization_sha256", "wire_sha256", "ranges_sha256",
                 "membership_sha256", "engineering_sha256", "engineering_roster_sha256", "checkpoint_sha256")
require, matches, exact_keys = development.require, development.matches, development.exact_keys


def admit_source(value):
    expected = {"study": SOURCE_STUDY, "protocol_sha256": SOURCE_PROTOCOL, "hf_revision": PUBLISHER_REVISION,
                "metadata_sha256": REGISTRY, "source_container": "official_hf_default_train_parquet",
                "original_gcs_member_byte_equivalence_claimed": False, "overlap_scope": "authenticated_known_roles_only",
                "status": "provisional_capacity_pass", "provisional_membership_sealed": True,
                "model_run": False, "mechanism_or_score_used": False, "worker_tokens_materialized": False,
                "tokenizer_sha256": native.TOKENIZER_SHA256, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
                "registered_prefix_plan": [6, 12, 24]}
    require(matches(value, expected) and all(old.pin(value.get(name)) for name in
            ("history_ledger_sha256", "membership_key_sha256", "driver_sha256", "geometry_sha256", "annotation_sha256")),
            "the official first-passing source, expanded history or tokenizer commitment differs")
    roles = value.get("membership_files_sha256")
    require(exact_keys(roles, ROLE_COUNTS) and all(map(old.pin, roles.values()))
            and len(set(roles.values())) == 2, "the original member role seals are incomplete")
    prefix = value["first_passing_prefix"]
    require(type(prefix) is int and prefix in (6, 12, 24), "unknown registered source prefix")
    visited = [size for size in (6, 12, 24) if size <= prefix]
    require(type(value["prefixes"]) is list and len(value["prefixes"]) == len(visited)
            and all(matches(row, {"prefix": size, "provisional_gate_passed": size == prefix})
                    for row, size in zip(value["prefixes"], visited, strict=True)),
            "the source did not stop at the first registered passing prefix")
    history = value.get("additional_known_history")
    require(exact_keys(history, ("named_sources", "unavailable")) and type(history["named_sources"]) is dict
            and bool(history["named_sources"]) and type(history["unavailable"]) is dict,
            "the expanded history ledger does not disclose its checked coverage")


def binding(source, source_sha, role):
    return {"protocol_sha256": PROTOCOL, "source_protocol_sha256": SOURCE_PROTOCOL,
            "source_receipt_sha256": source_sha, "membership_sha256": source["membership_files_sha256"][role],
            "source_registry_sha256": REGISTRY, "role": role}


def admit_material(value, source, source_sha, role):
    count = ROLE_COUNTS[role]
    checks = {"study": MATERIAL, **binding(source, source_sha, role),
              "membership_key_sha256": source["membership_key_sha256"], "first_passing_prefix": source["first_passing_prefix"],
              "articles": 2 * count, "articles_by_width": dict.fromkeys(BANDS, count),
              "exact_ordinal_case_and_geometry_replays": 2 * count, "exact_same_donor_pairs": 2 * count,
              "model_state_roster": STATE_ROSTER, "roles_disjoint_checks_passed": True, "source_scope": ROSTER_SCOPE,
              "model_run": False, "outcomes_read": False, "unselected_source_rows_rendered": False,
              "history_ledger_sha256": source["history_ledger_sha256"],
              "expanded_history_status_by_role": {name: record["status"]
                                                   for name, record in source["additional_known_history"]["named_sources"].items()},
              "expanded_history_unavailable_roles": sorted(source["additional_known_history"]["unavailable"])}
    require(matches(value, checks) and all(old.pin(value.get(name)) for name in ("wire_sha256", "ranges_sha256"))
            and type(value["witness_tokens_total"]) is int and value["witness_tokens_total"] >= 2 * count
            and type(value["authenticated_source_members_read"]) is int
            and 1 <= value["authenticated_source_members_read"] <= source["first_passing_prefix"],
            "the owner materialization receipt differs from its source, roles or native geometry")


def read_shared(args):
    for directory in (args.stage, args.engineering_dir, args.confirmation_dir, args.source_receipt.parent, args.output_root):
        native.owner_dir(directory)
    native.signed(args.protocol, PROTOCOL, bytes_out=False)
    native.signed(args.source_protocol, SOURCE_PROTOCOL, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.runtime_source_sha256, bytes_out=False)
    source = native.read_json(args.source_receipt, args.source_receipt_sha256, private=True)
    admit_source(source)
    materials, pins = {}, {}
    for role in ROLE_COUNTS:
        directory = getattr(args, f"{role}_dir")
        pin = getattr(args, f"{role}_materialization_sha256")
        value = native.read_json(directory / "materialization.safe.json", pin, private=True)
        admit_material(value, source, args.source_receipt_sha256, role)
        materials[role], pins[role] = value, pin
    for key in ("wire_sha256", "ranges_sha256", "membership_sha256"):
        require(materials["engineering"][key] != materials["confirmation"][key], "the two sealed roles are not independent")
    require(pins["engineering"] != pins["confirmation"], "the two materialization receipts are not independent")
    common = {"protocol_sha256": PROTOCOL, "source_protocol_sha256": SOURCE_PROTOCOL, "source_registry_sha256": REGISTRY,
              "source_receipt_sha256": args.source_receipt_sha256, "history_ledger_sha256": source["history_ledger_sha256"],
              "membership_key_sha256": source["membership_key_sha256"],
              "membership_sha256_by_role": source["membership_files_sha256"], "materialization_sha256_by_role": pins,
              "runtime_source_sha256": args.runtime_source_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
              "fit_authority_sha256": native.FIT_AUTHORITY_SHA256, "tokenizer_sha256": native.TOKENIZER_SHA256,
              "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256, "native_precision": native.REFERENCE_PRECISION}
    return source, materials, common


def admit_cases(wire, range_data, source, material):
    role = material["role"]
    context = binding(source, material["source_receipt_sha256"], role)
    require(exact_keys(wire, ("study", *context, "rows")) and matches(wire, {"study": WIRE, **context})
            and exact_keys(range_data, ("study", *context, "wire_sha256", "rows"))
            and matches(range_data, {"study": RANGES, **context, "wire_sha256": material["wire_sha256"]}),
            "the role wire and range ancestry differ from the exact source")
    rows = wire["rows"]
    count = ROLE_COUNTS[role]
    require(type(rows) is list and len(rows) == 2 * count, "the complete fixed role wire is needed")
    seen = set()
    for i, row in enumerate(rows):
        require(exact_keys(row, ("id", "prompt_width", "receiver", "views", "target")) and old.pin(row["id"])
                and row["id"] not in seen, "a role roster has duplicated or invalid source IDs")
        seen.add(row["id"])
        width, receiver, target, views = (row[name] for name in ("prompt_width", "receiver", "target", "views"))
        require(type(width) is int and 2048 < width <= 8128 and development.width_band(width) == BANDS[i // count]
                and type(receiver) is int and len(native.HEADER) <= receiver < width - len(native.SUFFIX)
                and valid_ids(target, maximum=128000) and 1 <= len(target) <= 32 and width + len(target) <= 8192,
                "sealed article width, role order, receiver or fixed target differs")
        require(exact_keys(views, ("intact", *HOSTS)) and all(valid_ids(view) and len(view) == width
                    and view[:len(native.HEADER)] == native.HEADER and view[-len(native.SUFFIX):] == native.SUFFIX
                    for view in views.values()), "the same native unpadded prompt template is required")
        require(views["removed"] != views["sham"] and views["intact"][receiver:] == views["removed"][receiver:] == views["sham"][receiver:],
                "a source donor splice changed the question layout")
    # Reuse the original checked donor replay under the fresh role-specific ancestry.
    ancestral = {**context, "wire_sha256": material["wire_sha256"]}
    compatible_ranges = {**range_data, "study": development.RANGE_STUDY}
    cases, pairs, tokens = development.decode_ranges(compatible_ranges, rows, ancestral)
    require(tokens == material["witness_tokens_total"] and pairs == len(cases)
            and dict(Counter(development.width_band(case.row["prompt_width"]) for case in cases)) == material["articles_by_width"],
            "paired owner source banks do not reproduce the physical role receipt")
    return cases


def read_cases(directory, source, material):
    return admit_cases(native.read_json(directory / "token-wire.private.json", material["wire_sha256"], private=True),
                       native.read_json(directory / "source-ranges.private.json", material["ranges_sha256"], private=True),
                       source, material)


def identity(common, material, authority, state, phase, job, engineering_pin, engineering_roster_pin=None):
    seed, arm, age = state
    require(state in STATES and phase in ROLE_COUNTS and old.job_id(job), "unregistered native state, role or scheduler job")
    require((engineering_pin is None and engineering_roster_pin is None and phase == "engineering")
            or (old.pin(engineering_pin) and old.pin(engineering_roster_pin) and phase == "confirmation"),
            "the separately sealed complete engineering roster is required")
    return {**common, "study": STUDY, "phase": phase, "job_id": job, "seed": seed, "arm": arm, "age": age,
            "role_materialization_sha256": common["materialization_sha256_by_role"][phase],
            **{name: material[name] for name in ("membership_sha256", "wire_sha256", "ranges_sha256")},
            "checkpoint_sha256": authority["fits"][str(seed)][arm]["checkpoints"][str(age)],
            "engineering_sha256": engineering_pin, "engineering_roster_sha256": engineering_roster_pin}


def destination(root, phase, state):
    return root / ("-".join((phase, *map(str, state))))


def execution_receipt(meta, tape_pin):
    engineering = meta["phase"] == "engineering"
    require((engineering and tape_pin is None) or (not engineering and old.pin(tape_pin)),
            "only a complete confirmation worker may issue a private score tape")
    count = 2 * ROLE_COUNTS[meta["phase"]]
    return {**meta, "prediction_mode": "fixed_teacher_forced_gold", "articles": count,
            "articles_by_width": dict.fromkeys(BANDS, ROLE_COUNTS[meta["phase"]]),
            "active_cuts_per_forward": 1, "exact_native_source_words": True, "untouched_rows_exact": True,
            "unhooked_passive_likelihood_summaries_exact": True,
            "engineering_passive_self_future_exact": True, "embedding_union_likelihood_checks": count * len(HOSTS),
            "embedding_union_full_words_exact": True, "geometry_exclusion_used": False,
            "confirmation_wire_opened": not engineering, "score_tape_sha256": tape_pin,
            "tokens_activations_or_individual_outcomes_exported": False}


def check_execution(value, expected):
    require(exact_keys(value, expected) and matches(value, expected), "sealed worker/engineering replay receipt differs")


def state_label(state):
    return "-".join(map(str, state))


def state_from_cli(seed, arm, age):
    require(seed in set(map(str, SEEDS)) and age in set(map(str, AGES)) and arm in ARMS,
            "unregistered state in a scheduler commitment")
    return int(seed), arm, int(age)


def engineering_roster(root, refs, common, material, authority):
    expected_states = {state_label(state) for state in STATES}
    require(exact_keys(refs, expected_states), "all 12 engineering states must be independently committed")
    jobs = set()
    for state in STATES:
        key = state_label(state)
        entry = refs[key]
        require(exact_keys(entry, ("execution_sha256", "job_id")) and old.pin(entry["execution_sha256"])
                and old.job_id(entry["job_id"]) and entry["job_id"] not in jobs,
                "an engineering receipt has invalid or duplicate scheduler provenance")
        jobs.add(entry["job_id"])
        directory = destination(root, "engineering", state)
        native.owner_dir(directory)
        found = native.read_json(directory / "execution.safe.json", entry["execution_sha256"], private=True)
        expected = identity(common, material, authority, state, "engineering", entry["job_id"], None)
        check_execution(found, execution_receipt(expected, None))
    return {"study": ENGINEERING_GATE, **common, "engineering_receipts": refs,
            "engineering_articles": 2 * ROLE_COUNTS["engineering"], "model_states": len(STATES),
            "embedding_union_likelihood_checks": 2 * ROLE_COUNTS["engineering"] * len(STATES) * len(HOSTS),
            "all_engineering_controls_passed": True,
            "confirmation_wire_opened": False, "individual_outcomes_exported": False}


def read_engineering_roster(args, common, material, authority):
    native.owner_dir(args.engineering_roster.parent)
    recorded = native.read_json(args.engineering_roster, args.engineering_roster_sha256, private=True)
    expected = engineering_roster(args.output_root, recorded["engineering_receipts"], common, material, authority)
    check_execution(recorded, expected)
    return recorded


def native_case(model, stack, mixed, case, ordinal, *, engineering, device="cuda", hidden=HIDDEN):
    row = case.row
    # A fresh independent unhooked reference replaces the historical same-case stock tape.
    stock = {host: answer_likelihood(model, stack, row["views"][host], row["target"], mixed, device=device).summaries()
             for host in HOSTS}
    return development.native_case(model, stack, mixed, case, ordinal, stock,
                                   canary=engineering, device=device, hidden=hidden)


def publish(out, meta, records):
    require(not os.path.lexists(out), "native result already exists")
    temporary = Path(mkdtemp(prefix=".nq-fresh-span-", dir=out.parent))
    try:
        pin = None
        if records is not None:
            require(len(records) == 2 * ROLE_COUNTS["confirmation"], "the score tape omitted a registered article")
            file = temporary / "span-scores.private.json"
            native.write_once(file, {"study": TAPE, **{key: meta[key] for key in TAPE_IDENTITY}, "rows": records})
            with file.open("rb") as stream:
                pin = file_digest(stream, "sha256").hexdigest()
        native.write_once(temporary / "execution.safe.json", execution_receipt(meta, pin))
        require(not os.path.lexists(out), "native result already exists")
        os.rename(temporary, out)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    with (out / "execution.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), out.name)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    source, materials, common = read_shared(args)
    authority = native.fit_authority(args.fit_authority)
    state, job = (args.seed, args.arm, args.age), os.environ.get("SLURM_JOB_ID", "")
    engineering = args.phase == "engineering"
    require((engineering and args.engineering_roster is None and args.engineering_roster_sha256 is None
             and args.engineering_sha256 is None)
            or (not engineering and args.engineering_roster is not None and old.pin(args.engineering_roster_sha256)),
            "only confirmation opens the independently sealed complete engineering gate")
    engineering_pin = None
    if not engineering:
        gate = read_engineering_roster(args, common, materials["engineering"], authority)
        engineering_pin = gate["engineering_receipts"][state_label(state)]["execution_sha256"]
        require(args.engineering_sha256 is None or engineering_pin == args.engineering_sha256,
                "the independent per-state engineering pin differs from the complete roster")
        require(job not in {row["job_id"] for row in gate["engineering_receipts"].values()},
                "confirmation requires a scheduler job distinct from all engineering jobs")
    meta = identity(common, materials[args.phase], authority, state, args.phase, job, engineering_pin,
                    args.engineering_roster_sha256)
    out = destination(args.output_root, args.phase, state)
    require(not os.path.lexists(out), "native result already exists")
    cases = read_cases(getattr(args, f"{args.phase}_dir"), source, materials[args.phase])

    from run_native_forward import approved_imports, native_precision, read_reference_fits

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the registered native RTX precision differs")
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    fits = read_reference_fits(args.work, authority, args.seed)
    require(verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()]) == (
        native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]), "the frozen base and training identity differ")
    banks, pins = admit_weights(args.work, fits, args.seed)
    require(pins[args.arm][str(args.age)] == meta["checkpoint_sha256"], "the physical checkpoint does not match the registered state")
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and native.LAYERS[SITE_INDEX] == 15 and not model.training,
            "the approved adapter placement or model mode differs")
    stack = LiveTokenStack(model, args.seed, args.arm)
    stack.modules.eval()
    try:
        require(fingerprint(stack.modules.state_dict()) == fits.fits[args.arm]["identity"]["initial_sha256"],
                "matched fit initialization differs")
        weights, state_pin = banks[args.arm, args.age]
        stack.modules.load_state_dict(weights, strict=True)
        require(fingerprint(stack.modules.state_dict()) == state_pin, "the native fitted parameter words differ")
        records = [native_case(model, stack, mixed_precision, case, index, engineering=engineering)
                   for index, case in enumerate(cases)]
    finally:
        stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "native arithmetic settings changed mid-run")
    publish(out, meta, None if engineering else records)


def shared_arguments(cli):
    for name in ("stage", "output-root", "protocol", "source-protocol", "source-receipt", "engineering-dir",
                 "confirmation-dir", "fit-authority"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("runtime-source-sha256", "source-receipt-sha256", "engineering-materialization-sha256",
                 "confirmation-materialization-sha256"):
        cli.add_argument(f"--{name}", required=True)


def engineering_arguments(cli, *, required=False):
    cli.add_argument("--engineering-roster", type=Path, required=required)
    cli.add_argument("--engineering-roster-sha256", required=required)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    shared_arguments(cli)
    for name in ("root", "work"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--phase", choices=tuple(ROLE_COUNTS), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--age", type=int, choices=AGES, required=True)
    cli.add_argument("--engineering-sha256")
    engineering_arguments(cli)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
