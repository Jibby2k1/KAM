"""Owner-side per-state X/U replay on the admitted fresh NQ component branch."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

import component_statistics as plan
import native_contract as native
import review_stock as old
import run_component_case as component
import run_fresh_span as fresh
import seal_component_branch as branch_seal
import source_components


EXECUTION = "kam-nq-source-bank-component-state-execution-v1"
GATE = "kam-nq-source-bank-component-engineering-gate-v1"
TAPE = "kam-nq-source-bank-component-state-scores-v1"
FRESH_WORKER_SHA = "5529832c754a6af5129e5b6cd558b34ec8f48c7c3ec476e9ab9e718af1a0ed76"
COMPONENT_FILES = (component, plan, branch_seal, source_components)
RECEIPT_NAME, SCORE_NAME = "execution.safe.json", "component-scores.private.json"
ARCHIVE_RECEIPT_NAME, ARCHIVE_SCORE_NAME = "execution.safe.json", "span-scores.private.json"
ARCHIVE_COMMON_KEYS = (
    "protocol_sha256", "source_protocol_sha256", "source_registry_sha256", "source_receipt_sha256",
    "history_ledger_sha256", "membership_key_sha256", "membership_sha256_by_role", "materialization_sha256_by_role",
    "runtime_source_sha256", "runtime_sha256", "fit_authority_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
    "native_precision",
)
require, exact, matches = fresh.require, fresh.exact_keys, fresh.matches


@dataclass(frozen=True)
class Context:
    branch: dict
    branch_sha: str
    predecessor: dict
    source: dict
    old_common: dict
    authority: dict
    component_source_sha: str

    @property
    def states(self):
        return tuple((seed, arm, age) for seed in plan.SEEDS for arm, age in plan.STATES[self.branch["selected_branch"]])

    @property
    def lineage(self):
        return {"branch_sha256": self.branch_sha, "branch": self.branch["selected_branch"],
                "component_prospect_sha256": branch_seal.PROSPECT, "component_source_sha256": self.component_source_sha,
                "fresh_predecessor_result_sha256": self.branch["fresh_predecessor_result_sha256"],
                "fresh_predecessor_protocol_sha256": fresh.PROTOCOL,
                "fresh_predecessor_engineering_roster_sha256": self.branch["previous_engineering_roster_sha256"],
                "source_receipt_sha256": self.branch["source_receipt_sha256"],
                "materialization_sha256_by_role": self.branch["materialization_sha256_by_role"],
                "fit_authority_sha256": self.branch["fit_authority_sha256"],
                "native_precision": native.REFERENCE_PRECISION}


def authenticate_stage(stage, pin):
    native.owner_dir(stage)
    contents = native.signed(stage / "SOURCE.sha256", pin).decode("ascii").splitlines()
    entries = {}
    for line in contents:
        digest, name = line.split("  ", maxsplit=1)
        require(Path(name).name == name and name not in entries and old.pin(digest), "invalid new component stage source manifest")
        entries[name] = digest
    modules = [Path(__file__), *(Path(module.__file__) for module in COMPONENT_FILES)]
    require(all(path.resolve() == (stage / path.name).resolve() and path.name in entries for path in modules),
            "a component executable escaped the independently bound new stage")
    for name, digest in entries.items():
        native.signed(stage / name, digest, bytes_out=False)
    native.signed(Path(fresh.__file__), FRESH_WORKER_SHA, bytes_out=False)


def read_context(args):
    authenticate_stage(args.component_stage, args.component_source_sha256)
    for folder in (args.stage, args.output_root, args.branch.parent, args.source_receipt.parent):
        native.owner_dir(folder)
    require(not args.output_root.resolve().is_relative_to(args.stage.resolve()), "new output must be separate from old runtime")
    branch = native.read_json(args.branch, args.branch_sha256, private=True)
    predecessor_pin = branch.get("fresh_predecessor_result_sha256")
    expected_branch = branch_seal.seal(args.component_prospect, args.fresh_result, predecessor_pin)
    fresh.check_execution(branch, expected_branch)
    predecessor = native.read_json(args.fresh_result, predecessor_pin)
    old_common = {key: predecessor[key] for key in ARCHIVE_COMMON_KEYS}
    source_pin = branch["source_receipt_sha256"]
    source = native.read_json(args.source_receipt, source_pin, private=True)
    fresh.admit_source(source)
    native.signed(args.fresh_protocol, fresh.PROTOCOL, bytes_out=False)
    native.signed(args.source_protocol, fresh.SOURCE_PROTOCOL, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", old_common["runtime_source_sha256"], bytes_out=False)
    authority = native.fit_authority(args.fit_authority)
    expected_ancestry = {"protocol_sha256": fresh.PROTOCOL, "source_protocol_sha256": fresh.SOURCE_PROTOCOL,
                         "source_registry_sha256": fresh.REGISTRY, "source_receipt_sha256": source_pin,
                         "history_ledger_sha256": source["history_ledger_sha256"],
                         "membership_key_sha256": source["membership_key_sha256"],
                         "membership_sha256_by_role": source["membership_files_sha256"],
                         "materialization_sha256_by_role": branch["materialization_sha256_by_role"],
                         "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
                         "tokenizer_sha256": native.TOKENIZER_SHA256, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
                         "native_precision": native.REFERENCE_PRECISION}
    require(matches(old_common, expected_ancestry) and branch["fit_authority_sha256"] == native.FIT_AUTHORITY_SHA256
            and source["first_passing_prefix"] == predecessor["first_passing_prefix"], "fresh source, role or runtime ancestry differs")
    context = Context(branch, args.branch_sha256, predecessor, source, old_common, authority, args.component_source_sha256)
    old_jobs(context)
    return context


def checkpoint(context, state):
    seed, arm, age = state
    return context.authority["fits"][str(seed)][arm]["checkpoints"][str(age)]


def old_jobs(context):
    scheduler = context.predecessor["schedulers"]
    require(exact(scheduler, (fresh.state_label(state) for state in fresh.STATES)), "original fresh native state receipts are incomplete")
    jobs = set()
    for state in fresh.STATES:
        row = scheduler[fresh.state_label(state)]
        require(exact(row, ("execution_sha256", "execution_job_id", "engineering_sha256", "engineering_job_id",
                            "checkpoint_sha256", "score_tape_sha256"))
                and all(old.pin(row[key]) for key in ("execution_sha256", "engineering_sha256", "score_tape_sha256"))
                and row["checkpoint_sha256"] == checkpoint(context, state), "old fresh state or checkpoint authority differs")
        for key in ("execution_job_id", "engineering_job_id"):
            require(old.job_id(row[key]) and row[key] not in jobs, "old fresh scheduler IDs missing or duplicated")
            jobs.add(row[key])
    return jobs


def state_selected(context, state):
    require(state in context.states, "the requested state is outside the verified selected component branch")


def projected_material(context, role):
    return {**context.predecessor["source_roles"][role], "membership_sha256": context.source["membership_files_sha256"][role]}


def read_material(context, directory, role):
    native.owner_dir(directory)
    lineage = context.branch
    pinned = native.read_json(directory / "materialization.safe.json", lineage["materialization_sha256_by_role"][role], private=True)
    fresh.admit_material(pinned, context.source, lineage["source_receipt_sha256"], role)
    require(matches(pinned, projected_material(context, role)), "source material differs from the original fresh role")
    return pinned


def destination(root, role, state):
    return root / ("component-" + role + "-" + fresh.state_label(state))


def identity(context, material, state, role, job, gate_sha=None, own_engineering_sha=None):
    state_selected(context, state)
    require(role in fresh.ROLE_COUNTS and old.job_id(job) and job not in old_jobs(context), "new independent state job required")
    engineering = role == "engineering"
    require((engineering and gate_sha is None and own_engineering_sha is None)
            or (not engineering and old.pin(gate_sha) and old.pin(own_engineering_sha)), "new complete engineering gate required")
    prior = context.predecessor["schedulers"][fresh.state_label(state)]
    return {**context.lineage, "phase": role, "seed": state[0], "arm": state[1], "age": state[2], "job_id": job,
            "checkpoint_sha256": checkpoint(context, state),
            "role_materialization_sha256": context.branch["materialization_sha256_by_role"][role],
            **{key: material[key] for key in ("wire_sha256", "ranges_sha256", "membership_sha256")},
            "new_engineering_gate_sha256": gate_sha, "new_state_engineering_receipt_sha256": own_engineering_sha,
            "archived_state_execution_sha256": None if engineering else prior["execution_sha256"],
            "archived_state_score_tape_sha256": None if engineering else prior["score_tape_sha256"]}


def execution_receipt(meta, tape_pin):
    role = meta["phase"]
    engineering = role == "engineering"
    require((engineering and tape_pin is None) or (not engineering and old.pin(tape_pin)), "only confirmation may write a score tape")
    count = 2 * fresh.ROLE_COUNTS[role]
    return {"study": EXECUTION, **meta, "articles": count,
            "articles_by_width": dict.fromkeys(fresh.BANDS, fresh.ROLE_COUNTS[role]),
            "ordinary_forwards": count * component.BASE_FORWARDS,
            "canary_extra_forwards": 2 * component.CANARY_EXTRA_FORWARDS if engineering else 0,
            "post_block_union_self_word_checks": 2 * count, "embedding_union_opposite_word_checks": 2 * count,
            "full_native_diagonal_cpu_and_device_words_exact": True, "unrelated_rows_exact": True,
            "archived_post_block_summary_checks": 0 if engineering else 6 * count,
            "archived_stock_and_embedding_summary_checks": 0 if engineering else 4 * count,
            "engineering_shortest_longest_controls": engineering, "old_confirmation_tape_opened": not engineering,
            "confirmation_wire_opened": not engineering, "score_tape_sha256": tape_pin, "individual_rows_exported": False}


def engineering_gate(root, refs, context, material):
    require(exact(refs, (fresh.state_label(state) for state in context.states)),
            "exactly every state in the new selected branch must have a verified engineering execution")
    jobs = set()
    for state in context.states:
        row = refs[fresh.state_label(state)]
        require(exact(row, ("execution_sha256", "job_id")) and old.pin(row["execution_sha256"])
                and old.job_id(row["job_id"]) and row["job_id"] not in jobs, "new engineering job IDs must be separately attested and unique")
        jobs.add(row["job_id"])
        folder = destination(root, "engineering", state)
        native.owner_dir(folder)
        actual = native.read_json(folder / RECEIPT_NAME, row["execution_sha256"], private=True)
        expected = execution_receipt(identity(context, material, state, "engineering", row["job_id"]), None)
        fresh.check_execution(actual, expected)
    return {"study": GATE, **context.lineage, "engineering_receipts": refs,
            "selected_state_order": [fresh.state_label(state) for state in context.states],
            "engineering_article_state_pairs": len(context.states) * 2 * fresh.ROLE_COUNTS["engineering"],
            "all_selected_state_engineering_exact": True, "confirmation_wire_opened": False,
            "individual_outcomes_exported": False}


def read_gate(path, pin, root, context, material):
    native.owner_dir(path.parent)
    recorded = native.read_json(path, pin, private=True)
    expected = engineering_gate(root, recorded.get("engineering_receipts"), context, material)
    fresh.check_execution(recorded, expected)
    return recorded


def read_previous_tape(root, roster_path, context, material, state):
    """Read the exact old selected tape before opening any current confirmation role file."""
    previous_pin = context.branch["previous_engineering_roster_sha256"]
    native.owner_dir(roster_path.parent)
    recorded = native.read_json(roster_path, previous_pin, private=True)
    expected = fresh.engineering_roster(root, recorded["engineering_receipts"], context.old_common, material, context.authority)
    fresh.check_execution(recorded, expected)
    scheduler = context.predecessor["schedulers"][fresh.state_label(state)]
    engineering = recorded["engineering_receipts"][fresh.state_label(state)]
    require(matches(engineering, {"execution_sha256": scheduler["engineering_sha256"], "job_id": scheduler["engineering_job_id"]}),
            "old state engineering attestation differs from the verified full predecessor gate")
    folder = fresh.destination(root, "confirmation", state)
    native.owner_dir(folder)
    meta = fresh.identity(context.old_common, projected_material(context, "confirmation"), context.authority, state,
                          "confirmation", scheduler["execution_job_id"], scheduler["engineering_sha256"], previous_pin)
    report = native.read_json(folder / ARCHIVE_RECEIPT_NAME, scheduler["execution_sha256"], private=True)
    fresh.check_execution(report, fresh.execution_receipt(meta, scheduler["score_tape_sha256"]))
    private_tape = native.read_json(folder / ARCHIVE_SCORE_NAME, scheduler["score_tape_sha256"], private=True)
    header = {"study": fresh.TAPE, **{key: meta[key] for key in fresh.TAPE_IDENTITY}}
    rows = private_tape.get("rows")
    require(exact(private_tape, (*header, "rows")) and matches(private_tape, header)
            and type(rows) is list and len(rows) == 2 * fresh.ROLE_COUNTS["confirmation"]
            and all(exact(row, ("id", "stock", "cuts")) and old.pin(row["id"]) for row in rows)
            and len({row["id"] for row in rows}) == len(rows), "sealed prior tape header or complete opaque article inventory differs")
    return rows


def prepare_state(args, context, state, job):
    """Perform both barriers before opening the corresponding immutable role wire."""
    state_selected(context, state)
    require(old.job_id(job) and job not in old_jobs(context), "the new worker job is invalid or reuses an old job identity")
    role = args.phase
    require(role in fresh.ROLE_COUNTS, "unknown component worker phase")
    if role == "engineering":
        require(all(getattr(args, key) is None for key in ("confirmation_dir", "new_engineering_gate", "new_engineering_gate_sha256",
                                                          "previous_native_root", "previous_engineering_roster")),
                "engineering must be invoked with only the engineering role present")
    engineering = read_material(context, args.engineering_dir, "engineering")
    prior, gate_sha, own_sha = None, None, None
    if role == "confirmation":
        require(all(getattr(args, key) is not None for key in ("confirmation_dir", "new_engineering_gate", "new_engineering_gate_sha256",
                                                              "previous_native_root", "previous_engineering_roster")),
                "confirmation requires the full new gate and the prior state tape authority")
        require(not args.output_root.resolve().is_relative_to(args.previous_native_root.resolve()),
                "new confirmation output must be separate from original native results")
        gate_sha = args.new_engineering_gate_sha256
        gate = read_gate(args.new_engineering_gate, gate_sha, args.output_root, context, engineering)
        refs = gate["engineering_receipts"]
        require(job not in {row["job_id"] for row in refs.values()}, "confirmation must use a job distinct from all new engineering jobs")
        own_sha = refs[fresh.state_label(state)]["execution_sha256"]
        prior = read_previous_tape(args.previous_native_root, args.previous_engineering_roster, context, engineering, state)
        directory = args.confirmation_dir
        material = read_material(context, directory, role)
        require(all(material[name] != engineering[name] for name in ("wire_sha256", "ranges_sha256", "membership_sha256")),
                "engineering and confirmation are not distinct immutable roles")
    else:
        directory, material = args.engineering_dir, engineering
    meta = identity(context, material, state, role, job, gate_sha, own_sha)
    cases = fresh.read_cases(directory, context.source, material)
    require(len(cases) == 2 * fresh.ROLE_COUNTS[role] and dict(Counter(
        fresh.development.width_band(case.row["prompt_width"]) for case in cases)) == material["articles_by_width"],
        "new state did not reopen the exact original fixed article roles")
    require(prior is None or [row["id"] for row in prior] == [case.row["id"] for case in cases],
            "prior selected state score tape and new native role do not have identical opaque order")
    return meta, cases, prior


@contextmanager
def native_model(args, context, state):
    # Same unchanged model, state, placement and precision gates as run_fresh_span.run.
    from run_native_forward import approved_imports, native_precision, read_reference_fits
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "fixed native RTX precision required")
    seed, arm, age = state
    fits = read_reference_fits(args.work, context.authority, seed)
    require(verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()]) == (
        native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]), "archived base model or training identity differs")
    weights, pins = admit_weights(args.work, fits, seed)
    expected = checkpoint(context, state)
    require(pins[arm][str(age)] == expected, "fitted checkpoint bytes differ")
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and native.LAYERS[fresh.SITE_INDEX] == 15 and not model.training,
            "frozen native block-16 geometry or mode differs")
    stack = LiveTokenStack(model, seed, arm)
    try:
        stack.modules.eval()
        require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"], "matched initialization differs")
        state_dict, pin = weights[arm, age]
        require(pin == expected, "loaded checkpoint authority differs")
        stack.modules.load_state_dict(state_dict, strict=True)
        require(fingerprint(stack.modules.state_dict()) == pin, "direct model state words differ from the fit authority")
        yield model, stack, mixed_precision
    finally:
        stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "arithmetic settings changed during native replay")


def check_case(record, case, *, engineering, canary):
    require(exact(record, ("id", "stock", "source_components", "geometry", "controls")) and record["id"] == case.row["id"],
            "original opaque article or new per-case schema differs")
    expected = {"native_forwards": component.BASE_FORWARDS + component.CANARY_EXTRA_FORWARDS * canary,
                "edited_component_forwards": len(component.ORDER), "same_source_diagonals_bitwise": True,
                "disjoint_group_union_words_exact": True, "cpu_native_crossed_words_exact": True,
                "post_block_union_self_word_checks": 2, "embedding_union_opposite_word_checks": 2,
                "archived_stock_summary_checks": 0 if engineering else 2,
                "archived_full_post_block_summary_checks": 0 if engineering else 6,
                "archived_embedding_union_summary_checks": 0 if engineering else 2,
                "unhooked_likelihood_word_checks": 2 if canary else 0, "same_width_future_bank_checks": 2 if canary else 0}
    fresh.check_execution(record["controls"], expected)


def evaluate(args, context, state, cases, prior):
    engineering = args.phase == "engineering"
    extremes = set(fresh.development.extremes(cases)) if engineering else set()
    results = []
    with native_model(args, context, state) as (model, stack, mixed):
        for index, case in enumerate(cases):
            canary = index in extremes
            record = component.native_case(model, stack, mixed, case, index, None if engineering else prior[index],
                                           engineering=engineering, canary=canary)
            check_case(record, case, engineering=engineering, canary=canary)
            if not engineering:
                results.append(record)
    return None if engineering else results


def publish(out, meta, records):
    require(not os.path.lexists(out), "component state destination already exists")
    draft = Path(mkdtemp(prefix=".component-state-", dir=out.parent))
    try:
        pin = None
        if records is not None:
            require(meta["phase"] == "confirmation" and len(records) == 2 * fresh.ROLE_COUNTS["confirmation"],
                    "only a full confirmation role may commit private component scores")
            native.write_once(draft / SCORE_NAME, {"study": TAPE, **meta, "rows": records})
            with (draft / SCORE_NAME).open("rb") as stream:
                pin = file_digest(stream, "sha256").hexdigest()
        native.write_once(draft / RECEIPT_NAME, execution_receipt(meta, pin))
        require(not os.path.lexists(out), "component state destination appeared during sealing")
        os.rename(draft, out)
    finally:
        if draft.exists():
            shutil.rmtree(draft)
    return out / RECEIPT_NAME


@torch.inference_mode()
def run_state(args, context, job):
    state = (args.seed, args.arm, args.age)
    state_selected(context, state)
    out = destination(args.output_root, args.phase, state)
    require(not os.path.lexists(out), "component state destination already exists")
    meta, cases, prior = prepare_state(args, context, state, job)
    records = evaluate(args, context, state, cases, prior)
    return publish(out, meta, records)


def refs_from_cli(entries):
    refs = {}
    for seed, arm, age, digest, job in entries:
        label = fresh.state_label(fresh.state_from_cli(seed, arm, age))
        require(label not in refs, "duplicate scheduler commitment for a new engineering state")
        refs[label] = {"execution_sha256": digest, "job_id": job}
    return refs


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    for name in ("stage", "component-stage", "output-root", "branch", "component-prospect", "fresh-result", "fresh-protocol",
                 "source-protocol", "source-receipt", "fit-authority", "engineering-dir"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("confirmation-dir", "new-engineering-gate", "previous-native-root", "previous-engineering-roster", "root", "work", "gate-out"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--component-source-sha256", required=True)
    cli.add_argument("--branch-sha256", required=True)
    cli.add_argument("--new-engineering-gate-sha256")
    cli.add_argument("--phase", choices=("engineering", "seal-engineering", "confirmation"), required=True)
    cli.add_argument("--seed", type=int, choices=plan.SEEDS)
    cli.add_argument("--arm", choices=fresh.ARMS)
    cli.add_argument("--age", type=int, choices=fresh.AGES)
    cli.add_argument("--gate-state", action="append", nargs=5, metavar=("SEED", "ARM", "AGE", "EXECUTION_SHA", "RAW_JOB_ID"))
    args = cli.parse_args()
    context = read_context(args)
    if args.phase == "seal-engineering":
        require(args.gate_out is not None and args.gate_state, "the full independently attested new engineering roster is required")
        native.owner_dir(args.gate_out.parent)
        require(args.gate_out.parent.resolve().is_relative_to(args.output_root.resolve()),
                "the new engineering gate must remain under the new owner-only output root")
        material = read_material(context, args.engineering_dir, "engineering")
        gate = engineering_gate(args.output_root, refs_from_cli(args.gate_state), context, material)
        native.write_once(args.gate_out, gate)
        receipt = args.gate_out
    else:
        require(all(getattr(args, key) is not None for key in ("seed", "arm", "age", "root", "work"))
                and args.gate_out is None and args.gate_state is None, "the exact requested worker state and native runtime are required")
        receipt = run_state(args, context, os.environ.get("SLURM_JOB_ID", ""))
    with receipt.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), receipt.name, flush=True)


if __name__ == "__main__":
    main()
