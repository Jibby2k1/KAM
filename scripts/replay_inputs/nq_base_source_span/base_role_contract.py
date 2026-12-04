"""Use the exact earlier Natural Questions roles for a seedless pretrained control."""
from dataclasses import dataclass
from pathlib import Path

import native_contract as native
import review_stock as old
import run_fresh_span as fresh
from seal_component_branch import admit


PROSPECT = "e4dc35e12f49a6a1ac674ed0382c1a2ab8cceca9348272914d848a7c9a50d9c4"
COMMON_KEYS = (
    "protocol_sha256", "source_protocol_sha256", "source_registry_sha256", "source_receipt_sha256",
    "history_ledger_sha256", "membership_key_sha256", "membership_sha256_by_role", "materialization_sha256_by_role",
    "runtime_source_sha256", "runtime_sha256", "fit_authority_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
    "native_precision",
)
LATE_STATES = tuple(state for state in fresh.STATES if state[2] == 256)
EXECUTION = "kam-nq-frozen-base-source-span-execution-v1"
TAPE = "kam-nq-frozen-base-source-span-scores-v1"
require = fresh.require


@dataclass(frozen=True)
class Context:
    predecessor: dict
    predecessor_sha: str
    source: dict
    common: dict
    authority: dict
    stage_sha: str
    old_jobs: frozenset

    def projected_role(self, role):
        return {**self.predecessor["source_roles"][role],
                "membership_sha256": self.source["membership_files_sha256"][role]}

    def material(self, role, directory):
        native.owner_dir(directory)
        receipt = native.read_json(directory / "materialization.safe.json",
                                   self.common["materialization_sha256_by_role"][role], private=True)
        fresh.admit_material(receipt, self.source, self.common["source_receipt_sha256"], role)
        require(fresh.matches(receipt, self.projected_role(role)), "published predecessor materialization commitment differs")
        return receipt

    def eligible_role(self, role, directory, material):
        cases = fresh.read_cases(directory, self.source, material)
        require(role == material["role"] and len(cases) == 2 * fresh.ROLE_COUNTS[role], "the frozen role is incomplete")
        return cases


def read_context(args):
    for directory in (args.base_stage, args.output_root, args.runtime_stage, args.source_receipt.parent, args.fresh_result.parent):
        native.owner_dir(directory)
    require(not args.output_root.resolve().is_relative_to(args.runtime_stage.resolve())
            and not args.output_root.resolve().is_relative_to(args.fresh_result.parent.resolve()),
            "base output must stay outside both predecessor archives")
    native.signed(args.prospect, PROSPECT, bytes_out=False)
    native.signed(args.protocol, fresh.PROTOCOL, bytes_out=False)
    native.signed(args.source_protocol, fresh.SOURCE_PROTOCOL, bytes_out=False)
    native.signed(args.base_stage / "SOURCE.sha256", args.base_source_sha256, bytes_out=False)
    predecessor = native.read_json(args.fresh_result, args.fresh_result_sha256, private=True)
    require(admit(predecessor) == "focal", "base comparison requires the focal replication and both SiLU gates to miss")
    common = {name: predecessor[name] for name in COMMON_KEYS}
    native.signed(args.runtime_stage / "SOURCE.sha256", common["runtime_source_sha256"], bytes_out=False)
    source = native.read_json(args.source_receipt, common["source_receipt_sha256"], private=True)
    fresh.admit_source(source)
    require(fresh.matches(common, {
        "protocol_sha256": fresh.PROTOCOL, "source_protocol_sha256": fresh.SOURCE_PROTOCOL,
        "source_registry_sha256": fresh.REGISTRY, "history_ledger_sha256": source["history_ledger_sha256"],
        "membership_key_sha256": source["membership_key_sha256"], "membership_sha256_by_role": source["membership_files_sha256"],
        "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
        "tokenizer_sha256": native.TOKENIZER_SHA256, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
        "native_precision": native.REFERENCE_PRECISION,
    }) and source["first_passing_prefix"] == predecessor["first_passing_prefix"], "runtime or source ancestry differs")
    authority = native.fit_authority(args.fit_authority)
    schedulers = predecessor["schedulers"]
    require(fresh.exact_keys(schedulers, (fresh.state_label(state) for state in fresh.STATES)),
            "the predecessor must publish a complete matched state/job roster")
    jobs = set()
    for seed, arm, age in fresh.STATES:
        ref = schedulers[fresh.state_label((seed, arm, age))]
        require(fresh.exact_keys(ref, ("execution_sha256", "execution_job_id", "engineering_sha256",
                                      "engineering_job_id", "checkpoint_sha256", "score_tape_sha256"))
                and ref["checkpoint_sha256"] == authority["fits"][str(seed)][arm]["checkpoints"][str(age)]
                and all(old.pin(ref[name]) for name in ("execution_sha256", "engineering_sha256", "score_tape_sha256")),
                "predecessor receipt commitments or checkpoint provenance differ")
        for name in ("engineering_job_id", "execution_job_id"):
            job = ref[name]
            require(old.job_id(job) and job not in jobs, "the predecessor GPU jobs are incomplete or duplicated")
            jobs.add(job)
    return Context(predecessor, args.fresh_result_sha256, source, common, authority, args.base_source_sha256, frozenset(jobs))


def model_binding(model_root):
    model_receipt = Path(model_root) / "model-sha256.txt"
    require(model_receipt.is_file() and not model_receipt.is_symlink(), "the registered frozen model receipt is absent")
    from hashlib import file_digest
    with model_receipt.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"model_id": native.MODEL, "model_revision": native.REVISION, "frozen_model_archive_sha256": digest,
            "adapter_modules_installed": 0, "adapter_checkpoints_loaded": 0}


def role_identity(context, material, phase, job, model, engineering_sha=None):
    require(phase in fresh.ROLE_COUNTS and material["role"] == phase
            and old.job_id(job) and job not in context.old_jobs, "new pretrained-control scheduler identity required")
    require((phase == "engineering" and engineering_sha is None) or (phase == "confirmation" and old.pin(engineering_sha)),
            "confirmation requires the separate completed base engineering job")
    return {**context.common, **model, "base_prospect_sha256": PROSPECT, "base_source_sha256": context.stage_sha,
            "fresh_predecessor_result_sha256": context.predecessor_sha,
            "fresh_predecessor_engineering_roster_sha256": context.predecessor["engineering_roster_sha256"],
            "phase": phase, "job_id": job, "role_materialization_sha256": context.common["materialization_sha256_by_role"][phase],
            **{key: material[key] for key in ("wire_sha256", "ranges_sha256", "membership_sha256")},
            "base_engineering_sha256": engineering_sha}
