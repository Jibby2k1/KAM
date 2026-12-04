"""Replay the sealed post-block-16 residual-component cube with no online fitting."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

import cube_preflight as setup
import development_gate as gate
import native_contract as native
import review_stock as old
from cube_hooks import (CORNERS, HOSTS, HOST_CORNERS, OutgoingRowExchange, matched_capture, move_reference,
                        recombine)
from run_upstream_stock import HIDDEN, SITE_INDEX, answer_likelihood
from up_exchange import same_words


STUDY = "kam-nq-upstream-component-cube-worker-v1"
TAPE = "kam-nq-upstream-component-cube-scores-v1"
ORDER = tuple((host, corner) for host in HOSTS for corner in CORNERS)


@dataclass(frozen=True)
class CubeCase:
    row: dict
    hosts: dict
    corners: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def agrees(value, expected):
    return type(value) is dict and all(key in value and old.same_tree(value[key], item) for key, item in expected.items())


def decode_plan(plan, rows, expected):
    require(agrees(plan, expected) and set(plan) == {*expected, "rows"} and type(plan["rows"]) is list
            and len(plan["rows"]) == len(rows), "cube plan lineage or roster differs")
    output = []
    for row, entry in zip(rows, plan["rows"], strict=True):
        require(type(entry) is dict and set(entry) == {"id", "receiver", "stock", "outgoing"}
                and entry["id"] == row["id"] and type(entry["receiver"]) is int and entry["receiver"] == row["receiver"]
                and type(entry["stock"]) is dict and set(entry["stock"]) == set(HOSTS)
                and type(entry["outgoing"]) is dict and set(entry["outgoing"]) == set(CORNERS),
                "cube plan altered an article, a host or the earlier receiver")
        turns = row["prompt_width"] + len(row["target"]) - 1
        hosts = {host: old.read_world(entry["stock"][host], row["receiver"], turns) for host in HOSTS}
        mixes = recombine({host: hosts[host].write for host in HOSTS})
        require(all(isinstance(entry["outgoing"][key], torch.Tensor) and same_words(value, entry["outgoing"][key])
                    and value.shape == (HIDDEN,) and bool(torch.isfinite(value).all()) for key, value in mixes.items()),
                "a sealed mixed residual does not replay the original add")
        output.append(CubeCase(row, hosts, mixes))
    return output


def read_stage(args, job):
    require(old.job_id(job), "the cube worker needs a registered scheduler job")
    for directory in (args.output_root, args.preflight.parent, args.plan.parent):
        native.owner_dir(directory)
    lineage, _, rows, prior = setup.read_linkage(args)
    preflight = native.read_json(args.preflight, args.preflight_sha256, private=True)
    fits = prior["fit_receipts"]
    fit = fits[str(args.seed)]
    expected = {**lineage, "study": setup.STUDY, "arm": setup.ARM, "age": setup.AGE, "articles": len(rows),
                "original_stock_receipts": fits, "physical_recombinations_finite": True, "physical_eligibility_filter_used": False,
                "edit_continuations_run": False, "continuation_authorized": True}
    require(agrees(preflight, expected) and preflight["focal_stock"]["passed"] is True
            and preflight["all_archive_states"]["cells"] == len(rows) * len(gate.SEEDS) * len(gate.ARMS) * len(gate.AGES)
            and preflight["focal_states"]["cells"] == len(rows) * len(gate.SEEDS)
            and set(preflight["plan_sha256"]) == set(map(str, gate.SEEDS))
            and all(old.pin(bit) for bit in preflight["plan_sha256"].values())
            and preflight["plan_sha256"][str(args.seed)] == args.plan_sha256,
            "sealed outcome-blind all-state review or focal stock gate does not authorize the cube")
    require(job not in {fit[word] for fit in fits.values() for word in ("job_id", "canary_job_id")},
            "the cube job must be distinct from each archived stock and canary job")
    checkpoint = fit["checkpoints_sha256"][setup.ARM][str(setup.AGE)]
    plan_meta = {"study": setup.PLAN, **lineage, "seed": args.seed, "arm": setup.ARM, "age": setup.AGE, "articles": len(rows),
                 "checkpoint_sha256": checkpoint, "stock_execution_sha256": fit["execution_sha256"],
                 "stock_native_rows_sha256": fit["native_rows_sha256"]}
    raw = native.signed(args.plan, args.plan_sha256, private=True)
    cases = decode_plan(torch.load(BytesIO(raw), map_location="cpu", weights_only=True), rows, plan_meta)
    identity = {**plan_meta, "study": STUDY, "job_id": job, "phase": args.phase, "native_precision": native.REFERENCE_PRECISION,
                "preflight_sha256": args.preflight_sha256, "plan_sha256": args.plan_sha256, "canary_sha256": args.canary_sha256}
    if args.phase == "cube":
        path = args.output_root / f"cube-canary-{args.seed}"
        native.owner_dir(path)
        canary = native.read_json(path / "execution.safe.json", args.canary_sha256, private=True)
        same = {key: value for key, value in identity.items() if key not in ("job_id", "phase", "canary_sha256")}
        require(agrees(canary, {**same, "phase": "canary", "canary_sha256": None, "cases_evaluated": 2,
                                  "native_replay_exact": True, "all_edit_words_exact": True, "stock_words_checked": True,
                                  "crossed_scores_released": False, "score_tape_sha256": None})
                and old.job_id(canary["job_id"]) and canary["job_id"] != job,
                "independent min/max native cube canary does not match the registered seed and plan")
    return cases, identity


def observe(exchange, model, stack, mixed, row, world, *, reference=None, outgoing=None, target=None):
    with exchange.installed(reference, outgoing):
        value = answer_likelihood(model, stack, row["views"][world], row["target"] if target is None else target, mixed)
    require(exchange.calls == 1 and exchange.last is not None and exchange.represented is not None,
            "the adapter did not report exactly one complete native row")
    return value, exchange.last, exchange.represented


def original_scores(value, world):
    require(old.same_tree(value.summaries(), dict(zip(old.METRICS, world.scores, strict=True))),
            "the fresh native diagonal likelihood summaries differ from archived stock")


def native_case(model, stack, mixed, case, ordinal, *, canary, device="cuda:0"):
    row = case.row
    exchange = OutgoingRowExchange(stack.modules[SITE_INDEX], row["receiver"])
    refs = {host: move_reference(case.hosts[host].write, device) for host in HOSTS}
    computed = {corner: word.to(device) for corner, word in case.corners.items()}
    fresh = recombine(refs)
    require(all(same_words(value, computed[corner]) for corner, value in fresh.items()),
            "GPU and sealed CPU represented recombinations disagree")
    if canary:
        for host in HOSTS:
            prompt = row["views"][host]
            target = row["target"]
            plain = answer_likelihood(model, stack, prompt, target, mixed)
            passive, _, _ = observe(exchange, model, stack, mixed, row, host)
            no_edit, _, _ = observe(exchange, model, stack, mixed, row, host, reference=refs[host])
            self_replay, _, _ = observe(exchange, model, stack, mixed, row, host, reference=refs[host],
                                        outgoing=computed[HOST_CORNERS[host]])
            detached = answer_likelihood(model, stack, prompt, target, mixed)
            original_scores(plain, case.hosts[host])
            require(all(same_words(plain.words, value.words) for value in (passive, no_edit, self_replay, detached)),
                    "host unhooked, passive, no-edit, self or detached words differ")
            future = target if len(target) > 1 else target + [target[0]]
            other = [(1 if token == 0 else 0) for token in future[:-1]] + future[-1:]
            _, baseline, _ = observe(exchange, model, stack, mixed, row, host, target=future)
            _, counterfactual, _ = observe(exchange, model, stack, mixed, row, host, target=other)
            require(matched_capture(baseline, counterfactual), "future answer tokens changed a pre-answer boundary word")
    offset = ordinal % len(ORDER)
    scores = {host: {} for host in HOSTS}
    for host, corner in ORDER[offset:] + ORDER[:offset]:
        value, _, result = observe(exchange, model, stack, mixed, row, host, reference=refs[host], outgoing=computed[corner])
        require(same_words(result, computed[corner]), "a crossed native outgoing row differs from the plan")
        if corner == HOST_CORNERS[host]:
            original_scores(value, case.hosts[host])
        scores[host][corner] = value.summaries()
    return {"id": row["id"], "hosts": scores}


def publish(destination, identity, evaluated, records=None):
    require(not os.path.lexists(destination), "cube output already exists")
    scratch = Path(mkdtemp(prefix=".nq-component-cube-", dir=destination.parent))
    try:
        digest = None
        if records is not None:
            raw = scratch / "cube-scores.private.json"
            native.write_once(raw, {"study": TAPE, **{key: identity[key] for key in (
                "seed", "arm", "age", "protocol_sha256", "wire_sha256", "preflight_sha256", "plan_sha256")}, "rows": records})
            with raw.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        native.write_once(scratch / "execution.safe.json", {**identity, "cases_evaluated": evaluated,
                          "native_replay_exact": True, "all_edit_words_exact": True, "stock_words_checked": True,
                          "crossed_scores_released": False, "score_tape_sha256": digest})
        os.rename(scratch, destination)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    with (destination / "execution.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), destination.name)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cases, identity = read_stage(args, os.environ.get("SLURM_JOB_ID", ""))
    canary = args.phase == "canary"
    prefix = "cube-canary" if canary else "cube"
    destination = args.output_root / f"{prefix}-{args.seed}"
    require(not os.path.lexists(destination), "cube output already exists")

    from run_native_forward import approved_imports, native_precision, read_reference_fits

    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact registered RTX precision is required")
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    fits = read_reference_fits(args.work, native.fit_authority(args.fit_authority), args.seed)
    train_identity = fits.fits[setup.ARM]["identity"]
    require(verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()]) == (
        native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]), "native model identity differs")
    banks, pins = admit_weights(args.work, fits, args.seed)
    require(pins[setup.ARM][str(setup.AGE)] == identity["checkpoint_sha256"], "native model checkpoint differs")
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and native.LAYERS[SITE_INDEX] == 15 and not model.training,
            "native adapter placement or model mode differs")
    stack = LiveTokenStack(model, args.seed, setup.ARM)
    stack.modules.eval()
    try:
        require(fingerprint(stack.modules.state_dict()) == train_identity["initial_sha256"], "initial native state differs")
        values, state_pin = banks[setup.ARM, setup.AGE]
        stack.modules.load_state_dict(values, strict=True)
        require(fingerprint(stack.modules.state_dict()) == state_pin, "native checkpoint words differ")
        indices = list(range(len(cases)))
        if canary:
            widths = [case.row["prompt_width"] + len(case.row["target"]) - 1 for case in cases]
            minimum, maximum = min(widths), max(widths)
            require(minimum < maximum, "the two canary widths must differ")
            indices = sorted((widths.index(minimum), widths.index(maximum)))
        records = [native_case(model, stack, mixed_precision, cases[index], index, canary=canary) for index in indices]
    finally:
        stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "native precision changed mid-run")
    publish(destination, identity, len(records), records if not canary else None)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    setup.shared_arguments(cli)
    for name in ("output-root", "root", "work", "preflight", "plan"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("preflight-sha256", "plan-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--seed", type=int, choices=gate.SEEDS, required=True)
    cli.add_argument("--phase", choices=("canary", "cube"), required=True)
    cli.add_argument("--canary-sha256")
    args = cli.parse_args()
    require((args.canary_sha256 is None) == (args.phase == "canary"), "the scored cube needs a separately sealed canary")
    run(args)


if __name__ == "__main__":
    main()
