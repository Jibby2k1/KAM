"""Authenticate native tapes before opening the isolated HotpotQA orientation."""

from argparse import ArgumentParser
import os
from pathlib import Path

import native_contract as native
from reduce_native_forward import signed_accounting

import reduce
from worker import RECEIPT_STUDY, TAPE_STUDY, check_wire

OWNER_STUDY = "kam-hotpot-bridge-redaction-owner-v1"
GRADE_STUDY = "kam-hotpot-bridge-redaction-grade-v1"


def checkpoint_set(seed, authority):
    expected = {}
    if seed == native.SEEDS[0]:
        expected["untouched"] = ("pretrained-0.private.json", None)
    for arm in native.ARMS:
        for age in native.AGES:
            key = f"{seed}:{arm}:{age}"
            expected[key] = (f"{arm}-{age}.private.json", authority["fits"][str(seed)][arm]["checkpoints"][str(age)])
    return expected


def authenticate_fit(args, wire, tokens, authority, reference):
    raw_seed, raw_job, receipt_pin, account_path, account_pin = reference
    native.require(raw_seed in set(map(str, native.SEEDS)), "unexpected fit seed")
    seed = int(raw_seed)
    account = signed_accounting(Path(account_path), account_pin, raw_job)
    native.require(account["account"] in ("joel.harley", "uf-dsi") and account["partition"] == "hpg-rtx6000",
                   "native fit accounting is outside the registered allocation")
    result = args.results/f"bridge-redaction-{args.array_job}-{seed}"
    native.owner_dir(result)
    receipt = native.read_json(result/"receipt.safe.json", receipt_pin, private=True)
    expected = checkpoint_set(seed, authority)
    required = {"study": RECEIPT_STUDY, "seed": seed, "job_id": raw_job, "array_job_id": args.array_job,
        "wire_sha256": args.wire_sha256, "protocol_sha256": args.protocol_sha256, "stage_sha256": args.stage_sha256,
        "source_lock_sha256": wire["source_lock_sha256"], "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
        "forward_count": len(expected)*(len(tokens)+2), "precision": native.REFERENCE_PRECISION,
        "account": account["account"], "views": len(tokens), "owner_orientation_opened": False}
    native.require(set(receipt) == set(required) | {"states"}
                   and all(native.canon(receipt[key]) == native.canon(value) for key, value in required.items())
                   and set(receipt["states"]) == set(expected), "native worker receipt or checkpoint grid changed")
    scores, pins = {}, {}
    for key, (name, checkpoint) in expected.items():
        card = receipt["states"][key]
        native.require(type(card) is dict and set(card) == {"tape_name", "tape_sha256", "checkpoint_sha256"}
                       and card["tape_name"] == name and card["checkpoint_sha256"] == checkpoint,
                       "native tape does not bind the archived fit and age")
        tape = native.read_json(result/name, card["tape_sha256"], private=True)
        native.require(set(tape) == {"study", "run", "wire_sha256", "checkpoint_sha256", "scores"}
                       and tape["study"] == TAPE_STUDY and tape["run"] == key
                       and tape["wire_sha256"] == args.wire_sha256 and tape["checkpoint_sha256"] == checkpoint,
                       "native tape header changed")
        reduce.validate_option_words(tape["scores"], tokens.keys())
        scores[key], pins[key] = tape["scores"], card["tape_sha256"]
    return scores, {"seed": seed, **account, "worker_receipt_sha256": receipt_pin, "tapes": pins}


def run(args):
    native.owner_dir(args.owner.parent)
    native.owner_dir(args.results)
    native.owner_dir(args.out.parent)
    native.require(args.owner.name == "orientation.private.json" and args.owner.parent.name == "owner"
                   and args.wire == args.results.parent/"worker"/"wire.private.json"
                   and args.owner.parent.parent != args.results.parent,
                   "grade requires separate owner and native worker roles")
    native.require(not os.path.lexists(args.out) and native.JOB.fullmatch(args.array_job)
                   and len(args.worker) == 3 and {row[0] for row in args.worker} == set(map(str, native.SEEDS))
                   and len({row[1] for row in args.worker}) == 3, "exact three completed worker receipts required")
    wire = native.read_json(args.wire, args.wire_sha256, private=True)
    tokens = {row["id"]: row["input_ids"] for row in check_wire(wire, args.protocol_sha256)}
    authority = native.fit_authority(args.fit_authority)
    scores, receipts = {}, []
    for reference in sorted(args.worker):
        values, receipt = authenticate_fit(args, wire, tokens, authority, reference)
        native.require(not scores.keys() & values.keys(), "duplicated fit and age grid")
        scores.update(values)
        receipts.append(receipt)
    native.require(set(scores) == reduce.expect_run_keys(), "missing frozen scores before reading owner orientation")

    owner = native.read_json(args.owner, args.owner_sha256, private=True)
    native.require(set(owner) == {"study", "protocol_sha256", "wire_sha256", "source_lock_sha256", "rows"}
                   and owner["study"] == OWNER_STUDY and owner["protocol_sha256"] == args.protocol_sha256
                   and owner["wire_sha256"] == args.wire_sha256 and owner["source_lock_sha256"] == wire["source_lock_sha256"],
                   "owner orientation does not bind the identical issued source wire")
    result = reduce.summarize(owner["rows"], tokens, scores, 4696)
    native.write_once(args.out, {"study": GRADE_STUDY, "protocol_sha256": args.protocol_sha256,
          "wire_sha256": args.wire_sha256, "source_lock_sha256": wire["source_lock_sha256"],
          "owner_sha256": args.owner_sha256, "worker_stage_sha256": args.stage_sha256, "array_job": args.array_job,
          "fit_authority_sha256": native.FIT_AUTHORITY_SHA256, "workers": receipts, "aggregate": result})


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ("results", "wire", "owner", "fit-authority", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("wire-sha256", "owner-sha256", "protocol-sha256", "stage-sha256", "array-job"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--worker", nargs=5, action="append", required=True,
                        metavar=("SEED", "RAW_JOB", "RECEIPT_SHA", "ACCOUNTING_FILE", "ACCOUNTING_SHA"))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"HotpotQA bridge owner grade stopped ({type(error).__name__}).") from None
