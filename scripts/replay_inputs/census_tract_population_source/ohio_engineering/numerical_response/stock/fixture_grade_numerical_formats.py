"""Invented end-to-end owner custody and worker ABI checks."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import grade_numerical_formats as owner
import issue_formats
import response_stock as worker
from fixture_reduce_numerical_formats import FrozenInventedDecoder, OLD_COUNTIES, exact_records, owner_role


class Decoder(FrozenInventedDecoder):
    @staticmethod
    def verify_special_tokens():
        pass


def simulated_wire(ids):
    rows = []
    for index, identifier in enumerate(ids):
        tail = (index,) + (377,)*(index % 3) + worker.ASSISTANT_SUFFIX
        abc = worker.USER_HEADER+worker.ABC_INSTRUCTION+tail
        dec = worker.USER_HEADER+worker.DECIMAL_INSTRUCTION+tail
        rows.append({"id": identifier, worker.ABC: list(abc), worker.PREFILL: list(abc+worker.PREFILL_APPEND),
                     worker.DIRECT: list(dec)})
    return {"study": worker.WIRE_STUDY, "rows": rows}


def dummy_stage(path, content):
    path.write_bytes(content)
    return sha256(content).hexdigest()


def fake_artifacts(args):
    role, stock = args.role_dir, args.stock_dir
    for path in (role, role/"worker", role/"owner", stock):
        path.mkdir(mode=0o700)
    label_map, ids = owner_role()
    records = exact_records(label_map)
    wire = simulated_wire(ids)
    wire_sha = owner.exclusive_write(role/"worker"/"wire.private.json", wire)
    labels_sha = owner.exclusive_write(role/"owner"/"orientation.private.json", label_map)
    fmt, prior = owner.fmt, owner.prior
    args.issuance_sha256 = owner.exclusive_write(role/"issuance.safe.json", {
        "study": issue_formats.STUDY, "job_id": "10", "scope": "Ohio outcome-disjoint engineering",
        "protocol_sha256": args.protocol_sha256, "stage_sha256": args.role_stage_sha256,
        "prior_issuance_sha256": fmt.PRIOR_ISSUANCE_SHA256, "prior_grade_sha256": fmt.PRIOR_GRADE_SHA256,
        "prior_orientation_sha256": fmt.PRIOR_OWNER_SHA256, "reserved_old_counties": 24,
        "source_projection": {**prior.SOURCE_BINDINGS, "protocol_sha256": args.protocol_sha256,
                              "texas_record_members_opened": False, "model_run": False},
        "geometry": {"state": "Ohio", "source_passed": True, "model_executed": False,
                     "owner_key_sha256": "a"*64, "selected_families": 24, "required": 24,
                     "matched_position_counts": [6]*4, "option_ids": list(fmt.OPTION_IDS)},
        "formats": {"study": fmt.STUDY, "complete_families": 24, "views_per_format": 864,
                    "prefill_available": True, "unavailable_prefill_views": 0, "abc_option_ids": list(fmt.OPTION_IDS),
                    "prefill_option_ids": list(fmt.PREFILL_OPTIONS), "decimal_max_new_tokens": 10,
                    "decimal_stop_ids": list(fmt.STOP_TOKENS), "same_source_question_and_menu_tokens": True,
                    "texas_role_issued": False, "model_run": False},
        "geometry_pass": True, "view_count": 864, "failure_category": None,
        "artifacts": {"worker_wire_sha256": wire_sha, "owner_orientation_sha256": labels_sha},
        "texas_role_issued": False, "held_role_issued": False, "any_individual_records_exported": False,
        "model_run": False, "old_prediction_tape_opened": False})
    dimensions = [len(r[worker.ABC]) for r in wire["rows"]]
    immutable_header = {
        "phase": "blind_stock", "protocol_sha256": args.protocol_sha256, "stage_sha256": args.worker_stage_sha256,
        "issuance_sha256": args.issuance_sha256, "wire_sha256": wire_sha,
        "native_helper_sha256": args.native_helper_sha256, "job_id": args.job, "model": prior.MODEL_IDENTITY,
        "native_precision": prior.NATIVE_PRECISION, "families": 24, "views": 864,
        "canary_widths": [min(dimensions), max(dimensions)], "canary_full_vocabulary_fp32_exact": True,
        "canary_compared_words": 2*fmt.VOCAB_SIZE, "native_batch_size": 1, "native_sdpa_uncached": True,
        "native_flash_only": True, "option_token_ids": list(fmt.OPTION_IDS), "owner_orientation_opened": False,
    }
    header = worker.receipt_fields(args, SimpleNamespace(receipt_fields=lambda *_: immutable_header),
                                  object(), args.job, True, [min(dimensions), max(dimensions)], 8*fmt.VOCAB_SIZE)

    def issue(header_to_use):
        tape = stock/worker.TAPE_NAME
        safe = stock/worker.SAFE_NAME
        tape.unlink(missing_ok=True)
        safe.unlink(missing_ok=True)
        token_tape_pin = owner.exclusive_write(tape, {**header_to_use, "study": worker.TAPE_STUDY, "records": records})
        args.worker_receipt_sha256 = owner.exclusive_write(
            safe, {**header_to_use, "study": worker.SAFE_STUDY, "score_tape_sha256": token_tape_pin})

    issue(header)
    return header, issue


class OwnerCustody(TestCase):
    def test_exact_stage_worker_and_canary_before_labels(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(role_dir=root/"role", stock_dir=root/"stock", protocol_sha256=owner.PROSPECT_SHA256,
                                   protocol=self.protocol_path,
                                   role_stage_manifest=root/"role-manifest", worker_stage_manifest=root/"worker-manifest",
                                   native_helper_sha256=owner.prior.NATIVE_HELPER_SHA256, job="31",
                                   old_issuance=root/"old-issue", old_grade=root/"old-grade",
                                   old_orientation=root/"old-labels",
                                   model_root=root/"unused-invented", out=root/"result.safe.json")
            args.role_stage_sha256 = dummy_stage(args.role_stage_manifest, b"generated role source")
            args.worker_stage_sha256 = dummy_stage(args.worker_stage_manifest, b"generated worker stage")
            header, issue = fake_artifacts(args)
            with patch.object(owner.fmt, "admit_prior_reservations", return_value=(OLD_COUNTIES, "b"*64)), \
                 patch.object(owner.fmt, "NumericalCodec", return_value=Decoder()):
                result_sha = owner.run(args)
            raw = args.out.read_bytes()
            self.assertEqual(result_sha, sha256(raw).hexdigest())
            aggregate = json.loads(raw)
            self.assertEqual(aggregate["by_format"][worker.DIRECT]["complete_36_exact_families"]["correct"], 24)
            self.assertFalse(aggregate["texas_role_authorized"])

            issue(header | {"canary_compared_words": header["canary_compared_words"]+worker.VOCABULARY})
            args.out = root/"should-not-exist.safe.json"
            with patch.object(owner.fmt, "admit_prior_reservations", side_effect=AssertionError("labels opened")), \
                 self.assertRaisesRegex(ValueError, "registered greedy lengths"):
                owner.run(args)
            self.assertFalse(args.out.exists())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",required=True,type=Path)
    OwnerCustody.protocol_path = cli.parse_args().protocol
    main(argv=["fixture_grade_numerical_formats.py"])
