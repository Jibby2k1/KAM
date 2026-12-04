"""Invented blind wires, native word serialization, and worker admission checks."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
import hashlib
import math
import json

import torch

import census_ohio_stock as stock


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def pin(path, payload):
    path.write_bytes(payload)
    path.chmod(0o600)
    return hashlib.sha256(payload).hexdigest()


def view(index, count=1):
    return {"id": f"{index:064x}", "input_ids": [*stock.USER_HEADER, *([index+3]*count), *stock.ASSISTANT_SUFFIX]}


def wire():
    return {"study": stock.WIRE_STUDY, "rows": [view(i) for i in range(stock.VIEWS)]}


def synthetic_issuance(args):
    return {"study": stock.ISSUANCE_STUDY, "geometry_pass": True, "scope": "Ohio engineering only",
            "view_count": stock.VIEWS, "max_prompt_tokens": stock.MAX_TOKENS,
            "protocol_sha256": args.protocol_sha256, "model_run": False,
            "texas_role_issued": False, "held_role_issued": False, "any_individual_records_exported": False,
            "geometry": {"state": "Ohio", "required": 24, "eligible_counties": 27,
                "preassignment_position_capacity": [27]*4, "matched_position_counts": [6]*4,
                "selected_families": 24, "owner_key_sha256": "1"*64, "option_ids": [32,33,34],
                "counts": {}, "geometry_rejections": {}, "source_passed": True, "model_executed": False},
            "artifacts": {"worker_wire_sha256": args.wire_sha256, "worker_geometry_sha256": "2"*64,
                          "owner_label_sha256": "3"*64}}


class StockTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.native = stock.load_native_helper(self.helper)

    def test_wrong_or_leaked_wire_fields_fail_closed(self):
        source = wire()
        self.assertEqual(stock.validate_wire(source), source["rows"])
        for key, value in (("source_families", []), ("answers", []), ("geometry", {})):
            with self.assertRaisesRegex(ValueError, "frozen Ohio envelope"):
                stock.validate_wire(source | {key: value})
        enriched = deepcopy(source)
        enriched["rows"][0]["answer_token_id"] = 32
        with self.assertRaisesRegex(ValueError, "sensitive"):
            stock.validate_wire(enriched)
        enriched = deepcopy(source)
        enriched["rows"][0]["input_ids"][len(stock.USER_HEADER)] = 128009
        with self.assertRaisesRegex(ValueError, "reserved token"):
            stock.validate_wire(enriched)
        enriched = deepcopy(source)
        enriched["rows"][1]["input_ids"] = enriched["rows"][0]["input_ids"]
        with self.assertRaisesRegex(ValueError, "not distinct"):
            stock.validate_wire(enriched)
        enriched = deepcopy(source)
        enriched["rows"][1]["id"] = enriched["rows"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicated worker"):
            stock.validate_wire(enriched)

    def test_vocabulary_canary_replay_and_original_output_order(self):
        rows = [view(9,3), view(2,1), view(3,2), view(5,3), view(8,3)]
        calls = []

        def fresh(tokens):
            calls.append(tokens[len(stock.USER_HEADER)])
            values = torch.zeros(stock.VOCABULARY, dtype=torch.bfloat16)
            values[32:35] = torch.tensor([-0., 2., 2.], dtype=torch.bfloat16)
            values[71] = values[77] = 3
            return values.float()

        scored, widths = stock.score_rows(rows, fresh, self.native)
        self.assertEqual(widths, [11,13])
        self.assertEqual(calls, [5,5,11,11,12,6,8])
        self.assertEqual([record["id"] for record in scored], [entry["id"] for entry in rows])
        self.assertTrue(all(record["choice_logits"] == [0.,2.,2.] and record["top1_token_id"] == 71 for record in scored))
        self.assertEqual(math.copysign(1, scored[0]["choice_logits"][0]), -1)
        _, equal = stock.score_rows([view(1), view(2)], fresh, self.native)
        self.assertEqual(equal, [11,11])

        def drift(tokens):
            values = fresh(tokens)
            values[1000] = len(calls) % 2
            return values

        with self.assertRaisesRegex(ValueError, "full-vocabulary word"):
            stock.score_rows(rows, drift, self.native)
        incompatible = fresh(rows[0]["input_ids"])
        incompatible[32] = 1.0001
        with self.assertRaisesRegex(ValueError, "float32 promotion"):
            stock.finalize_record(rows[0], incompatible, self.native)

    def test_exact_issuance_and_held_material_rejection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "worker"
            path.mkdir(mode=0o700)
            args = SimpleNamespace(wire=path/"wire.private.json", issuance=root/"issuance.safe.json",
                                   stage_manifest=root/"SOURCE.sha256", protocol=root/"protocol.md", output_dir=root/"out")
            args.wire_sha256 = pin(args.wire, encoded(wire()))
            args.stage_sha256 = pin(args.stage_manifest, b"invented test stage only")
            args.protocol_sha256 = pin(args.protocol, self.protocol.read_bytes())
            issue = synthetic_issuance(args)
            args.issuance_sha256 = pin(args.issuance, encoded(issue))
            self.assertEqual(len(stock.admit(args)), stock.VIEWS)
            hidden_orientation = path/"orientation.private.json"
            hidden_orientation.write_text("invented owner marker")
            with self.assertRaisesRegex(ValueError, "owner orientation"):
                stock.admit(args)
            hidden_orientation.unlink()
            issue["texas_role_issued"] = True
            args.issuance_sha256 = pin(args.issuance, encoded(issue))
            with self.assertRaisesRegex(ValueError, "safe owner issuance"):
                stock.admit(args)
            issue["texas_role_issued"] = False
            args.issuance_sha256 = pin(args.issuance, encoded(issue))
            args.wire.write_bytes(args.wire.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "input changed"):
                stock.admit(args)

    def test_outputs_carry_exact_private_pin_without_exposing_scores(self):
        from contextlib import redirect_stdout
        from io import StringIO

        with TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(output_dir=root/"out", protocol_sha256="1"*64, stage_sha256="2"*64,
                                   issuance_sha256="3"*64, wire_sha256="4"*64)
            records = [{"id": row["id"], "choice_logits": [-0.,1.,2.], "top1_token_id": 44} for row in wire()["rows"]]
            buffer = StringIO()
            with redirect_stdout(buffer):
                stock.publish(args, self.native, "1", [11,13], records)
            output_dir = args.output_dir
            score_bytes = (output_dir/stock.TAPE_NAME).read_bytes()
            safe = json.loads((output_dir/stock.SAFE_NAME).read_bytes())
            self.assertEqual(safe["score_tape_sha256"], hashlib.sha256(score_bytes).hexdigest())
            self.assertNotIn("records", safe)
            self.assertEqual(safe["canary_compared_words"], 256512)
            self.assertFalse(safe["owner_orientation_opened"])
            self.assertEqual(json.loads(score_bytes)["records"], records)
            self.assertNotIn("choice_logits", buffer.getvalue())
            self.assertEqual((output_dir/stock.TAPE_NAME).stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                stock.publish(args, self.native, "1", [11,13], records)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--native-helper", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    StockTests.helper, StockTests.protocol = args.native_helper, args.protocol
    main(argv=["fixture_census_ohio_stock.py"])
