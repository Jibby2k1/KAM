"""Generated role admission and word-exact response-worker replay tests."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
import json

import torch

import response_stock as stock


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pinned(path,payload):
    path.write_bytes(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def row(index,count=1,*,prefill=True):
    body = (1000+index,)*count+stock.ASSISTANT_SUFFIX
    original = stock.USER_HEADER+stock.ABC_INSTRUCTION+body
    direct = stock.USER_HEADER+stock.DECIMAL_INSTRUCTION+body
    item = {"id":f"{index:064x}",stock.ABC:list(original),stock.DIRECT:list(direct)}
    if prefill:
        item[stock.PREFILL] = list(original+stock.PREFILL_APPEND)
    return item


def wire(prefill=True):
    return {"study":stock.WIRE_STUDY,"rows":[row(index,prefill=prefill) for index in range(stock.VIEWS)]}


def issuance(args,prefill):
    return {"study":stock.ISSUANCE_STUDY,"scope":"Ohio outcome-disjoint engineering","view_count":stock.VIEWS,
        "geometry_pass":True,"protocol_sha256":args.protocol_sha256,"model_run":False,"texas_role_issued":False,
        "held_role_issued":False,"reserved_old_counties":24,"old_prediction_tape_opened":False,
        "any_individual_records_exported":False,"artifacts":{"worker_wire_sha256":args.wire_sha256,"owner_orientation_sha256":"1"*64},
        "formats":{"complete_families":stock.FAMILIES,"views_per_format":stock.VIEWS,"prefill_available":prefill,
                   "same_source_question_and_menu_tokens":True,"abc_option_ids":list(stock.CHOICES[stock.ABC]),
                   "prefill_option_ids":list(stock.CHOICES[stock.PREFILL]) if prefill else None,
                   "decimal_max_new_tokens":10,"decimal_stop_ids":[stock.EOS,stock.EOT]}}


class Tracks:
    def __init__(self):
        self.calls = []

    def read(self,words):
        self.calls.append(tuple(words))
        scores = torch.zeros(stock.VOCABULARY,dtype=torch.bfloat16)
        span = len(stock.USER_HEADER)+len(stock.ABC_INSTRUCTION)
        row_index = words[span]-1000
        if tuple(words[len(stock.USER_HEADER):span]) == stock.DECIMAL_INSTRUCTION:
            answer_begin = words.index(stock.EOT)+len(stock.ASSISTANT_SUFFIX)
            steps = len(words)-answer_begin
            if row_index==2:
                top = stock.EOT if steps==1 else 10
            elif row_index==3:
                top = 40+steps  # Ten ordinary tokens, no terminal.
            else:
                top = stock.EOS if steps==2 else 20+steps
            scores[top] = 6
        elif tuple(words[-2:]) == stock.PREFILL_APPEND:
            scores[list(stock.CHOICES[stock.PREFILL])] = torch.tensor([4.,5.,5.],dtype=torch.bfloat16)
        else:
            scores[list(stock.CHOICES[stock.ABC])] = torch.tensor([-0.,1.,2.],dtype=torch.bfloat16)
            scores[60] = scores[61] = 4
        return scores.float()


class ResponseTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stock = stock.load_stock_helper(self.stock_path)
        self.native = self.stock.load_native_helper(self.native_path)

    def test_exact_menu_source_and_prefill_availability(self):
        self.assertEqual(len(stock.validate_wire(wire(),True)),864)
        self.assertEqual(len(stock.validate_wire(wire(False),False)),864)
        mixed = wire()
        del mixed["rows"][3][stock.PREFILL]
        with self.assertRaisesRegex(ValueError,"missing or owner-facing"):
            stock.validate_wire(mixed,True)
        with self.assertRaisesRegex(ValueError,"missing or owner-facing"):
            stock.validate_wire(wire(),False)
        altered = wire()
        altered["rows"][0][stock.DIRECT][-6] += 1
        with self.assertRaisesRegex(ValueError,"changed native source"):
            stock.validate_wire(altered,True)
        altered = wire()
        altered["rows"][0][stock.PREFILL][-1] = 30
        with self.assertRaisesRegex(ValueError,"prefill changed"):
            stock.validate_wire(altered,True)
        altered = wire()
        altered["rows"][0]["numeric_population"] = 1000
        with self.assertRaisesRegex(ValueError,"owner-facing"):
            stock.validate_wire(altered,True)
        altered = wire()
        altered["rows"][-1][stock.ABC] = altered["rows"][0][stock.ABC]
        altered["rows"][-1][stock.DIRECT] = altered["rows"][0][stock.DIRECT]
        altered["rows"][-1][stock.PREFILL] = altered["rows"][0][stock.PREFILL]
        with self.assertRaisesRegex(ValueError,"menus must remain distinct"):
            stock.validate_wire(altered,True)

    def test_native_top_indices_stops_and_canary_compared_steps(self):
        rows = [row(2,2),row(1),row(3,3)]
        tracker = Tracks()
        scored,widths,compared = stock.score_rows(rows,tracker.read,self.native)
        self.assertEqual([result["id"] for result in scored],[item["id"] for item in rows])
        self.assertEqual(widths,[25,27])
        self.assertEqual(compared,(5+12)*stock.VOCABULARY)
        self.assertEqual(len(tracker.calls),2*(5+12)+4)
        self.assertEqual(scored[0][stock.ABC],{"choice_logits":[-0.,1.,2.],"top1_token_id":60})
        self.assertEqual(scored[0][stock.PREFILL],{"choice_logits":[4.,5.,5.],"top1_token_id":356})
        self.assertEqual(scored[0][stock.DIRECT],{"generated_token_ids":[10,stock.EOT],"stop":"eot"})
        self.assertEqual(scored[1][stock.DIRECT],{"generated_token_ids":[20,21,stock.EOS],"stop":"eos"})
        self.assertEqual(scored[2][stock.DIRECT],{"generated_token_ids":list(range(40,50)),"stop":"token_cap"})
        absent,widths2,compared2 = stock.score_rows([row(1,prefill=False),row(2,prefill=False)],Tracks().read,self.native)
        self.assertEqual(widths2,[25,25])
        self.assertEqual(compared2,7*stock.VOCABULARY)
        self.assertTrue(all(stock.PREFILL not in item for item in absent))

    def test_canary_checks_non_argmax_words_in_decimal_steps(self):
        tracker = Tracks()

        def drift(words):
            scores = tracker.read(words)
            if (tuple(words[len(stock.USER_HEADER):len(stock.USER_HEADER)+len(stock.DECIMAL_INSTRUCTION)])
                == stock.DECIMAL_INSTRUCTION and words[-1] == 20):
                matches = sum(previous == tuple(words) for previous in tracker.calls)
                scores[808] = -0.0 if matches == 2 else 0.0
            return scores

        with self.assertRaisesRegex(ValueError,"native vocabulary word or stop"):
            stock.score_rows([row(1),row(2,2)],drift,self.native)

    def test_admit_and_output_safe_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            blinded = root/"worker"
            blinded.mkdir(mode=0o700)
            args = SimpleNamespace(wire=blinded/"wire.private.json",issuance=root/"issue.safe.json",
                protocol=root/"PROSPECT.md",stage_manifest=root/"SOURCE.sha256",output_dir=root/"out")
            args.protocol_sha256 = pinned(args.protocol,self.protocol_path.read_bytes())
            args.stage_sha256 = pinned(args.stage_manifest,b"fixture only")
            args.wire_sha256 = pinned(args.wire,canonical(wire(True)))
            issue = issuance(args,True)
            args.issuance_sha256 = pinned(args.issuance,canonical(issue))
            rows,prefill = stock.admit(args,self.stock)
            self.assertTrue(prefill)
            self.assertEqual(len(rows),864)
            key = blinded/"orientation.private.json"
            key.touch()
            with self.assertRaisesRegex(ValueError,"owner orientation"):
                stock.admit(args,self.stock)
            key.unlink()
            issue["held_role_issued"] = True
            args.issuance_sha256 = pinned(args.issuance,canonical(issue))
            with self.assertRaisesRegex(ValueError,"Ohio-only role"):
                stock.admit(args,self.stock)
            one = stock.one_row(rows[0],Tracks().read,self.native)
            records = [one | {"id":item["id"]} for item in rows]
            with redirect_stdout(StringIO()):
                stock.publish(args,self.stock,self.native,"1",True,[25,25],10*stock.VOCABULARY,records)
            raw = (args.output_dir/stock.TAPE_NAME).read_bytes()
            safe = json.loads((args.output_dir/stock.SAFE_NAME).read_bytes())
            self.assertNotIn("records",safe)
            self.assertEqual(safe["formats"],[stock.ABC,stock.PREFILL,stock.DIRECT])
            self.assertEqual(safe["score_tape_sha256"],sha256(raw).hexdigest())
            self.assertEqual(json.loads(raw)["records"],records)
            self.assertEqual((args.output_dir/stock.TAPE_NAME).stat().st_mode & 0o777,0o600)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--stock-helper",required=True,type=Path)
    cli.add_argument("--native-helper",required=True,type=Path)
    cli.add_argument("--protocol",required=True,type=Path)
    arguments = cli.parse_args()
    ResponseTests.stock_path,ResponseTests.native_path = arguments.stock_helper,arguments.native_helper
    ResponseTests.protocol_path = arguments.protocol
    main(argv=["fixture_response_stock.py"])
