"""Test real-tokenizer geometry with invented bridged questions and scores."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tag_hotpot_evidence import ROLES, _decode_document, _render

import grade
import reduce
import render
import worker


def fixture(tokenizer, identity="invented-a", cohort="linked", duplicate=False):
    titles = ["Harbor Library", "Ada Vale", "Lina West"]
    names = "Ada Vale and Lina West" if cohort == "linked" else "Ada Vale"
    suffix = " Ada Vale visited." if duplicate else ""
    context = {
        titles[0]: [f"The library invited {names} to speak.{suffix}",
                    "The blue shelves line the south wall.", "Visitors can read during the week."],
        titles[1]: ["Ada Vale was born in Norby."],
        titles[2]: ["Lina West was born in Verne."],
    }
    passages = [f"{title}. " + " ".join(context[title]) for title in titles]
    documents = {role: _decode_document(tokenizer, passage) for role, passage in zip(ROLES, passages, strict=True)}
    case = {"id": identity, "cohort": cohort, "question": "Where was the library's first listed guest born?",
            "answer": "Norby", "titles": titles, "passages": passages}
    facts = ((titles[0], 0), (titles[1], 0))
    archived = []
    for order in (0, 1):
        body, _ = _render(case, documents, order)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                               add_generation_prompt=True)
        archived.append({"id": identity, "cohort": cohort, "expected": order,
                         "ids": tokenizer.encode(prompt, add_special_tokens=False)})
    return case, context, facts, archived


class InterventionTests(unittest.TestCase):
    def panel(self):
        rows, owners = [], []
        for identity, cohort in (("invented-a", "linked"), ("invented-b", "unlinked")):
            worker, owner, audit = render.blind_rows(self.tokenizer, *fixture(self.tokenizer, identity, cohort), b"k"*32)
            self.assertGreater(audit["tokens_redacted"], 0)
            self.assertGreater(audit["sham_distance"], 0)
            self.assertTrue(all(set(row) == {"id", "input_ids"} for row in worker))
            rows.extend(worker)
            owners.extend(owner)
        return {row["id"]: row["input_ids"] for row in rows}, owners

    def test_matched_intervention_uses_single_native_bridge(self):
        tokens, owners = self.panel()
        reduce.audit_wire(reduce.orient(owners), tokens, render.MASK)
        with self.assertRaisesRegex(render.SourceIneligible, "one displayed bridge"):
            render.blind_rows(self.tokenizer, *fixture(self.tokenizer, duplicate=True), b"k"*32)

    def test_corrupt_sham_and_partial_grid_fail(self):
        tokens, owners = self.panel()
        families = reduce.orient(owners)
        victim = next(row["id"] for row in owners if row["condition"] == "sham")
        corrupt = deepcopy(tokens)
        corrupt[victim][-1] = render.MASK
        with self.assertRaisesRegex(ValueError, "unauthorized token word"):
            reduce.audit_wire(families, corrupt, render.MASK)
        with self.assertRaisesRegex(ValueError, "incomplete frozen checkpoint grid"):
            reduce.summarize(owners, tokens, {}, render.MASK)

    def test_full_blind_worker_contract_rejects_owner_fields(self):
        tokens, _ = self.panel()
        example = next(iter(tokens.values()))
        rows = [{"id": f"{i:064x}", "input_ids": example} for i in range(worker.MIN_FAMILIES*6)]
        wire = {"study": worker.WIRE_STUDY, "protocol_sha256": "a"*64, "source_lock_sha256": "b"*64,
                "option_tokens": [32, 33], "rows": rows}
        self.assertEqual(len(worker.check_wire(wire, "a"*64)), 288)
        rows[0]["gold_slot"] = 0
        with self.assertRaisesRegex(ValueError, "blind view key"):
            worker.check_wire(wire, "a"*64)
        del rows[0]["gold_slot"]
        rows.pop()
        with self.assertRaisesRegex(ValueError, "complete independently enrolled"):
            worker.check_wire(wire, "a"*64)

    def test_sha_checked_native_grid_precedes_owner_orientation(self):
        args = SimpleNamespace(owner=Path("/owner-stage/owner/orientation.private.json"), results=Path("/results"), out=Path("/out/result.json"),
            array_job="100", wire=Path("/worker/wire.private.json"), wire_sha256="a"*64, protocol_sha256="b"*64,
            fit_authority=Path("/fit-authority.json"),
            worker=[(str(seed), str(i+101), "c"*64, "/external/account", "d"*64) for i, seed in enumerate(worker.native.SEEDS)])
        with (patch.object(grade.native, "owner_dir"),
              patch.object(grade.native, "read_json", return_value={}) as read,
              patch.object(grade, "check_wire", return_value=[]),
              patch.object(grade.native, "fit_authority", return_value={}),
              patch.object(grade, "authenticate_fit", side_effect=[({}, {}), ({}, {}), ValueError("bad final tape")])):
            with self.assertRaisesRegex(ValueError, "bad final tape"):
                grade.run(args)
            self.assertEqual([call.args[0] for call in read.call_args_list], [args.wire])

    def test_crossed_owner_readout_resists_fixed_option_bias(self):
        tokens, owners = self.panel()
        tapes = {}
        for run in reduce.expect_run_keys():
            strength = 3. if run.endswith("top4-silu:256") else 1.
            tape = {}
            for row in owners:
                slot = row["gold_slot"]
                signed = {"stock": 5., "link": 4.-strength, "sham": 4.}[row["condition"]]
                raw = [0., 9.]  # Fixed preference for option B in every counterfactual.
                raw[slot] += signed
                tape[row["id"]] = raw
            tapes[run] = tape
        result = reduce.summarize(owners, tokens, tapes, render.MASK)
        primary = result["primary"]
        self.assertEqual(primary["mean_logits"], 2.)
        self.assertEqual(primary["ci95"], [2., 2.])
        self.assertEqual(set(primary["by_seed"].values()), {2.})
        self.assertEqual(result["panels"]["all"]["untouched_choices"]["stock"]["strict_accuracy"], 0.)
        self.assertEqual(result["panels"]["all"]["untouched_choices"]["stock"]["mean_based_accuracy"], 1.)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    for name, pin in (("tokenizer.json", render.TOKENIZER), ("tokenizer_config.json", render.TOKENIZER_CONFIG)):
        if sha256((args.tokenizer/name).read_bytes()).hexdigest() != pin:
            raise ValueError("fixture tokenizer differs from registered model")
    InterventionTests.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    unittest.main(argv=[__file__])
