"""Exercise the base role, native orchestrator and reducer with invented sealed files."""
from contextlib import ExitStack, nullcontext, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import base_role_contract as contract
import base_span_statistics as statistics
import native_contract as native
import reduce_base_span as reducer
import run_base_span as runner
import run_base_span_case as case_runner
import run_fresh_span as fresh
import seal_component_branch as selector
from fixture_base_span_statistics import predecessor
from fixture_fresh_span import invented_scores, pin_file, pin_value, roles, source


LAYER_OUTPUT = {"kind": "tensor", "tuple_length": None, "tuple_tail_types": []}
ENGINEERING_JOB, CONFIRMATION_JOB = "91001", "91002"


def write(path, value):
    native.write_once(path, value)
    return pin_file(path)


def replace_file(path, value):
    path.unlink()
    return write(path, value)


class InventedBase:
    def __init__(self, tmp, patchers):
        self.root = Path(tmp)
        self.stack = patchers
        self.calls = []
        folders = (
            "base-runtime", "old-runtime", "base-output", "source", "fitted-output", "authority", "protocols",
            "engineering", "confirmation", "model-root", "model-root/model", "training-root",
        )
        for name in folders:
            (self.root / name).mkdir(mode=0o700)
        self.base_stage = self.root / "base-runtime"
        self.runtime_stage = self.root / "old-runtime"
        self.output = self.root / "base-output"
        self.fitted = self.root / "fitted-output"
        self.engineering = self.root / "engineering"
        self.confirmation = self.root / "confirmation"
        self.model_root = self.root / "model-root"
        self.training_root = self.root / "training-root"
        prospect, protocol, source_protocol = tuple(self.root / "protocols" / name for name in (
            "invented-base.md", "invented-previous.md", "invented-source.md"))
        for path, payload in ((prospect, "Invented base control"), (protocol, "Invented original outcome"),
                              (source_protocol, "Invented source"), (self.base_stage / "SOURCE.sha256", "Invented base runtime"),
                              (self.runtime_stage / "SOURCE.sha256", "Invented original runtime"),
                              (self.model_root / "model-sha256.txt", "Invented model receipt"),
                              (self.model_root / "model/tokenizer_config.json", "Invented tokenizer")):
            path.write_text(payload, encoding="utf-8")
        self.model = contract.model_binding(self.model_root)
        self.authority = {"study": "kam-live-token-fit-loss-authority-v1", "archive_sha256": native.FIT_ARCHIVE_SHA256,
                          "training_sha256": native.FIT_TRAINING_SHA256, "token_manifest_sha256": native.FIT_TOKEN_MANIFEST_SHA256,
                          "fits": {str(seed): {arm: {"checkpoints": {str(age): pin_value([seed, arm, age])
                                                                    for age in native.AGES}}
                                                for arm in native.ARMS} for seed in native.SEEDS}}
        authority_path = self.root / "authority/fit-authority.json"
        authority_pin = write(authority_path, self.authority)
        for module, name, value in (
            (contract, "PROSPECT", pin_file(prospect)), (fresh, "PROTOCOL", pin_file(protocol)),
            (fresh, "SOURCE_PROTOCOL", pin_file(source_protocol)), (selector, "FRESH_PROTOCOL", pin_file(protocol)),
            (native, "FIT_AUTHORITY_SHA256", authority_pin),
            (native, "TOKENIZER_CONFIG_SHA256", pin_file(self.model_root / "model/tokenizer_config.json")),
        ):
            self.stack.enter_context(patch.object(module, name, value))

        source_path = self.root / "source/capacity.safe.json"
        source_data = source()
        source_pin = write(source_path, source_data)
        self.material, self.cases, material_pins = {}, {}, {}
        for role, folder in (("engineering", self.engineering), ("confirmation", self.confirmation)):
            material, wire, ranges, cases = roles(role, source_data)
            self.material[role], self.cases[role] = material, cases
            material_pins[role] = write(folder / "materialization.safe.json", material)
            self.assert_pin(write(folder / "token-wire.private.json", wire), material["wire_sha256"])
            self.assert_pin(write(folder / "source-ranges.private.json", ranges), material["ranges_sha256"])
        self.common = {"protocol_sha256": fresh.PROTOCOL, "source_protocol_sha256": fresh.SOURCE_PROTOCOL,
                       "source_registry_sha256": fresh.REGISTRY, "source_receipt_sha256": source_pin,
                       "history_ledger_sha256": source_data["history_ledger_sha256"],
                       "membership_key_sha256": source_data["membership_key_sha256"],
                       "membership_sha256_by_role": source_data["membership_files_sha256"],
                       "materialization_sha256_by_role": material_pins,
                       "runtime_source_sha256": pin_file(self.runtime_stage / "SOURCE.sha256"),
                       "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
                       "tokenizer_sha256": native.TOKENIZER_SHA256, "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
                       "native_precision": native.REFERENCE_PRECISION}
        oldest_engineering = self.fitted / "engineering-roster.safe.json"
        schedulers = self.fitted_archives(oldest_engineering)
        prior = self.fitted / "original-confirmation-result.safe.json"
        self.predecessor = {"study": selector.FRESH_STUDY, **self.common, "role_scope": fresh.ROSTER_SCOPE,
                            "model_state_roster": fresh.STATE_ROSTER, "first_passing_prefix": 6,
                            "embedding_union_full_words_exact": True, "engineering_and_confirmation_ids_disjoint": True,
                            "geometry_filter_used": False, "source_rows_or_individual_outcomes_exported": False,
                            "engineering_roster_sha256": pin_file(oldest_engineering),
                            "source_roles": {role: {key: mat[key] for key in ("articles", "articles_by_width", "wire_sha256", "ranges_sha256")}
                                             for role, mat in self.material.items()},
                            "embedding_union_likelihood_checks": {role: 2 * count * 12 * 2
                                                                   for role, count in fresh.ROLE_COUNTS.items()},
                            "decision": predecessor(), "schedulers": schedulers}
        for role, count in fresh.ROLE_COUNTS.items():
            self.predecessor[f"{role}_replay_article_state_pairs"] = 2 * count * 12
        self.args = SimpleNamespace(base_stage=self.base_stage, runtime_stage=self.runtime_stage, output_root=self.output,
                                    prospect=prospect, protocol=protocol, source_protocol=source_protocol,
                                    fresh_result=prior, fresh_result_sha256=write(prior, self.predecessor),
                                    source_receipt=source_path, fit_authority=authority_path, engineering_dir=self.engineering,
                                    confirmation_dir=None, model_root=self.model_root, training_root=self.training_root,
                                    base_source_sha256=pin_file(self.base_stage / "SOURCE.sha256"),
                                    engineering_sha256=None, engineering_job_id=None, phase="engineering",
                                    fitted_root=self.fitted, fitted_engineering_roster=oldest_engineering,
                                    base_receipt_sha256=None, base_job_id=CONFIRMATION_JOB,
                                    out=self.output / "base-control.safe.json")
        self.base_records = {case.row["id"]: row for role in fresh.ROLE_COUNTS
                             for case, row in zip(self.cases[role], self.invented_base_records(self.cases[role]), strict=True)}
        self.opaque = tuple(self.base_records)

    @staticmethod
    def assert_pin(actual, expected):
        if actual != expected:
            raise AssertionError("invented fixture bytes did not match their expected commitment")

    def fitted_archives(self, roster_path):
        engineering_refs = {}
        for index, state in enumerate(fresh.STATES):
            job = str(70100 + index)
            meta = fresh.identity(self.common, self.material["engineering"], self.authority, state, "engineering", job, None)
            folder = fresh.destination(self.fitted, "engineering", state)
            with redirect_stdout(io.StringIO()):
                fresh.publish(folder, meta, None)
            engineering_refs[fresh.state_label(state)] = {"execution_sha256": pin_file(folder / "execution.safe.json"), "job_id": job}
        pin = write(roster_path, fresh.engineering_roster(self.fitted, engineering_refs, self.common, self.material["engineering"], self.authority))
        schedulers = {}
        for index, state in enumerate(fresh.STATES):
            label = fresh.state_label(state)
            engineering = engineering_refs[label]
            job = str(70200 + index)
            meta = fresh.identity(self.common, self.material["confirmation"], self.authority, state, "confirmation", job,
                                  engineering["execution_sha256"], pin)
            folder = fresh.destination(self.fitted, "confirmation", state)
            with redirect_stdout(io.StringIO()):
                fresh.publish(folder, meta, invented_scores(self.cases["confirmation"], state, mode="equivalent"))
            schedulers[label] = {"execution_sha256": pin_file(folder / "execution.safe.json"), "execution_job_id": job,
                                 "engineering_sha256": engineering["execution_sha256"], "engineering_job_id": engineering["job_id"],
                                 "checkpoint_sha256": meta["checkpoint_sha256"], "score_tape_sha256": pin_file(folder / "span-scores.private.json")}
        return schedulers

    @staticmethod
    def invented_base_records(cases):
        return invented_scores(cases, (statistics.SEEDS[1], statistics.ARMS[0], 256), mode="equivalent")

    def mock_runtime(self):
        model = SimpleNamespace(training=False)
        stack = SimpleNamespace(handles=(), modules=())
        names = {
            "kam_adapter_preservation": {"layers_for": lambda _model: native.LAYERS,
                                         "load_registered_model": lambda path: (model, None)},
            "kam_pretrained_adapters": {"mixed_precision": nullcontext},
            "run_fit_probe": {"verify_registered_model": self.verify_registered_model},
            "run_native_forward": {"approved_imports": self.approved_imports,
                                   "native_precision": lambda: native.REFERENCE_PRECISION,
                                   "read_reference_fits": self.read_reference_fits},
        }
        mocks = {}
        for name, attributes in names.items():
            module = ModuleType(name)
            for attr, item in attributes.items():
                setattr(module, attr, item)
            mocks[name] = module
        self.stack.enter_context(patch.dict(sys.modules, mocks))
        self.stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        self.stack.enter_context(patch.object(torch.cuda, "device_count", return_value=1))
        self.stack.enter_context(patch.object(case_runner, "untouched_stack", return_value=nullcontext(stack)))
        self.stack.enter_context(patch.object(case_runner, "native_case", side_effect=self.invented_case))

    def approved_imports(self, stage):
        if stage != self.runtime_stage:
            raise AssertionError("native import check received the wrong runtime")

    def read_reference_fits(self, work, authority, seed):
        if work != self.training_root or authority != self.authority or seed not in fresh.SEEDS:
            raise AssertionError("native model verification used the wrong metadata authority")
        return SimpleNamespace(fits={arm: {"identity": (seed, arm)} for arm in fresh.ARMS})

    def verify_registered_model(self, root, metadata):
        if root != self.model_root or metadata != [(seed, arm) for seed in fresh.SEEDS for arm in fresh.ARMS]:
            raise AssertionError("pretrained orchestration did not consume the exact metadata roster")
        return native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]

    def invented_case(self, _model, stack, _precision, case, ordinal, *, canary=False):
        if stack.handles or stack.modules:
            raise AssertionError("the invented pretrained stack must stay empty")
        self.calls.append((self.args.phase, case.row["id"], ordinal, canary))
        return SimpleNamespace(record=deepcopy(self.base_records[case.row["id"]]), controls={
            "native_forwards": 16 + 8 * canary, "unhooked_passive_likelihood_word_checks": 2,
            "exact_issued_host_donor_and_outside_row_checks": 12, "embedding_union_opposite_full_embedding_and_likelihood_word_checks": 2,
            "self_union_likelihood_word_checks": 4 * canary, "same_width_future_bank_checks": 2 * canary,
            "native_block_output": LAYER_OUTPUT.copy(),
        })

    def run_base(self, phase, job, *, engineering_pin=None):
        self.args.phase = phase
        self.args.confirmation_dir = None if phase == "engineering" else self.confirmation
        self.args.engineering_sha256 = engineering_pin
        self.args.engineering_job_id = None if phase == "engineering" else ENGINEERING_JOB
        with patch.dict("os.environ", {"SLURM_JOB_ID": job}):
            path = runner.run(self.args)
        if phase == "confirmation":
            self.args.base_receipt_sha256 = pin_file(path)
        return path

    def run_both(self):
        self.mock_runtime()
        engineering = self.run_base("engineering", ENGINEERING_JOB)
        confirmation = self.run_base("confirmation", CONFIRMATION_JOB, engineering_pin=pin_file(engineering))
        return engineering, confirmation

    def rewrite_predecessor(self, change):
        before = deepcopy(self.predecessor)
        change(self.predecessor)
        self.args.fresh_result_sha256 = replace_file(self.args.fresh_result, self.predecessor)
        return before


class IntegrationTests(unittest.TestCase):
    def fixture(self):
        directory = self.enterContext(TemporaryDirectory(prefix="base-span-generated-"))
        patchers = self.enterContext(ExitStack())
        return InventedBase(directory, patchers)

    def test_seedless_run_exact_seven_tapes_and_no_article_fields(self):
        f = self.fixture()
        watched = []
        native_signed = native.signed

        def signed(path, *args, **kwargs):
            watched.append(Path(path))
            return native_signed(path, *args, **kwargs)

        f.mock_runtime()
        with patch.object(native, "signed", side_effect=signed):
            engineering = f.run_base("engineering", ENGINEERING_JOB)
        self.assertTrue(all(f.confirmation not in path.parents for path in watched))
        self.assertFalse((engineering.parent / runner.SCORE_TAPE).exists())
        self.assertEqual([row[2] for row in f.calls], list(range(16)))
        self.assertEqual([row[2] for row in f.calls if row[3]], [0, 15])
        watched.clear()
        with patch.object(native, "signed", side_effect=signed):
            confirmation = f.run_base("confirmation", CONFIRMATION_JOB, engineering_pin=pin_file(engineering))
        self.assertFalse(any(path.name == "span-scores.private.json" for path in watched))
        self.assertLess(watched.index(engineering), watched.index(f.confirmation / "token-wire.private.json"))
        self.assertEqual([row[2] for row in f.calls[16:]], list(range(96)))
        self.assertTrue(all(not row[3] for row in f.calls[16:]))
        for path, count, forwards, job in ((engineering, 16, 272, ENGINEERING_JOB), (confirmation, 96, 1536, CONFIRMATION_JOB)):
            receipt = native.read_json(path, pin_file(path), private=True)
            self.assertEqual((receipt["articles"], receipt["forwards"], receipt["job_id"]), (count, forwards, job))
            self.assertEqual(receipt["embedding_union_full_likelihood_checks"], 2*count)
            self.assertEqual(receipt["native_layer_output"], LAYER_OUTPUT)
            self.assertEqual(receipt["adapter_modules_installed"], 0)
            self.assertEqual(receipt["adapter_checkpoints_loaded"], 0)
            self.assertNotIn("seed", receipt)
            self.assertFalse(receipt["fitted_score_tape_read"])
        base_tape = confirmation.parent / runner.SCORE_TAPE
        base_rows = native.read_json(base_tape, pin_file(base_tape), private=True)
        self.assertNotIn("seed", base_rows)
        correct = [case.row["id"] for case in f.cases["confirmation"]]
        self.assertNotEqual(correct, sorted(correct))
        self.assertEqual([row["id"] for row in base_rows["rows"]], correct)
        watched.clear()
        with patch.object(native, "signed", side_effect=signed), redirect_stdout(io.StringIO()) as out:
            reducer.run(f.args)
        self.assertEqual(out.getvalue().strip(), f"{pin_file(f.args.out)} {f.args.out.name}")
        score_paths = [p for p in watched if p.name in (runner.SCORE_TAPE, "span-scores.private.json")]
        expected = [base_tape] + [fresh.destination(f.fitted, "confirmation", state) / "span-scores.private.json"
                                  for state in contract.LATE_STATES]
        self.assertEqual(score_paths, expected)
        first_tape = min(watched.index(path) for path in score_paths)
        expected_receipts = [engineering, confirmation] + [fresh.destination(f.fitted, "engineering", state) / runner.RECEIPT
                     for state in fresh.STATES] + [path.parent / runner.RECEIPT for path in expected[1:]]
        self.assertTrue(all(watched.index(path) < first_tape for path in expected_receipts))
        self.assertTrue(all(watched.index(path) < watched.index(f.confirmation / "token-wire.private.json") for path in score_paths))
        response = native.read_json(f.args.out, pin_file(f.args.out), private=True)
        self.assertEqual(set(response["fitted_match_receipts"]), {fresh.state_label(state) for state in contract.LATE_STATES})
        self.assertEqual(len({item["execution_job_id"] for item in response["fitted_match_receipts"].values()}
                             | {response["base_execution"]["job_id"], ENGINEERING_JOB}), 8)
        self.assertEqual(response["analysis"]["base_measurements_per_article"], 1)
        self.assertTrue(response["analysis"]["decision"]["base_sufficiency_and_both_arms_equivalent"])
        self.assertAlmostEqual(response["analysis"]["primary"]["estimates"]["base:W"]["mean"], .26)
        self.assertTrue(all(secret.encode() not in f.args.out.read_bytes() for secret in f.opaque))
        self.assertFalse(response["per_article_rows_exported"])
        forbidden = {"rows", "records", "id", "target", "views", "edit_ranges", "receiver", "prompt_width"}

        def fields(value):
            if type(value) is dict:
                for key, item in value.items():
                    yield key
                    yield from fields(item)
            elif type(value) is list:
                for item in value:
                    yield from fields(item)

        self.assertFalse(forbidden.intersection(fields(response)))
        with self.assertRaisesRegex(ValueError, "one aggregate"):
            reducer.run(f.args)

    def test_trigger_and_jobs_fail_closed(self):
        f = self.fixture()
        good = contract.read_context(f.args)
        self.assertEqual(len(good.old_jobs), 24)
        material = good.material("engineering", f.engineering)
        old_job = f.predecessor["schedulers"][fresh.state_label(fresh.STATES[0])]["execution_job_id"]
        with self.assertRaisesRegex(ValueError, "new pretrained-control scheduler"):
            contract.role_identity(good, material, "engineering", old_job, f.model)
        with self.assertRaisesRegex(ValueError, "confirmation role and commitments"):
            args = SimpleNamespace(**{**vars(f.args), "confirmation_dir": f.confirmation})
            runner.admit_phase(args, good, f.model, ENGINEERING_JOB)
        previous = f.rewrite_predecessor(lambda row: row["decision"]["architecture_contrasts"][selector.ARCHITECTURE[0]].update(
            {"gain_supported": True}))
        with self.assertRaisesRegex(ValueError, "both SiLU gates to miss"):
            contract.read_context(f.args)
        f.predecessor = previous
        f.args.fresh_result_sha256 = replace_file(f.args.fresh_result, previous)
        f.rewrite_predecessor(lambda row: row["schedulers"][fresh.state_label(fresh.STATES[-1])].update(
            {"execution_job_id": old_job}))
        with self.assertRaisesRegex(ValueError, "incomplete or duplicated"):
            contract.read_context(f.args)

    def test_seal_tampering_precedes_article_decode_and_publication(self):
        f = self.fixture()
        f.run_both()
        old_tape = fresh.destination(f.fitted, "confirmation", contract.LATE_STATES[-1]) / "span-scores.private.json"
        original = old_tape.read_bytes()
        old_tape.write_bytes(original + b" ")
        with patch.object(reducer, "rows_for", wraps=reducer.rows_for) as decoder, \
             self.assertRaisesRegex(ValueError, "SHA-256 commitment"):
            reducer.run(f.args)
        self.assertFalse(decoder.called)
        self.assertFalse(f.args.out.exists())
        old_tape.write_bytes(original)
        old_safe = fresh.destination(f.fitted, "confirmation", contract.LATE_STATES[-1]) / "execution.safe.json"
        old_safe.write_bytes(old_safe.read_bytes() + b" ")
        with patch.object(reducer, "rows_for", wraps=reducer.rows_for) as decoder, \
             self.assertRaisesRegex(ValueError, "SHA-256 commitment"):
            reducer.run(f.args)
        self.assertFalse(decoder.called)
        self.assertFalse(f.args.out.exists())

    def test_new_phase_safe_receipt_and_tape_require_original_seals(self):
        f = self.fixture()
        _, receipt = f.run_both()
        tape = receipt.parent / runner.SCORE_TAPE
        original_tape = tape.read_bytes()
        tape.write_bytes(original_tape + b" ")
        with patch.object(reducer, "rows_for", wraps=reducer.rows_for) as decoder, \
             self.assertRaisesRegex(ValueError, "SHA-256 commitment"):
            reducer.run(f.args)
        self.assertFalse(decoder.called)
        self.assertFalse(f.args.out.exists())
        tape.write_bytes(original_tape)
        body = native.read_json(receipt, pin_file(receipt), private=True)
        body["native_layer_output"] = {"kind": "tuple", "tuple_length": 2, "tuple_tail_types": ["builtins.object"]}
        f.args.base_receipt_sha256 = replace_file(receipt, body)
        with patch.object(reducer, "rows_for", wraps=reducer.rows_for) as decoder, \
             self.assertRaisesRegex(ValueError, "sealed worker/engineering replay receipt differs"):
            reducer.run(f.args)
        self.assertFalse(decoder.called)
        self.assertFalse(f.args.out.exists())

    def test_resealed_wrong_order_rejected_as_an_alignment_failure(self):
        f = self.fixture()
        _, receipt = f.run_both()
        tape = receipt.parent / runner.SCORE_TAPE
        header = native.read_json(tape, pin_file(tape), private=True)
        header["rows"][0], header["rows"][1] = header["rows"][1], header["rows"][0]
        updated_pin = replace_file(tape, header)
        body = native.read_json(receipt, pin_file(receipt), private=True)
        body["score_tape_sha256"] = updated_pin
        f.args.base_receipt_sha256 = replace_file(receipt, body)
        with self.assertRaisesRegex(ValueError, "exact frozen article order"):
            reducer.run(f.args)
        self.assertFalse(f.args.out.exists())


if __name__ == "__main__":
    unittest.main()
