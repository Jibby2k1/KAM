"""Full invented old/new custody fixtures. No native model or private source artifacts."""
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_fresh_components as worker


fresh = worker.fresh
native = worker.native


def pin(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, data):
    native.write_once(path, data)
    return pin(path)


class Fixture:
    def __init__(self, base):
        self.new, self.previous, self.engineering, self.confirmation = [base / name for name in
                                                                      ("new", "previous", "engineering", "confirmation")]
        for folder in (self.new, self.previous, self.engineering, self.confirmation):
            folder.mkdir(mode=0o700)
        self.old_gate = self.previous / "archived-engineering.safe.json"
        self.new_gate = self.new / "new-engineering.safe.json"
        roles = {"engineering": "1"*64, "confirmation": "2"*64}
        membership = {"engineering": "3"*64, "confirmation": "4"*64}
        self.materials = {role: {"role": role, "articles": 2 * count,
                                "articles_by_width": dict.fromkeys(fresh.BANDS, count), "membership_sha256": membership[role],
                                "wire_sha256": ("5" if role == "engineering" else "6")*64,
                                "ranges_sha256": ("7" if role == "engineering" else "8")*64}
                          for role, count in fresh.ROLE_COUNTS.items()}
        self.common = {**dict.fromkeys(worker.ARCHIVE_COMMON_KEYS, "e"*64),
                       "materialization_sha256_by_role": roles, "membership_sha256_by_role": membership}
        self.authority = {"fits": {str(seed): {arm: {"checkpoints": {str(age): f"{seed + age + 10*(arm == 'top4-silu'):064x}"
                                                                  for age in fresh.AGES}} for arm in fresh.ARMS}
                                   for seed in fresh.SEEDS}}
        self.branch = {"selected_branch": "focal", "fresh_predecessor_result_sha256": "b"*64,
                       "source_receipt_sha256": "c"*64, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
                       "materialization_sha256_by_role": roles}
        self.source = {"membership_files_sha256": membership}
        self.cases = {role: [SimpleNamespace(row={"id": f"{10000*index + i:064x}", "prompt_width": 2500 if i < count else 4800})
                             for i in range(2 * count)] for index, (role, count) in enumerate(fresh.ROLE_COUNTS.items())}
        self.predecessor = {"source_roles": {role: {key: value for key, value in material.items()
                                                   if key in ("articles", "articles_by_width", "wire_sha256", "ranges_sha256")}
                                             for role, material in self.materials.items()}, "schedulers": {}}
        self.make_old()
        self.context = worker.Context(self.branch, "a"*64, self.predecessor, self.source, self.common, self.authority, "d"*64)
        self.state = self.context.states[0]
        self.refs = self.make_new_gate()
        self.args = SimpleNamespace(phase="confirmation", output_root=self.new, engineering_dir=self.engineering,
                                    confirmation_dir=self.confirmation, new_engineering_gate=self.new_gate,
                                    new_engineering_gate_sha256=pin(self.new_gate), previous_native_root=self.previous,
                                    previous_engineering_roster=self.old_gate, seed=self.state[0], arm=self.state[1], age=self.state[2])
        self.archive = fresh.destination(self.previous, "confirmation", self.state) / worker.ARCHIVE_SCORE_NAME

    def make_old(self):
        old_refs = {}
        for index, state in enumerate(fresh.STATES):
            eng_job = str(7000 + index)
            meta = fresh.identity(self.common, self.materials["engineering"], self.authority, state, "engineering", eng_job, None)
            folder = fresh.destination(self.previous, "engineering", state)
            folder.mkdir(mode=0o700)
            digest = write(folder / worker.ARCHIVE_RECEIPT_NAME, fresh.execution_receipt(meta, None))
            old_refs[fresh.state_label(state)] = {"job_id": eng_job, "execution_sha256": digest}
        result = fresh.engineering_roster(self.previous, old_refs, self.common, self.materials["engineering"], self.authority)
        old_pin = write(self.old_gate, result)
        self.branch["previous_engineering_roster_sha256"] = old_pin
        for index, state in enumerate(fresh.STATES):
            confirm_job = str(8000 + index)
            label = fresh.state_label(state)
            engineering = old_refs[label]
            meta = fresh.identity(self.common, self.materials["confirmation"], self.authority, state, "confirmation", confirm_job,
                                  engineering["execution_sha256"], old_pin)
            folder = fresh.destination(self.previous, "confirmation", state)
            folder.mkdir(mode=0o700)
            header = {"study": fresh.TAPE, **{name: meta[name] for name in fresh.TAPE_IDENTITY}}
            tape = write(folder / worker.ARCHIVE_SCORE_NAME, {**header,
                         "rows": [{"id": case.row["id"], "stock": {}, "cuts": {}} for case in self.cases["confirmation"]]})
            terminal = write(folder / worker.ARCHIVE_RECEIPT_NAME, fresh.execution_receipt(meta, tape))
            self.predecessor["schedulers"][label] = {"execution_sha256": terminal, "execution_job_id": confirm_job,
                                                     "engineering_sha256": engineering["execution_sha256"],
                                                     "engineering_job_id": engineering["job_id"],
                                                     "checkpoint_sha256": meta["checkpoint_sha256"], "score_tape_sha256": tape}

    def make_new_gate(self):
        refs = {}
        for index, state in enumerate(self.context.states):
            job = str(9000 + index)
            meta = worker.identity(self.context, self.materials["engineering"], state, "engineering", job)
            receipt = worker.publish(worker.destination(self.new, "engineering", state), meta, None)
            refs[fresh.state_label(state)] = {"execution_sha256": pin(receipt), "job_id": job}
        value = worker.engineering_gate(self.new, refs, self.context, self.materials["engineering"])
        write(self.new_gate, value)
        return refs

    def fake_material(self, context, directory, role):
        assert directory == getattr(self, role) and context == self.context
        return self.materials[role]

    def fake_cases(self, directory, source, material):
        assert source == self.source
        return self.cases[material["role"]]


class Tests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.fixture = Fixture(Path(self.directory.name))

    def test_native_checkpoint_file_commitment_and_tensor_fingerprint_are_independent(self):
        f = self.fixture
        seed, arm, age = f.state
        file_pin = worker.checkpoint(f.context, f.state)
        tensor_pin = "c" * 64
        initial_pin = "1" * 64
        fitted_state = {"adapter_words": tensor_pin}
        fitted_identity = {"initial_sha256": initial_pin}
        fits = SimpleNamespace(fits={arm: {"identity": fitted_identity}})
        file_pins = {arm: {str(age): file_pin}}
        model = SimpleNamespace(training=False)
        close_calls = []

        class Stack:
            def __init__(self, model, seed, arm):
                self.modules = self
                self.state = {"initial_words": initial_pin}

            def eval(self):
                pass

            def state_dict(self):
                return self.state

            def load_state_dict(self, state, *, strict):
                assert strict and state is fitted_state
                self.state = state

            def close(self):
                close_calls.append(True)

        def fingerprint(state):
            return next(iter(state.values()))

        banks = {(arm, age): (fitted_state, tensor_pin)}
        modules = {
            "run_native_forward": SimpleNamespace(approved_imports=lambda stage: None,
                                                   native_precision=lambda: native.REFERENCE_PRECISION,
                                                   read_reference_fits=lambda *args: fits),
            "kam_adapter_preservation": SimpleNamespace(layers_for=lambda model: native.LAYERS,
                                                         load_registered_model=lambda root: (model, None)),
            "kam_live_token_factorial": SimpleNamespace(LiveTokenStack=Stack, fingerprint=fingerprint),
            "kam_pretrained_adapters": SimpleNamespace(mixed_precision=object()),
            "run_fit_probe": SimpleNamespace(admit_weights=lambda *args: (banks, file_pins),
                                              verify_registered_model=lambda *args: (
                                                  native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"])),
        }
        args = SimpleNamespace(stage=f.new, work=f.new, root=f.new)
        with (patch.dict(sys.modules, modules), patch.object(worker.torch.cuda, "is_available", return_value=True),
              patch.object(worker.torch.cuda, "device_count", return_value=1)):
            self.assertNotEqual(file_pin, tensor_pin)
            with worker.native_model(args, f.context, f.state) as (loaded_model, stack, _):
                self.assertIs(loaded_model, model)
                self.assertEqual(fingerprint(stack.modules.state_dict()), tensor_pin)
            banks[arm, age] = (fitted_state, "d" * 64)
            with self.assertRaisesRegex(ValueError, "direct model state words differ"):
                with worker.native_model(args, f.context, f.state):
                    self.fail("wrong tensor digest reached native evaluation")
            file_pins[arm][str(age)] = "b" * 64
            with self.assertRaisesRegex(ValueError, "fitted checkpoint bytes differ"):
                with worker.native_model(args, f.context, f.state):
                    self.fail("wrong file digest reached native evaluation")
        self.assertEqual(close_calls, [True, True])

    def test_confirmation_previous_tape_authenticated_before_role_receipt_or_raw(self):
        f = self.fixture
        events = []
        reader = native.read_json

        def observed(path, *args, **kwargs):
            if path == f.archive:
                events.append("old tape")
            if path == f.new_gate:
                events.append("new all-state gate")
            return reader(path, *args, **kwargs)

        def material(context, directory, role):
            events.append(role + " material")
            return f.fake_material(context, directory, role)

        def cases(directory, source, material):
            events.append("new role wire")
            return f.fake_cases(directory, source, material)

        with (patch.object(native, "read_json", observed), patch.object(worker, "read_material", material),
              patch.object(fresh, "read_cases", cases)):
            metadata, rows, previous = worker.prepare_state(f.args, f.context, f.state, "9500")
        self.assertEqual(events, ["engineering material", "new all-state gate", "old tape", "confirmation material", "new role wire"])
        self.assertEqual(metadata["archived_state_score_tape_sha256"], pin(f.archive))
        self.assertEqual(len(rows), 96)
        self.assertEqual([row["id"] for row in previous], [row.row["id"] for row in rows])

    def test_engineering_has_only_engineering_material_and_no_old_tape(self):
        f = self.fixture
        args = SimpleNamespace(**vars(f.args))
        args.phase = "engineering"
        for key in ("confirmation_dir", "new_engineering_gate", "new_engineering_gate_sha256", "previous_native_root",
                    "previous_engineering_roster"):
            setattr(args, key, None)
        with (patch.object(worker, "read_previous_tape") as old_tape,
              patch.object(worker, "read_material", side_effect=f.fake_material) as material,
              patch.object(fresh, "read_cases", side_effect=f.fake_cases) as raw):
            metadata, cases, previous = worker.prepare_state(args, f.context, f.state, "9900")
        old_tape.assert_not_called()
        material.assert_called_once_with(f.context, f.engineering, "engineering")
        raw.assert_called_once_with(f.engineering, f.source, f.materials["engineering"])
        self.assertIsNone(previous)
        self.assertIsNone(metadata["archived_state_score_tape_sha256"])
        self.assertEqual(len(cases), 16)
        args.confirmation_dir = f.confirmation
        with patch.object(fresh, "read_cases") as blocked:
            with self.assertRaisesRegex(ValueError, "only the engineering role"):
                worker.prepare_state(args, f.context, f.state, "9900")
            blocked.assert_not_called()

    def test_unchanged_gate_hash_cannot_hide_a_tampered_sibling_receipt(self):
        f = self.fixture
        sibling = worker.destination(f.new, "engineering", f.context.states[-1]) / worker.RECEIPT_NAME
        sibling.write_bytes(b"changed sibling\n")
        with (patch.object(worker, "read_material", side_effect=f.fake_material) as material,
              patch.object(fresh, "read_cases") as raw, patch.object(worker, "read_previous_tape") as old_tape):
            with self.assertRaisesRegex(ValueError, "failed its SHA-256"):
                worker.prepare_state(f.args, f.context, f.state, "9500")
            material.assert_called_once_with(f.context, f.engineering, "engineering")
            old_tape.assert_not_called()
            raw.assert_not_called()

    def test_corrupt_predecessor_tape_and_wrong_order_stop_before_model(self):
        f = self.fixture
        original = f.archive.read_bytes()
        with (patch.object(worker, "read_material", side_effect=f.fake_material) as material,
              patch.object(fresh, "read_cases") as raw, patch.object(worker, "native_model") as model):
            f.archive.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "failed its SHA-256"):
                worker.prepare_state(f.args, f.context, f.state, "9500")
            material.assert_called_once_with(f.context, f.engineering, "engineering")
            raw.assert_not_called()
            model.assert_not_called()
        f.archive.write_bytes(original)
        with (patch.object(worker, "read_material", side_effect=f.fake_material),
              patch.object(fresh, "read_cases", return_value=f.cases["confirmation"][::-1]),
              patch.object(worker, "native_model") as model):
            with self.assertRaisesRegex(ValueError, "identical opaque order"):
                worker.prepare_state(f.args, f.context, f.state, "9500")
            model.assert_not_called()

    def test_selected_branch_and_job_injection_and_sealed_output(self):
        f = self.fixture
        selected, wrong_state = f.state, fresh.STATES[0]
        with self.assertRaisesRegex(ValueError, "outside the verified selected component branch"):
            worker.prepare_state(f.args, f.context, wrong_state, "9500")
        with self.assertRaisesRegex(ValueError, "reuses an old job"):
            worker.prepare_state(f.args, f.context, selected, "7000")
        wrong = deepcopy(f.refs)
        wrong.pop(fresh.state_label(selected))
        with self.assertRaisesRegex(ValueError, "exactly every state"):
            worker.engineering_gate(f.new, wrong, f.context, f.materials["engineering"])
        with patch.object(worker, "read_material", side_effect=f.fake_material):
            with self.assertRaisesRegex(ValueError, "distinct from all new engineering"):
                worker.prepare_state(f.args, f.context, selected, "9000")
        engineering_dir = worker.destination(f.new, "engineering", selected)
        self.assertFalse((engineering_dir / worker.SCORE_NAME).exists())
        with (patch.object(worker, "read_material", side_effect=f.fake_material),
              patch.object(fresh, "read_cases", side_effect=f.fake_cases),
              patch.object(worker, "evaluate", return_value=[{"generated": i} for i in range(96)])):
            result = worker.run_state(f.args, f.context, "9500")
        safe = native.read_json(result, pin(result), private=True)
        self.assertEqual(safe["articles"], 96)
        self.assertEqual(safe["ordinary_forwards"], 2304)
        self.assertTrue(safe["old_confirmation_tape_opened"])
        score = result.parent / worker.SCORE_NAME
        self.assertEqual(pin(score), safe["score_tape_sha256"])
        tape = native.read_json(score, safe["score_tape_sha256"], private=True)
        self.assertEqual(tape["study"], worker.TAPE)
        self.assertEqual(len(tape["rows"]), 96)


if __name__ == "__main__":
    unittest.main()
