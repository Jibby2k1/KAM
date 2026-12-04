"""Invented CPU fixture, including independent restores of actual fused AdamW."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import continuation_core as core


IDENTITY = {"seed": core.SEEDS[0], "arm": core.ARMS[0], "exposure_sha256": "1"*64, "layers": (7, 15, 23, 31)}


def serialize(value):
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def pin(raw):
    return sha256(raw).hexdigest()


def toy_batch(index):
    rows = torch.arange(8, dtype=torch.int64)[:, None]
    positions = torch.arange(513, dtype=torch.int64)[None, :]
    return (rows * 7 + positions * 11 + positions.square() * (index+1) + index) % 13


def toy_model():
    modules = nn.ModuleList([nn.Linear(3, 13, bias=True)])
    stack = SimpleNamespace(modules=modules, prefix=False, events=[])
    return stack, core.make_optimizer(modules)


@contextmanager
def prefix(_model, stack, layer):
    assert layer == 7 and not stack.prefix
    stack.prefix = True
    stack.events.append("prefix_enter")
    try:
        yield
    finally:
        stack.prefix = False
        stack.events.append("prefix_exit")


def losses(_model, stack, packed, kl_weight, phase):
    assert stack.prefix and kl_weight == .5 and 0 <= phase <= 3
    stack.events.append(("loss", phase))
    x = packed[:, :-1].float()
    features = torch.stack((x / 3., x.remainder(5.)-2., x.square()/14.), dim=-1)
    teacher = torch.stack([features[..., index % 3] * .03 * (index-6) for index in range(13)], dim=-1)
    logits = teacher + stack.modules[0](features)
    ce = F.cross_entropy(logits.flatten(0, 1), packed[:, 1:].flatten())
    reference = teacher[:, phase::4].log_softmax(dim=-1)
    student = logits[:, phase::4].log_softmax(dim=-1)
    kl = F.kl_div(student, reference, reduction="batchmean", log_target=True) / student.shape[1]
    return ce, kl


class Example:
    def __init__(self):
        torch.manual_seed(15)
        stack, optimizer = toy_model()
        state = optimizer.state_dict()
        state["param_groups"][0]["lr"] = core.TERMINAL_LR
        for index, parameter in enumerate(stack.modules.parameters()):
            state["state"][index] = {"step": torch.tensor(256., dtype=torch.float32),
                                     "exp_avg": torch.full_like(parameter, .001*(index+1)),
                                     "exp_avg_sq": torch.full_like(parameter, .002*(index+1))}
        optimizer.load_state_dict(state)
        adapter, moments = core.capture(stack.modules, optimizer, 256)
        self.parent = {"identity": IDENTITY.copy(), "adapter": adapter, "step": 256}
        self.archive = {**self.parent, "optimizer": moments, "train_seconds": 1., "history": []}
        self.restart_raw = serialize(self.archive)
        self.parent_raw = serialize(self.parent)
        source = sha256()
        step_pins = []
        for index in range(256):
            packed = toy_batch(index)
            width_bytes = packed.numpy().astype("<u4").tobytes(order="C")
            source.update(width_bytes)
            step_pins.append(pin(width_bytes))
        self.manifest = core.exposure_bytes("2"*64, source.hexdigest(), step_pins)
        self.binding = core.Binding(IDENTITY["seed"], IDENTITY["arm"], pin(self.restart_raw), pin(self.parent_raw),
                                    IDENTITY["exposure_sha256"], pin(self.manifest))
        self.exposure = core.Exposure.read(self.manifest, self.binding)

    def restored(self):
        stack, optimizer = toy_model()
        assert core.restore_parent(stack.modules, optimizer, self.restart_raw, self.parent_raw, self.binding) == 256
        return stack, optimizer

    def update(self, stack, optimizer, step, *, packed=None, trace=True):
        return core.native_update(None, stack, optimizer, toy_batch(step-257) if packed is None else packed,
                                  global_step=step, binding=self.binding, exposure=self.exposure, last_layer=7,
                                  reuse_prefix=prefix, losses=losses, trace=trace)


def independent_archived_step(stack, optimizer, packed, global_step):
    """Reference the original trainer and V3 sequence without using native_update."""
    optimizer.zero_grad(set_to_none=True)
    with prefix(None, stack, 7):
        ce, kl = losses(None, stack, packed, .5, (global_step-1) % 4)
    combined = ce + .5 * kl
    combined.backward()
    params = list(stack.modules.parameters())
    gradients = tuple(param.grad.detach().clone() for param in params)
    clip = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    adapter, moments = core.capture(stack.modules, optimizer, global_step)
    return core.Update(global_step, (global_step-1) % 4, core.packed_digest(packed),
                       tuple(x.detach().clone() for x in (ce, kl, combined, clip)), gradients, adapter, moments, True)


class ToyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = Example()

    def test_all_four_phases_and_independent_native_arithmetic(self):
        a, opt_a = self.data.restored()
        b, opt_b = self.data.restored()
        c, opt_c = self.data.restored()
        torch.manual_seed(1800)
        rng_a = torch.get_rng_state().clone()
        first = [self.data.update(a, opt_a, step) for step in range(257, 261)]
        self.assertTrue(core.same_words(rng_a, torch.get_rng_state()))
        torch.manual_seed(1900)
        rng_b = torch.get_rng_state().clone()
        second = [self.data.update(b, opt_b, step) for step in range(257, 261)]
        self.assertTrue(core.same_words(rng_b, torch.get_rng_state()))
        self.assertFalse(core.same_words(rng_a, rng_b))
        manual = [independent_archived_step(c, opt_c, toy_batch(step-257), step) for step in range(257, 261)]
        core.compare_first_four(first, second)
        core.compare_first_four(first, manual)
        self.assertEqual(a.events, b.events)
        self.assertEqual(a.events, [event for phase in range(4) for event in ("prefix_enter", ("loss", phase), "prefix_exit")])
        self.assertTrue(all(step.losses_and_clip[-1].item() > 1. for step in first))
        for now, previous in zip(first, [None, *first[:-1]], strict=True):
            previous_adapter = self.data.parent["adapter"] if previous is None else previous.adapter
            self.assertFalse(core.same_adapter(now.adapter, previous_adapter))
        self.assertEqual(core.float_word(opt_a.param_groups[0]["lr"]), core.TERMINAL_LR_WORD)
        self.assertNotEqual(core.float_word(8e-6), core.TERMINAL_LR_WORD)
        self.assertEqual(core.kl_phase(512), 3)

    def test_resume_matches_uninterrupted_and_atomic_release(self):
        stack, optimizer = self.data.restored()
        for step in (257, 258):
            self.data.update(stack, optimizer, step)
        committed = core.checkpoint_bytes(stack.modules, optimizer, self.data.binding, 258)
        next_offset = core.read_torch(committed, pin(committed))["next_suffix_offset"]
        self.assertEqual(next_offset, 2)
        straight = [self.data.update(stack, optimizer, step) for step in (259, 260)]
        resumed, resumed_opt = toy_model()
        self.assertEqual(core.restore_checkpoint(resumed.modules, resumed_opt, committed, pin(committed), self.data.binding, expected_step=258), 258)
        for absolute_step, reference in zip((259, 260), straight, strict=True):
            core.compare_updates(self.data.update(resumed, resumed_opt, absolute_step), reference)
        with TemporaryDirectory(prefix="toy-checkpoint-", dir=Path(__file__).parent) as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "registered continuation save ages"):
                core.publish_checkpoint(folder / "unregistered.pt", resumed.modules, resumed_opt, self.data.binding, 260)
            with torch.no_grad():
                for value in resumed_opt.state.values():
                    value["step"].fill_(320.)  # Invent a save-age counter without fitting through it.
            path = folder / "synthetic-320.pt"
            checksum = core.publish_checkpoint(path, resumed.modules, resumed_opt, self.data.binding, 320)
            self.assertEqual(pin(path.read_bytes()), checksum)
            with self.assertRaises(FileExistsError):
                core.publish_checkpoint(path, resumed.modules, resumed_opt, self.data.binding, 320)
            self.assertEqual(list(folder.iterdir()), [path])

    def test_binding_words_offsets_and_per_step_faults(self):
        stack, optimizer = self.data.restored()
        # Same-shaped native token values in the wrong batch cannot change the optimizer.
        with self.assertRaisesRegex(ValueError, "requested global suffix offset"):
            self.data.update(stack, optimizer, 257, packed=toy_batch(1))
        with self.assertRaisesRegex(ValueError, "global step does not match"):
            self.data.update(stack, optimizer, 258)
        with self.assertRaisesRegex(ValueError, "outside the declared suffix"):
            self.data.update(stack, optimizer, 256)
        with self.assertRaisesRegex(ValueError, "independent SHA-256"):
            core.restore_parent(stack.modules, optimizer, self.data.restart_raw+b" ", self.data.parent_raw, self.data.binding)
        bad_binding = replace(self.data.binding, parent_exposure_sha256="a"*64)
        other_stack, other_optimizer = toy_model()
        with self.assertRaisesRegex(ValueError, "parent identity, exposure"):
            core.restore_parent(other_stack.modules, other_optimizer, self.data.restart_raw, self.data.parent_raw, bad_binding)
        with self.assertRaisesRegex(ValueError, "same suffix parent binding"):
            core.native_update(None, stack, optimizer, toy_batch(0), global_step=257,
                               binding=bad_binding, exposure=self.data.exposure, last_layer=7,
                               reuse_prefix=prefix, losses=losses)
        changed_snapshot = {**self.data.parent, "adapter": {key: value + .01 for key, value in self.data.parent["adapter"].items()}}
        snapshot_raw = serialize(changed_snapshot)
        invalid = replace(self.data.binding, parent_adapter_sha256=pin(snapshot_raw))
        with self.assertRaisesRegex(ValueError, "archived parent identity, exposure or snapshot"):
            core.restore_parent(other_stack.modules, other_optimizer, self.data.restart_raw, snapshot_raw, invalid)
        with self.assertRaisesRegex(ValueError, "independent SHA-256"):
            replace(self.data.exposure, batch_sha256=tuple(reversed(self.data.exposure.batch_sha256)))
        opt = optimizer.param_groups[0]
        opt["lr"] = 8e-6
        with self.assertRaisesRegex(ValueError, "serialized terminal learning-rate"):
            self.data.update(stack, optimizer, 257)
        opt["lr"] = core.TERMINAL_LR
        step = self.data.update(stack, optimizer, 257)
        self.assertEqual(step.global_step, 257)
        with self.assertRaisesRegex(ValueError, "same suffix parent binding"):
            core.checkpoint_bytes(stack.modules, optimizer, bad_binding, 257)
        commitment = core.checkpoint_bytes(stack.modules, optimizer, self.data.binding, 257)
        changed = core.read_torch(commitment, pin(commitment))
        for key, replacement in (("next_suffix_offset", 2), ("terminal_lr_word", core.float_word(8e-6)),
                                 ("binding", {**asdict(self.data.binding), "suffix_manifest_sha256": "b"*64})):
            altered = serialize({**changed, key: replacement})
            with self.assertRaisesRegex(ValueError, "saved suffix parent, exposure"):
                core.restore_checkpoint(stack.modules, optimizer, altered, pin(altered), self.data.binding, expected_step=257)
        bad_gradients = tuple(g + 1. for g in step.preclip)
        with self.assertRaisesRegex(ValueError, "pre-clipping gradient words differ"):
            core.compare_updates(step, replace(step, preclip=bad_gradients))
        untraced = self.data.update(stack, optimizer, 258, trace=False)
        with self.assertRaisesRegex(ValueError, "fully traced step"):
            core.compare_updates(untraced, untraced)


    def test_v3_strict_policy_guard(self):
        old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
               torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
                core.require_v3_policy(":4096:8")
                with self.assertRaisesRegex(ValueError, "V3 deterministic"):
                    core.require_v3_policy(None)
                torch.use_deterministic_algorithms(True, warn_only=True)
                with self.assertRaisesRegex(ValueError, "V3 deterministic"):
                    core.require_v3_policy(":4096:8")
        finally:
            torch.use_deterministic_algorithms(old[0], warn_only=old[1])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[2:]


if __name__ == "__main__":
    unittest.main()
