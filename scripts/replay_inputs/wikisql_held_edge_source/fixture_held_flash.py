"""Verify two frozen shape batches, the stock check and atomic held tapes on CPU."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import held_flash as held
from materialize_held import CAPACITY_SHA256
from native_intervene import exact_logits, raw_margins
from qualify_held import write


class ToyHook:
    arm = None

    @contextmanager
    def installed(self):
        if self.arm is not None:
            raise AssertionError("fixture hook leaked out of its native context")
        self.arm = "unset"
        try:
            yield
        finally:
            self.arm = None

    def set_run(self, case, arm):
        self.arm = arm
        self.audit = {}


def check():
    device = "cpu"
    calls = []
    hook = ToyHook()
    cases = [{"id": f"{ordinal+1:064x}", "width": width,
              "worlds": [[[world + 7, *([2] * (width - 1))], [world + 11, *([3] * (width - 1))]]
                         for world in range(held.WORLDS)]}
             for ordinal, width in enumerate((7, 12))]

    @contextmanager
    def native_context():
        assert hook.arm is None
        yield

    def pretend_infer(tokens, mask):
        assert bool(mask.all()) and tokens.shape == mask.shape and len(tokens) == held.MIRRORS
        calls.append((hook.arm, tokens.size(1), tuple(tokens[:, 0].tolist())))
        first = tokens[:, 0].float()
        base = torch.stack((first, 2 * first), dim=1)
        if hook.arm == "flash_self":
            hook.audit = dict.fromkeys(held.LAYERS, True)
        elif hook.arm in held.FLASH_ARMS:
            index = held.FLASH_ARMS.index(hook.arm)
            hook.audit = {layer: {"fixture_marker": index, "fixture_layer": layer} for layer in held.LAYERS}
            base[:, 1] -= index + 1
        return base

    clean, stock = held.clean_reference(cases, pretend_infer, raw_margins, native_context, device)
    assert all(arm is None for arm, _, _ in calls) and len(calls) == 6
    assert [row["worlds"] for row in stock] == [[[7, 11], [8, 12], [9, 13]]] * 2
    patched = held.replay_patched(cases, clean, stock, pretend_infer, hook, raw_margins, exact_logits,
                                  device, same_value_cases=1)
    assert sum(arm == "flash_self" for arm, _, _ in calls) == 3
    assert [[list(world["margins"]) for world in row["worlds"]] for row in patched] == [
        [["flash", *held.FLASH_ARMS]] * held.WORLDS] * 2
    for row, stock_row in zip(patched, stock, strict=True):
        assert set(row) == {"id", "width", "worlds"}
        for world, reference in zip(row["worlds"], stock_row["worlds"], strict=True):
            assert world["margins"]["flash"] == reference
            assert world["margins"]["flash_removal"] == [ref - 1 for ref in reference]
            assert set(world["audit"]) == set(held.FLASH_ARMS)
            assert [entry["fixture_layer"] for entry in world["audit"]["flash_removal"]] == list(held.LAYERS)

    def margin_preserving_drift(tokens, mask):
        base = pretend_infer(tokens, mask)
        return base + 1 if hook.arm == "flash" else base

    try:
        held.replay_patched(cases, clean, stock, margin_preserving_drift, hook, raw_margins, exact_logits,
                            device, same_value_cases=1)
    except ValueError as error:
        assert "projection words" in str(error)
    else:
        raise AssertionError("the held fixture did not detect exact-word drift with unchanged margins")

    with TemporaryDirectory(prefix="kam-held-flash-fixture-") as directory:
        root = Path(directory)
        common = {"seed": 731201, "paired_components": 2, "source_capacity_sha256": CAPACITY_SHA256}
        with patch.object(held, "HELD_CASES", 2):
            held.seal_full(root, common, patched, stock, {"stock_logits_exact": True}, write)
        stage = root / "held-flash-731201"
        outcome_path = stage / "held-flash-731201.private.json"
        stock_path = stage / "held-flash-stock-731201.private.json"
        assert {path.name for path in root.iterdir()} == {"held-flash-731201"}
        outcome, ordinary = json.loads(outcome_path.read_bytes()), json.loads(stock_path.read_bytes())
        assert outcome["records"] == patched and ordinary["records"] == stock
        held.pinned_bytes(stock_path, outcome["stock_reference_sha256"])
        assert not any(path.stat().st_mode & 0o077 for path in (stage, stock_path, outcome_path))
    print("Generated held Flash worker fidelity and paired private tape fixture passed")


if __name__ == "__main__":
    check()
