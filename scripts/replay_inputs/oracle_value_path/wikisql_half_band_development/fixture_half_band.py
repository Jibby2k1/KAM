"""Verify all half-band schedules and the prerequisite gate on generated BF16 data."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ORACLE = Path(__file__).resolve().parent.parent
sys.path.extend(str(ORACLE / leaf) for leaf in ("wikisql_layer_band_development", "wikisql_edge_bundle",
                                               "wikisql_circuit_geometry", "wikisql_fallback", "wikisql_residual_patch"))
from edge_read import same_words, zero_senders
import half_band as worker
from layer_band import apply_layer_action
from native_intervene import raw_margins


HEADS, KV, D = 4, 2, 4
SHAPE = HEADS, KV, D
DIRECTIONS = {
    "cut_band": ("cut", "native"),
    "rotated_band_cut": ("rotate_removal", "native"),
    "retain_band": ("native", "cut"),
    "rotated_band_add_back": ("rotate_add_back", "cut"),
}
GLOBALS = {worker.STOCK: "native", "all_layer_cut": "cut", "all_layer_rotated_removal": "rotate_removal"}


def independent_action(arm, layer_index):
    if arm in GLOBALS:
        return GLOBALS[arm]
    band, kind = arm.split(".")
    first, final = map(int, band.split("-"))
    return DIRECTIONS[kind][0 if first <= layer_index + 1 <= final else 1]


def native(module, q, k, v, mask, *, dropout, scaling, **kwargs):
    assert module.is_causal and not dropout and mask is None and not kwargs
    keys, values = (x.repeat_interleave(HEADS // KV, dim=1).float() for x in (k, v))
    odds = (q.float() @ keys.transpose(-1, -2)) * scaling
    future = torch.ones(q.size(2), q.size(2), dtype=torch.bool).triu(1)
    result = (odds.masked_fill(future, -torch.inf).softmax(-1) @ values).transpose(1, 2).contiguous().bfloat16()
    return result, None


class ToyDispatch:
    def __init__(self, _model):
        self.original = native
        self.hooked = False

    @contextmanager
    def installed(self):
        assert not self.hooked
        self.hooked = True
        try:
            yield
        finally:
            self.hooked = False


def generated_case(number, width):
    worlds = []
    for world in range(worker.WORLDS):
        prefix = [1, 2 + world, *range(4, width + 1)][:width - 2]
        worlds.append([prefix + [77, 81], prefix + [81, 77]])
    return {"id": f"{number:064x}", "width": width, "receiver": width - 2, "evidence": (1, 2), "worlds": worlds}


def forward_reader(cases, hook):
    generator = torch.Generator().manual_seed(738211)
    by_width = {case["width"]: case for case in cases}
    operands = {width: [tuple(torch.randn(2, width, count, D, generator=generator).bfloat16().transpose(1, 2)
                              for count in (HEADS, KV, KV)) for _ in worker.LAYERS] for width in by_width}
    modules = [SimpleNamespace(layer_idx=i, is_causal=True) for i in worker.LAYERS]
    forwards = []

    def infer(tokens, mask, independent_arm=None):
        assert tokens.shape[0] == 2 and mask.all() and mask.dtype == torch.bool
        width = tokens.size(1)
        case = by_width[width]
        if hook.hooked:
            assert independent_arm is None
            forwards.append(hook.arm)
        carry = tokens.float()[:, :, None, None].expand(2, width, HEADS, D) / 64
        for module, (q, k, v) in zip(modules, operands[width], strict=True):
            current = carry.bfloat16().transpose(1, 2)
            q, v = q + current, v + current[:, :KV]
            if hook.hooked:
                out, _ = hook.forward(module, q, k, v, None, scaling=.5)
            else:
                out, _ = native(module, q, k, v, None, dropout=0., scaling=.5)
                if independent_arm is not None:
                    action = independent_action(independent_arm, module.layer_idx)
                    if action != "native":
                        zeroed, _ = native(module, q, k, zero_senders(v, case["evidence"]), None, dropout=0., scaling=.5)
                        out, _ = apply_layer_action(action, out, case["receiver"], zeroed=zeroed)
            carry = .3 * (carry + out.float())
        # Represent exactly as binary fractions, to exercise signed-word comparison.
        return (carry[:, -1, 0, :2].contiguous() * 256).round() / 256

    return infer, forwards


def reject(run, message):
    try:
        run()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("the generated gate accepted invalid inputs")


def independently_score(cases, infer):
    return {
        case["id"]: [{arm: raw_margins(infer(*worker.previous.mirror_batch(case, world, "cpu"), independent_arm=arm))
                      for arm in worker.ARMS} for world in range(worker.WORLDS)] for case in cases
    }


def test_native():
    early, late = generated_case(1, 7), generated_case(2, 10)
    cases = [early, late]
    hook = worker.attention_type(ToyDispatch, head_layout=SHAPE)(None)
    infer, forwards = forward_reader(cases, hook)
    expected = independently_score(cases, infer)
    flash = {case_id: [row[worker.STOCK] for row in worlds] for case_id, worlds in expected.items()}
    kwargs = {"margins": raw_margins, "exact": same_words, "native_context": nullcontext,
              "device": "cpu", "same_value_cases": 1}
    records = worker.score(cases, expected, flash, infer, hook, **kwargs)
    assert forwards == (
        [arm for _ in range(worker.WORLDS) for arm in (worker.STOCK, worker.SELF, *worker.REFERENCE_ARMS[1:])]
        + list(worker.REFERENCE_ARMS) * worker.WORLDS
        + list(worker.HALF_ARMS) * (len(cases) * worker.WORLDS))
    for case, record in zip(cases, records, strict=True):
        assert set(record) == {"id", "width", "senders", "receivers", "worlds"}
        assert len(record["worlds"]) == worker.WORLDS
        for index, row in enumerate(record["worlds"]):
            assert set(row) == {"margins", "audit"} and tuple(row["margins"]) == tuple(row["audit"]) == worker.ARMS
            for arm in worker.ARMS:
                assert worker.same_margins(row["margins"][arm], expected[case["id"]][index][arm])
                for layer, item in zip(worker.LAYERS, row["audit"][arm], strict=True):
                    action = independent_action(arm, layer)
                    assert item["action"] == action
                    if action != "native":
                        assert item["unregistered_receiver_words_exact"] is True
                        assert (item["reference"], item["target"]) == (("F0", "F") if action == "rotate_add_back" else ("F", "F0"))
    assert worker.canary_cases([late, generated_case(3, 8), early]) == [early, late]
    reject(lambda: worker.canary_cases([early, generated_case(3, 7)]), "two different prompt widths")
    wrong = deepcopy(expected)
    wrong[late["id"]][-1]["9-16.rotated_band_add_back"] = [3., 4.]
    forwards.clear()
    reject(lambda: worker.score(cases, wrong, flash, infer, hook, **kwargs),
           "archived reference margin words differ before the new arms")
    assert not set(forwards).intersection(worker.HALF_ARMS)

    def shared_logit_shift(tokens, mask):
        output = infer(tokens, mask)
        if hook.hooked and hook.arm == worker.STOCK:
            shifted = output + 2.
            assert worker.same_margins(raw_margins(output), raw_margins(shifted))
            return shifted
        return output

    forwards.clear()
    reject(lambda: worker.score(cases, expected, flash, shared_logit_shift, hook, **kwargs),
           "hooked stock changed native A/B logit")
    assert not set(forwards).intersection(worker.HALF_ARMS)
    assert not hook.hooked and not worker.same_margins([-0., 1.], [0., 1.])


def test_parent_tape():
    cases = [generated_case(index, 9) for index in range(1, worker.CASES + 1)]
    pins = {key: sha256(key.encode()).hexdigest() for key in (*worker.SOURCE_FIELDS, "adapter_sha256")}
    source_checkpoint = "f" * 64
    owner_tuple = {arm: [0., 1.] for arm in worker.previous.ARMS}
    rows = [{"id": case["id"], "width": 9, "senders": 2, "receivers": 2,
             "worlds": [{"margins": owner_tuple} for _ in range(worker.WORLDS)]} for case in cases]
    tape = pins | {name: True for name in worker.PARENT_TRUE_FLAGS} | {
        "study": worker.previous.STUDY, "phase": "full", "paired_components": worker.CASES, "seed": worker.SEEDS[0],
        "source_checkpoint_sha256": source_checkpoint, "protocol_sha256": worker.previous.PROSPECT_SHA256,
        "worlds_per_case": worker.WORLDS, "mirrors_per_world": worker.MIRRORS, "band_arms": list(worker.previous.ARMS),
        "layers": list(worker.LAYERS), "held_worlds_accessed": False, "records": rows}
    archive = worker.admit_parent_tape(tape, cases, worker.SEEDS[0], pins, source_checkpoint)
    assert set(archive) == {row["id"] for row in rows}
    assert all(tuple(world) == worker.REFERENCE_ARMS for worlds in archive.values() for world in worlds)
    reject(lambda: worker.admit_parent_tape(tape | {"records": rows[::-1]}, cases, worker.SEEDS[0], pins, source_checkpoint),
           "anonymous case and source geometry")
    reject(lambda: worker.admit_parent_tape(tape | {"phase": "canary"}, cases, worker.SEEDS[0], pins, source_checkpoint),
           "exact original development lineage")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        test_native()
        test_parent_tape()
    print("Verified 15 BF16 arm schedules, two-width canary, exact stock, and all earlier references before half arms.")
