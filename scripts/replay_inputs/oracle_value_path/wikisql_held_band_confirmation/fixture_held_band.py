"""Check the seven held arms, frozen stock gate and page chain on invented BF16 tensors."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch


ORACLE = Path(__file__).resolve().parent.parent
sys.path.extend(str(ORACLE / name) for name in ("wikisql_layer_band_development", "wikisql_edge_bundle",
                "wikisql_circuit_geometry", "wikisql_fallback", "wikisql_residual_patch"))
sys.path.append(str(ORACLE.parent / "wikisql_held_edge_source"))

import held_band as worker
from edge_read import same_words
from native_intervene import raw_margins
from residual_patch import write_json


HEADS = 4, 2, 4


def native_read(module, q, k, v, mask, *, dropout, scaling):
    assert mask is None and not dropout and module.is_causal
    keys = k.repeat_interleave(HEADS[0] // HEADS[1], dim=1)
    values = v.repeat_interleave(HEADS[0] // HEADS[1], dim=1)
    denied = torch.ones(q.size(-2), q.size(-2), dtype=torch.bool).triu(1)
    weights = ((q.float() @ keys.float().transpose(-1, -2)) * scaling).masked_fill(denied, -torch.inf).softmax(-1)
    return (weights @ values.float()).transpose(1, 2).contiguous().bfloat16(), None


class DummyDispatch:
    def __init__(self, model):
        self.original = native_read
        self.in_hook = False

    @contextmanager
    def installed(self):
        assert not self.in_hook
        self.in_hook = True
        try:
            yield
        finally:
            self.in_hook = False


def build_cases():
    records = []
    for i, width in enumerate((7, 9)):
        worlds = []
        for world in range(3):
            first = list(range(1 + world, width + 1 + world))
            worlds.append([first, [*first[:-2], first[-1], first[-2]]])
        records.append({"id": f"{i+1:064x}", "width": width, "evidence": (1, 2), "receiver": 5, "worlds": worlds})
    return records


def generate_inference(cases, hook, calls):
    generator = torch.Generator().manual_seed(738170)
    operands = {case["width"]: [tuple(torch.randn(2, case["width"], heads, HEADS[2], generator=generator)
                                      .bfloat16().transpose(1, 2) for heads in (HEADS[0], HEADS[1], HEADS[1]))
                                for _ in worker.LAYERS] for case in cases}
    modules = [SimpleNamespace(layer_idx=layer, is_causal=True) for layer in worker.LAYERS]

    def infer(tokens, mask):
        width = tokens.size(1)
        assert tokens.shape == (2, width) and mask.all()
        calls.append((width, hook.arm if hook.in_hook else None))
        carry = tokens.float()[:, :, None, None].expand(2, width, HEADS[0], HEADS[2]) / 64
        for module, (q, k, v) in zip(modules, operands[width], strict=True):
            current = carry.bfloat16().transpose(1, 2)
            if hook.in_hook:
                output, _ = hook.forward(module, q + current, k, v + current[:, :HEADS[1]], None, scaling=.5)
            else:
                output, _ = native_read(module, q + current, k, v + current[:, :HEADS[1]], None, dropout=0., scaling=.5)
            carry = (carry + output.float()) * .15
        return (carry[:, -1, 0, :2].contiguous() * 128).round() / 128

    return infer


def reject(callback, message):
    try:
        callback()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("the held worker accepted an invalid replay")


def check_replay():
    cases, calls = build_cases(), []
    hook = worker.development.attention_type(DummyDispatch, head_layout=HEADS)(None)
    infer = generate_inference(cases, hook, calls)
    clean, stock = worker.held.clean_reference(cases, infer, raw_margins, nullcontext, "cpu")
    pages = worker.replay(cases, clean, stock, infer, hook, raw_margins, same_words, "cpu", same_value_cases=1)
    assert [arm for _, arm in calls[:6]] == [None] * 6
    assert [arm for _, arm in calls[6:15]] == [worker.STOCK, worker.development.SELF] * 3 + [worker.STOCK] * 3
    expected = tuple(arm for phase in worker.EDIT_PHASES for arm in worker.PHASES[phase][1])
    assert [arm for _, arm in calls[15:]] == list(expected) * 6
    assert Counter(width for width, _ in calls) == {7: 27, 9: 24}
    for phase, rows in pages.items():
        names = worker.PHASES[phase][1]
        for case, row in zip(cases, rows, strict=True):
            assert set(row) == {"id", "width", "worlds"} and (row["id"], row["width"]) == (case["id"], case["width"])
            assert len(row["worlds"]) == 3
            for world in row["worlds"]:
                assert set(world) == {"margins", "audit"} and tuple(world["margins"]) == tuple(world["audit"]) == names
                assert all(len(world["audit"][arm]) == 32 for arm in names)
    for row, reference in zip(pages["stock"], stock, strict=True):
        assert [world["margins"][worker.STOCK] for world in row["worlds"]] == reference["worlds"]

    def shifted(tokens, mask):
        logits = infer(tokens, mask)
        if hook.arm == worker.STOCK:
            shifted_logits = logits + 2.
            assert raw_margins(shifted_logits) == raw_margins(logits)
            return shifted_logits
        return logits

    begin = len(calls)
    reject(lambda: worker.replay(cases, clean, stock, shifted, hook, raw_margins, same_words, "cpu", same_value_cases=1),
           "terminal A/B words")
    assert calls[begin:] == [(7, worker.STOCK)]
    return pages


def check_atomic(pages):
    with TemporaryDirectory(prefix="kam-held-band-generated-") as directory, patch.object(worker.held, "HELD_CASES", 2):
        stage = Path(directory)
        common = {"seed": 731201, "paired_components": 2, "nominee": worker.NOMINEE}

        def failing_writer(path, payload):
            if payload["phase"] == "band":
                raise ValueError("invented failure before seal")
            write_json(path, payload)

        reject(lambda: worker.seal_pages(stage, common, pages, failing_writer), "invented failure")
        assert list(stage.iterdir()) == []
        worker.seal_pages(stage, common, pages, write_json)
        target = worker.output_path(stage, common["seed"], False)
        assert set(path.name for path in target.iterdir()) == {name for name, _ in worker.PHASES.values()}
        previous = None
        for phase, (name, _) in worker.PHASES.items():
            path = target / name
            raw = path.read_bytes()
            page = json.loads(raw)
            assert page["study"] == worker.STUDY and page["phase"] == phase and page["nominee"] == [9, 16]
            assert page["prior_page_sha256"] == previous and page["records"] == pages[phase]
            assert not path.stat().st_mode & 0o077
            previous = sha256(raw).hexdigest()
        reject(lambda: worker.seal_pages(stage, common, pages, write_json), "already exists")


if __name__ == "__main__":
    old_mask = os.umask(0o077)
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            check_atomic(check_replay())
    finally:
        os.umask(old_mask)
    print("Generated held seven-arm BF16 replay, stock-first exact parity, and atomic phase-page chain passed")
