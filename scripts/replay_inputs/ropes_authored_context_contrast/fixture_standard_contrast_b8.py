"""Generated-only tests of the amended ROPES physical B8 schedule."""

from pathlib import Path
from types import SimpleNamespace

from fixture_standard_contrast import check_custody_and_schedule, reject
import run_standard_contrast_b8 as worker


def check_generated_parity():
    rows = [[i] * (1 + i % 4) for i in range(8)]
    calls = []

    def decode(inputs):
        calls.append(len(inputs))
        assert len(inputs) in (1, 8)
        return [(f"invented-{row[0]}", (row[0],), "eos") for row in inputs]

    assert all(worker.generated_parity(decode, rows).values())
    assert calls == [8, 8] + [1] * 8 + [8, 8]

    def duplicated_but_changed(inputs):
        results = decode(inputs)
        if len(inputs) == 8 and inputs[:4] == inputs[4:]:
            results[0] = results[4] = (results[0][0], (*results[0][1], 42), "eos")
        return results

    mismatch = worker.generated_parity(duplicated_but_changed, rows)
    assert mismatch["generated_tail_b8_duplicate_parity"] and mismatch["generated_tail_b8_repeat_parity"]
    assert not mismatch["generated_tail_b8_reference_parity"] and not mismatch["generated_tail_b8_singleton_parity"]


def check_native_repeats(wire, groups):
    calls = []

    def decode(rows):
        ordinals = [row[0] - 1 for row in rows]
        assert len(ordinals) == 8
        calls.append(ordinals)
        return [(f"invented-{i}", (i, 33), "eos") for i in ordinals], .25

    predictions, times = worker.evaluate_wire(wire, groups, decode, lambda: None)
    tail = groups[-1] + groups[-1]
    assert calls == [groups[0], *groups[:-1], tail, tail]
    assert times == [.25] * 244 and len(calls) == 246
    assert predictions == [{"ordinal": i, "completion": f"invented-{i}", "stop": "eos", "generated_tokens": 2}
                           for i in range(1948)]

    for fail_call, offset, expected_error in ((2, 0, worker.RepeatedBatchMismatch),
                                               (245, 4, worker.DuplicateTailMismatch),
                                               (246, 4, worker.DuplicateTailMismatch)):
        calls.clear()

        def drifting(rows):
            outputs, elapsed = decode(rows)
            if len(calls) == fail_call:
                text, ids, stop = outputs[offset]
                outputs[offset] = text, (*ids, 42), stop
            return outputs, elapsed

        try:
            worker.evaluate_wire(wire, groups, drifting, lambda: None)
        except expected_error:
            assert len(calls) == fail_call
        else:
            raise AssertionError("native repeat or duplicate drift was released")

    calls.clear()

    def both_copies_drift(rows):
        outputs, elapsed = decode(rows)
        if len(calls) == 246:
            text, ids, _ = outputs[0]
            outputs[0] = outputs[4] = text, ids, "budget"
        return outputs, elapsed

    reject(lambda: worker.evaluate_wire(wire, groups, both_copies_drift, lambda: None), "exact repeated")


def check_admission(cfg, geometry):
    calls = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None,
                                                     max_memory_allocated=lambda: 10, max_memory_reserved=lambda: 20))
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[8, 9]))

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt and messages[0]["role"] == "user"
            return messages[0]["content"]

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [ord(char) for char in text]

    def decode(model, _stack, _tokenizer, inputs, task, **kwargs):
        forced = model.generation_config.eos_token_id == []
        calls.append((len(inputs), forced))
        assert len(inputs) in (1, 8) and task == "gsm8k" and kwargs["max_new_tokens"] == 64
        if forced:
            assert len(inputs) == 8 and all(len(row) == geometry["max_native_prompt_tokens"] for row in inputs)
            kwargs["trace"].extend([([20] * 64, "budget")] * len(inputs))
        else:
            kwargs["trace"].extend(([row[-2]], "eos") for row in inputs)
        return [f" invented-{row[-2]} " for row in inputs]

    cache = {"mean_abs": .01, "max_abs": .03, "same_argmax": 2, "cases": 2}
    receipt = worker.identity("b" * 64, "generated-checkpoint")
    admission = worker.preflight(cfg, {"geometry": geometry}, receipt, fake_torch, model, Tokenizer(), None,
                                 decode, lambda *_: cache, worker.monotonic(), .01, [8, 9])
    assert admission["go"] and admission["physical_batch_size"] == 8 and admission["physical_batches"] == 244
    assert admission["native_wire_opened_before_admission"] is False and admission["native_geometry"] == geometry
    assert admission["actual_cache_parity"] == cache and admission["batch_amendment_sha256"] == worker.AMENDMENT
    assert set(admission["warmed_forced_64_batch_s"]) == {"b8"} and len(admission["warmed_forced_64_batch_s"]["b8"]) == 2
    assert calls == [(8, False)] * 2 + [(1, False)] * 8 + [(8, False)] * 2 + [(8, True)] * 3
    assert model.generation_config.eos_token_id == [8, 9]
    assert worker.forecast([.8, 1.], 10., {"projection_slack": 1.3, "closeout_seconds": 60}) == 10 + 1.3 * 246 + 60


if __name__ == "__main__":
    worker.e314.check(Path(__file__).with_name("BATCH_AMENDMENT.md"), worker.AMENDMENT)
    cfg = worker.e314.plan()
    wire, groups = check_custody_and_schedule()
    check_generated_parity()
    check_native_repeats(wire, groups)
    check_admission(cfg, worker.v1.layout([len(row["tokens"]) for row in wire])[1])
    print("Generated amended ROPES B8-only admission, duplicate-tail parity, repeat stops and 1,948 ordinal counts passed")
