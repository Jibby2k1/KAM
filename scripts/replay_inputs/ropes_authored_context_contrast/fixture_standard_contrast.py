"""Generated-only checks of blinded ROPES layouts, batch parity and repeats."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import run_standard_contrast as worker


def reject(callback, expected):
    try:
        callback()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("an invalid generated fixture was accepted")


def generated_inputs():
    return [{"ordinal": i, "tokens": [i + 1] * (1 + (13 * i) % 19)} for i in range(worker.ROWS)]


def source_shape(wire):
    ordered = sorted(enumerate(wire), key=lambda pair: (len(pair[1]["tokens"]), pair[0]))
    groups = [[i for i, _ in ordered[begin:begin+8]] for begin in range(0, worker.ROWS, 8)]
    counts = {}
    for group in groups:
        key = len(group), max(len(wire[i]["tokens"]) for i in group)
        counts[key] = counts.get(key, 0) + 1
    return groups, {"rows": 1948, "batches": 244, "full_batches": 243, "tail_batch_size": 4,
                    "min_native_prompt_tokens": 1, "max_native_prompt_tokens": 19,
                    "physical_batch_width_histogram": [[size, width, value]
                                                       for (size, width), value in sorted(counts.items())]}


def check_custody_and_schedule():
    wire = generated_inputs()
    expected, geometry = source_shape(wire)
    assert worker.layout([len(row["tokens"]) for row in wire]) == (expected, geometry)
    assert len(expected) == 244 and all(len(group) == 8 for group in expected[:-1]) and len(expected[-1]) == 4
    assert geometry["physical_batch_width_histogram"][0] == [4, 19, 1]
    with TemporaryDirectory(prefix="generated-ropes-contrast-") as directory:
        folder = Path(directory)
        wire_hash = worker.e314.write(folder / "blind-wire.json", wire)
        source = worker.source_lineage() | {"blind_wire_sha256": wire_hash, "gold_sha256": "b" * 64, "geometry": geometry}
        source_file = folder / "source-receipt.json"
        pin = worker.e314.write(source_file, source)
        folder.chmod(0o700)
        for filename in (source_file, folder / "blind-wire.json"):
            filename.chmod(0o600)
        worker.validate_inference(folder)
        assert worker.verify_source(source_file, pin, 4032) == source
        worker.e314.check(folder / "blind-wire.json", wire_hash)
        assert worker.validate_wire(wire, source, 4096, 128256) == expected
        reject(lambda: worker.verify_source(source_file, "1" * 64, 4032), "digest does not match")
        malformed = deepcopy(source)
        malformed["geometry"]["physical_batch_width_histogram"].reverse()
        reject(lambda: worker.validate_geometry(malformed["geometry"], 4032), "physical histogram")
        reject(lambda: worker.validate_wire(wire[:-1], source, 4096, 128256), "incomplete")
        reject(lambda: worker.validate_wire([wire[1], wire[0], *wire[2:]], source, 4096, 128256), "invalid blind")
        reject(lambda: worker.validate_wire([wire[0] | {"gold": "generated"}, *wire[1:]], source, 4096, 128256),
               "invalid blind")
        reject(lambda: worker.validate_wire([wire[0] | {"tokens": [1] * 20}, *wire[1:]], source, 4096, 128256),
               "sealed geometry")
        (folder / "gold.json").touch()
        reject(lambda: worker.validate_inference(folder), "only its two authorized")
        (folder / "gold.json").unlink()
        (folder / "blind-wire.json").unlink()
        (folder / "blind-wire.json").symlink_to(source_file)
        reject(lambda: worker.validate_inference(folder), "owner-only")
    return wire, expected


def check_generated_parity():
    net = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[8, 9]))
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
    rows = [[i] * (1 + i % 4) for i in range(worker.BATCH)]
    calls = []

    def source_decoder(model, _stack, _tokenizer, inputs, task, **kwargs):
        calls.append(len(inputs))
        assert task == "gsm8k" and not kwargs["numeric_stop_pattern"].search("#### 42\n")
        assert kwargs["max_new_tokens"] == 64
        if model.generation_config.eos_token_id == []:
            kwargs["trace"].extend([([3] * 64, "budget")] * len(inputs))
        else:
            kwargs["trace"].extend(([3, row[0]], "eos") for row in inputs)
        return [f" invented {row[0]} " for row in inputs]

    def decode(inputs):
        return worker.generated(source_decoder, fake_torch, net, None, None, inputs, 64)[0]

    assert all(worker.generated_parity(decode, rows).values())
    assert calls == [8, 8, 4, 4, 4, 4] + [1] * 8
    forced, _ = worker.generated(source_decoder, fake_torch, net, None, None, rows[:4], 64, force=True)
    assert net.generation_config.eos_token_id == [8, 9]
    assert all(len(ids) == 64 and stop == "budget" for _, ids, stop in forced)

    def batch_sensitive(inputs):
        decoded = decode(inputs)
        if len(inputs) == 4:
            text, ids, stop = decoded[0]
            decoded[0] = text, (*ids, 1), stop
        return decoded

    failed = worker.generated_parity(batch_sensitive, rows)
    assert failed["generated_b4_repeat_parity"] and failed["generated_b8_singleton_parity"]
    assert not failed["generated_b8_b4_parity"] and not failed["generated_b4_singleton_parity"]
    assert worker.cache_admitted({"same_argmax": 2, "cases": 2, "mean_abs": .05, "max_abs": .12})
    assert not worker.cache_admitted({"same_argmax": 1, "cases": 2, "mean_abs": .05, "max_abs": .12})
    assert worker.forecast({"b8": [.8, 1.], "b4": [.4, .5]}, 10.,
                           {"projection_slack": 1.3, "closeout_seconds": 60}) == 10 + 1.3 * (244 + 1) + 60


def check_exact_native_repeats(wire, groups):
    calls = []

    def decode(rows):
        ids = [row[0] - 1 for row in rows]
        calls.append(ids)
        return [(f"invented-{i}", (3,), "eos") for i in ids], .25

    predictions, times = worker.evaluate_wire(wire, groups, decode, lambda: None)
    assert len(times) == 244 and times == [.25] * 244 and len(calls) == 246
    assert calls[:2] == [groups[0]] * 2 and calls[-2:] == [groups[-1]] * 2
    assert calls[2:-2] == groups[1:-1]
    assert predictions == [{"ordinal": i, "completion": f"invented-{i}", "stop": "eos", "generated_tokens": 1}
                           for i in range(1948)]
    for bad in (2, 246):
        calls.clear()

        def drifting(rows):
            marks, elapsed = decode(rows)
            if len(calls) == bad:
                text, ids, _ = marks[0]
                marks[0] = text, ids, "budget"
            return marks, elapsed

        reject(lambda: worker.evaluate_wire(wire, groups, drifting, lambda: None), "exact repeated")
        assert len(calls) == bad


if __name__ == "__main__":
    cfg = worker.e314.plan()
    assert len(worker.e314.assignments(cfg)) == len(worker.e314.pins(cfg)) == 7
    check_generated_parity()
    check_exact_native_repeats(*check_custody_and_schedule())
    print("Generated ROPES blind wire, E314 pins, B4/B8/singleton parity and exact native repeats fixture passed")
