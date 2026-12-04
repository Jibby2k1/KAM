"""Check the frozen half schedule and four sealed pages on generated BF16 tensors."""

from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch


ORACLE = Path(__file__).resolve().parent.parent
sys.path.extend(str(ORACLE / name) for name in ("wikisql_held_band_confirmation", "wikisql_half_band_development"))

# Reuse the generated-only BF16 stub and the exact native word checker.
from fixture_held_band import DummyDispatch, HEADS, build_cases, generate_inference, raw_margins, reject
from fixture_held_band import same_words, write_json

import held_half as worker


def check_replay():
    cases, calls = build_cases(), []
    hook = worker.half.attention_type(DummyDispatch, head_layout=HEADS)(None)
    infer = generate_inference(cases, hook, calls)
    clean, stock = worker.held.clean_reference(cases, infer, raw_margins, nullcontext, "cpu")
    pages = worker.replay(cases, clean, stock, infer, hook, raw_margins, same_words, "cpu", same_value_cases=1)
    assert [arm for _, arm in calls[:6]] == [None] * 6
    assert [arm for _, arm in calls[6:15]] == [worker.STOCK, worker.half.SELF] * 3 + [worker.STOCK] * 3
    reference_arms = worker.PHASES["all_layer"][1] + worker.PHASES["parent_band"][1]
    assert [arm for _, arm in calls[15:51]] == list(reference_arms) * 6
    assert [arm for _, arm in calls[51:]] == list(worker.HALF_ARMS) * 6
    assert Counter(width for width, _ in calls) == {7: 39, 9: 36}

    for phase, rows in pages.items():
        names = worker.PHASES[phase][1]
        for case, row in zip(cases, rows, strict=True):
            assert set(row) == {"id", "width", "worlds"} and (row["id"], row["width"]) == (case["id"], case["width"])
            assert len(row["worlds"]) == 3
            for world in row["worlds"]:
                assert set(world) == {"margins", "audit"} and tuple(world["margins"]) == tuple(world["audit"]) == names
                for arm in names:
                    audit = world["audit"][arm]
                    assert len(audit) == 32
                    if phase == "nominated_half":
                        assert_half_geometry(arm, audit)
    for row, reference in zip(pages["stock"], stock, strict=True):
        assert [world["margins"][worker.STOCK] for world in row["worlds"]] == reference["worlds"]

    def shifted(target):
        def infer_with_same_margin(tokens, mask):
            logits = infer(tokens, mask)
            if hook.arm == target:
                changed = logits + 2.
                assert raw_margins(changed) == raw_margins(logits)
                return changed
            return logits
        return infer_with_same_margin

    for target, path in ((worker.STOCK, [worker.STOCK]), (worker.half.SELF, [worker.STOCK, worker.half.SELF])):
        begin = len(calls)
        reject(lambda: worker.replay(cases, clean, stock, shifted(target), hook, raw_margins, same_words,
                                     "cpu", same_value_cases=1), "terminal A/B words")
        assert calls[begin:] == [(7, arm) for arm in path]
    return pages


def assert_half_geometry(arm, audit):
    inside, outside = {
        "9-12.cut_band": ("cut", "native"),
        "9-12.rotated_band_cut": ("rotate_removal", "native"),
        "9-12.retain_band": ("native", "cut"),
        "9-12.rotated_band_add_back": ("rotate_add_back", "cut"),
    }[arm]
    assert [item["action"] for item in audit] == [outside] * 8 + [inside] * 4 + [outside] * 20
    assert all(item.get("unregistered_receiver_words_exact") is True for item in audit
               if item["action"] != "native")


def check_atomic(pages):
    with TemporaryDirectory(prefix="kam-held-half-generated-") as directory, patch.object(worker.held, "HELD_CASES", 2):
        stage = Path(directory)
        common = {"seed": worker.SEEDS[0], "paired_components": 2,
                  "parent_band": worker.PARENT_BAND, "nominee": worker.NOMINEE}

        def fail_final(path, payload):
            if payload["phase"] == "nominated_half":
                raise ValueError("invented late write failure")
            write_json(path, payload)

        reject(lambda: worker.seal_pages(stage, common, pages, fail_final), "invented late write")
        assert not list(stage.iterdir())
        incomplete = pages | {"nominated_half": pages["nominated_half"][:1]}
        reject(lambda: worker.seal_pages(stage, common, incomplete, write_json), "complete held roster")
        assert not list(stage.iterdir())

        worker.seal_pages(stage, common, pages, write_json)
        target = worker.output_path(stage, common["seed"], False)
        assert set(path.name for path in target.iterdir()) == {name for name, _ in worker.PHASES.values()}
        previous = None
        for phase, (name, _) in worker.PHASES.items():
            path = target / name
            raw = path.read_bytes()
            page = json.loads(raw)
            assert page["study"] == worker.STUDY and page["phase"] == phase
            assert page["parent_band"] == [9, 16] and page["nominee"] == [9, 12]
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
    print("Generated eleven-arm BF16 replay, native and same-value failure stops, and four sealed pages passed")
