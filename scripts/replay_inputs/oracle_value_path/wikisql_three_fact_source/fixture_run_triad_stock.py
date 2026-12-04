"""Check exact A/B/C projection and the blinded stock ABI on invented contexts."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import run_triad_stock as worker


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid native stock input was accepted")


def toy_model():
    output = torch.nn.Linear(4, 40, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        output.weight.copy_(torch.arange(160, dtype=torch.float32).reshape(40, 4).bfloat16() / 64)
    return SimpleNamespace(lm_head=output)


def case(number, width):
    # World and answer-order positions enter distinct numerical channels.
    return {"id": f"{number:064x}", "width": width,
            "worlds": [[([128000, number, world] + [12] * (width - 4) + [order]) for order in range(6)]
                       for world in range(4)]}


def check_native_words():
    model = toy_model()
    ab = model.lm_head.weight[32:34].detach().clone()
    projection = worker.abc_projection(model, ab)
    assert projection.shape == (3, 4)
    assert worker.same_words(projection, model.lm_head.weight[32:35])
    reject(lambda: worker.abc_projection(model, model.lm_head.weight[33:35]), "registered A/B rows")
    biased = SimpleNamespace(lm_head=torch.nn.Linear(4, 40, bias=True, dtype=torch.bfloat16))
    reject(lambda: worker.abc_projection(biased, biased.lm_head.weight[32:34]), "native language-model projection")

    in_context = False
    captured = []

    @contextmanager
    def native_context():
        nonlocal in_context
        assert not in_context
        in_context = True
        try:
            yield
        finally:
            in_context = False

    def infer(tokens, mask):
        assert in_context and tokens.size(0) == 6 and mask.dtype == torch.bool and mask.all()
        assert (tokens[:, 0] == 128000).all()
        inputs = torch.stack((tokens[:, 1], tokens[:, 2], tokens[:, -1], mask.sum(-1)), dim=-1).bfloat16()
        result = F.linear(inputs, projection).float()
        # Independently check the mocked full vocabulary projection.
        assert worker.same_words(result, model.lm_head(inputs)[:, 32:35].float())
        captured.append((int(tokens[0, 1]), int(tokens[0, 2]), tokens.size(1), tokens[:, -1].tolist()))
        return result

    small, large = case(1, 8), case(2, 12)
    assert worker.canary_cases([large, case(3, 10), small]) == [small, large]
    reject(lambda: worker.canary_cases([small, case(3, 8)]), "different registered widths")
    records = worker.score([small, large], infer, native_context, "cpu", repeat=True)
    assert captured == [(i, world, bound, list(range(6))) for i, bound in ((1, 8), (2, 12))
                        for world in range(4) for _ in range(2)]
    assert not in_context and len(records) == 2
    for original, record in zip([small, large], records, strict=True):
        assert set(record) == {"id", "width", "scores"}
        assert [record["id"], record["width"]] == [original["id"], original["width"]]
        assert len(record["scores"]) == 4
        assert all(len(orders) == 6 and all(len(values) == 3 for values in orders) for orders in record["scores"])
    return records


def failure_cases():
    item = case(11, 9)
    reject(lambda: worker.score([item], lambda *_: torch.zeros(6, 2), nullcontext, "cpu"), "finite A/B/C")
    reject(lambda: worker.score([item], lambda *_: torch.full((6, 3), torch.nan), nullcontext, "cpu"), "finite A/B/C")
    reject(lambda: worker.score([item | {"worlds": item["worlds"][:-1]}], lambda *_: torch.zeros(6, 3),
                                nullcontext, "cpu"), "wrong number of worlds")
    reject(lambda: worker.world_batch(item | {"width": 10}, 0, "cpu"), "six unpadded")

    calls = 0

    def signed_zero(*_):
        nonlocal calls
        calls += 1
        return torch.full((6, 3), 0. if calls == 1 else -0.)

    reject(lambda: worker.score([item], signed_zero, nullcontext, "cpu", repeat=True), "changed a native A/B/C score word")


def check_receipts(records):
    canary = worker.make_receipt(records, canary=True, seed=worker.SEEDS[0], job="500", pins={})
    assert canary["phase"] == "canary" and canary["canary_widths"] == [8, 12]
    assert canary["repeated_stock_words_exact"] and canary["repeated_score_word_count"] == 144
    assert "records" not in canary and all(row["id"] not in json.dumps(canary) for row in records)
    assert canary["owner_orientation_opened"] is False
    assert worker.record_name(worker.SEEDS[0], canary=True) == "triad-stock-canary-731201.safe.json"
    full = [{"id": f"{i:064x}", "width": records[0]["width"], "scores": records[0]["scores"]}
            for i in range(1, worker.source.CASES + 1)]
    receipt = worker.make_receipt(full, canary=False, seed=worker.SEEDS[1], job="501", pins={})
    assert receipt["records"] == full and receipt["phase"] == "stock_only" and receipt["array_index"] == 1
    assert "canary_widths" not in receipt and "repeated_stock_words_exact" not in receipt
    assert worker.record_name(worker.SEEDS[1], canary=False) == "triad-stock-731211.private.json"
    reject(lambda: worker.make_receipt(records, canary=False, seed=worker.SEEDS[1], job="501", pins={}),
           "all 48 frozen families")
    with TemporaryDirectory(prefix="invented-triad-stock-") as temporary:
        output = Path(temporary) / worker.record_name(worker.SEEDS[1], canary=False)
        pin = worker.source.reserve.write_private(output, receipt)
        restored = worker.source.reserve.read_pinned(output, pin)
        assert restored["records"] == full and restored["choice_token_ids"] == [32, 33, 34]


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        records = check_native_words()
        failure_cases()
        check_receipts(records)
    print("Verified generated exact A/B/C projection, anonymous stock scores, and two-width native word canary.")
