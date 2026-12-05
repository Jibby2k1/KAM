#!/usr/bin/env python3
"""Generated exact native B1 coverage for the Texas block-16 partition."""

from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import torch

from fixture_transport_corners import Decoder, Later, MENU, Model, PREFIX, ROWS, Reader, assert_raises
from fixture_propagation_worker import verify_roster
import run_propagation as previous
from run_partition import PartitionTransport, run_case, same_report
from transport_corners import SITES


class BridgeLater(Later):
    def forward(self, hidden):
        result, tail = super().forward(hidden)
        result[0, -2, 0] = hidden[0, 2, 0] + hidden[0, 4, 0]
        return result, tail


class BridgeDecoder(Decoder):
    def __init__(self):
        super().__init__()
        self.block16 = BridgeLater()

    def forward(self, **inputs):
        result = super().forward(**inputs)
        result.last_hidden_state[0, -1, 0] += self.seen[0, -2, 0]
        return result


def verify_exact_hybrids(native):
    model = Model(native.VOCABULARY)
    model.model = BridgeDecoder()
    model.eval().requires_grad_(False)
    reader = Reader(model, native)
    host_words = [128000, 17, 1, 9, 2, 9, 20, 9, 20, 9, 3, 4, 6, *PREFIX]
    donor_words = host_words.copy()
    donor_words[2] = 3
    sites = {"answer_prefix_colon": len(host_words)-1, "last_menu_token": MENU}
    transport = PartitionTransport(model.model.block8, model.model.block16, ROWS, sites, 4)
    host = transport.stock(reader, host_words)
    donor = transport.stock(reader, donor_words)
    early = transport.early(reader, host, donor, (0,))
    scores, geometry, zero = transport.cross_partition(reader, host, early)
    assert {corner: float(words[32]) for corner, words in scores.items()} == {
        "00": 36., "10": 50., "01": 38., "11": 52.}
    assert reader.calls == 6 and geometry["prompt"]["row_count"] == MENU+1 and geometry["bridge"]["row_count"] == 6
    assert zero == dict(prompt=False, bridge=False)
    sites["last_menu_token"] -= 1
    assert_raises(lambda: PartitionTransport(model.model.block8, model.model.block16, ROWS, sites, 4), "six assistant")
    assert not same_report({"choice_logits": [0.0]}, {"choice_logits": [-0.0]})


def verify_complete_roster(native):
    case = verify_roster()
    model = Model(native.VOCABULARY).eval().requires_grad_(False)
    modules = {8: model.model.block8, 16: model.model.block16}
    old_reader = previous.NativeReader(model, native, device="cpu", mixed_precision=nullcontext,
                                       max_calls=1160, max_heads=2)
    old, _ = previous.run_case(case, old_reader, modules, hidden=4, support=True)
    reader = previous.NativeReader(model, native, device="cpu", mixed_precision=nullcontext,
                                   max_calls=656, max_heads=2)
    row, counts = run_case(case, old, reader, modules, hidden=4, support=True)
    expected = {"stock_copy": 36, "early_trajectory": 144, "partition_reads": 432, "prior_stock_equal": 36,
                "prior_early_equal": 144, "prior_complement_equal": 144, "support_plain_stock": 2,
                "support_early_self": 2, "support_late_self": 4, "support_head": 2,
                "zero_prompt_checks": 72, "zero_bridge_checks": 144}
    assert counts == expected
    assert len(row["stock"]) == len(row["edges"]) == 36
    assert len({entry["id"] for entry in row["edges"]}) == 36
    assert reader.calls == row["forward_count"] == 656 and reader.heads == 2
    bad = deepcopy(old)
    bad["stock"][0]["score"]["top1_token_id"] += 1
    reader = previous.NativeReader(model, native, device="cpu", mixed_precision=nullcontext,
                                   max_calls=656, max_heads=2)
    assert_raises(lambda: run_case(case, bad, reader, modules, hidden=4, support=True), "previous stock")
    bad = deepcopy(old)
    target = next(item for item in bad["edges"] if item["id"] == row["edges"][0]["id"])
    target["hosts"]["left"]["target"]["sites"][SITES[0]]["corners"]["01"]["top1_token_id"] += 1
    reader = previous.NativeReader(model, native, device="cpu", mixed_precision=nullcontext,
                                   max_calls=656, max_heads=2)
    assert_raises(lambda: run_case(case, bad, reader, modules, hidden=4, support=True), "colon-restored anchors")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    torch.set_num_threads(1)
    native = previous.load_native(parser.parse_args().native)
    verify_exact_hybrids(native)
    verify_complete_roster(native)
    print("Generated partition words, endpoint guards, zero collapse and complete native B1 budget passed.")


if __name__ == "__main__":
    main()
