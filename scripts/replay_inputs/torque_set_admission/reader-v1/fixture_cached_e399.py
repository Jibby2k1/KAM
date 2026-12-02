"""Generated CPU checks of E399 state paths, packing, timing and cache custody."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import torch

from cached_e399 import columns, decode_batch, generated_rows, pack_b8, qualify_generated, time_forced_batch
from sets_e399 import ANSWER, BATCH, CAP, CLOSE, COMMA, EMPTY, OPEN, path_for

CPU = "cpu"
TEST_WIDTH = 128
PAD = 128001
FAKE_CODEBOOK = (EMPTY, OPEN, CLOSE, COMMA, *range(20100, 20100 + 256))
PLANS = ((), (1,), (2, 6), (1, 3, 30), (2, 32), tuple(range(1, 33)), (3, 7), (1, 128, 256))


@dataclass
class FakePast:
    keys: object
    valid: object
    bad_length: bool

    def get_seq_length(self):
        return self.keys.size(1) + int(self.bad_length)


class Stack:
    def __init__(self):
        self.modules = [SimpleNamespace(arm="dot", cache=None), SimpleNamespace(arm="kam", cache=None)]
        self.reset_count = 0
        self.context_count = 0

    def reset(self):
        for adapter in self.modules:
            adapter.cache = None
        self.reset_count += 1

    def context(self, mask, use_cache):
        if not use_cache:
            for adapter in self.modules:
                adapter.cache = None
        self.context_count += 1


class StubForward:
    def __init__(self, codebook=FAKE_CODEBOOK, *, fault=None):
        self.codebook = codebook
        self.index = torch.tensor(codebook, dtype=torch.long)
        self.fault = fault
        self.calls = []
        self.cached_prefills = 0

    def __call__(self, model, stack, tokens, mask, cached=None, use_cache=False):
        if cached is None and use_cache:
            self.cached_prefills += 1
        assert tuple(tokens.shape)[0] == BATCH and tuple(mask.shape)[0] == BATCH
        assert mask.dtype is torch.bool
        if cached is not None:
            assert use_cache and tokens.size(1) == 1 and torch.equal(mask[:, :-1], cached.valid)
            history = torch.cat((cached.keys, tokens), dim=1)
        else:
            history = tokens
        assert history.shape == mask.shape
        stack.context(mask, use_cache)
        self.calls.append((use_cache, tokens.size(1), mask.size(1)))
        logits = torch.empty(BATCH, 128256, dtype=torch.float32)
        candidate = torch.zeros(BATCH, 260, dtype=torch.float32)
        for i, tok in enumerate(history.tolist()):
            at = tok.index(ANSWER[0])
            assert tok[at+1] == ANSWER[1]
            prefix = [self.codebook.index(value) for value in tok[at+2:]]
            expected = path_for(PLANS[i])
            if tuple(prefix) == expected[:len(prefix)] and len(prefix) < len(expected):
                candidate[i, expected[len(prefix)]] = 12.
            if self.fault == "first" and not use_cache and not prefix and i == 0:
                candidate[i, 1] = 15.
            if self.fault == "later" and not use_cache and prefix == [1] and i == 1:
                candidate[i, 5] = 15.
            if self.fault == "nonfinite" and not prefix and i == 0:
                candidate[i, 0] = float("nan")
            if self.fault == "repeat-only-bits" and use_cache and self.cached_prefills == 2:
                candidate[i, -1] = -.01
        logits.index_copy_(1, self.index, candidate)
        carry = None
        if use_cache:
            storage = torch.empty(BATCH, 1, mask.size(1), 2)
            stack.modules[0].cache = (storage, storage)
            carry = FakePast(history, mask.detach().clone(), self.fault == "cache")
        return logits, carry


def stub_surface_tokens():
    # Compare direct list construction with emitted grammar text on the test codebook.
    decode = {EMPTY: " {}", OPEN: " {", CLOSE: "}", COMMA: ","}
    decode.update({token: f"{i:03d}" for i, token in enumerate(FAKE_CODEBOOK[4:], 1)})
    return decode


def compare_paths():
    stub = StubForward()
    stack = Stack()
    rows = generated_rows(TEST_WIDTH)
    states = decode_batch(torch, None, stack, stub, rows, TEST_WIDTH, PAD, FAKE_CODEBOOK, device=CPU)
    assert states["first_actions"] == [EMPTY]+[OPEN]*(BATCH-1)
    assert states["forwards"] == 64
    assert stub.calls[0] == (True, 128, 128)
    assert stub.calls[1:] == [(True, 1, step) for step in range(129, 128 + 64)]
    assert stack.reset_count == 2 and stack.modules[0].cache is None
    decode = stub_surface_tokens()
    for p, row in zip(PLANS, states["rows"], strict=True):
        assert row["positions"] == list(p)
        assert row["saturated"] is (len(p) == CAP)
        reference = " {" + ",".join(f"{value:03d}" for value in p) + "}"
        assert "".join(decode[x] for x in row["token_path"]) == reference

    reference = decode_batch(torch, None, stack, stub, rows, TEST_WIDTH, PAD, FAKE_CODEBOOK,
                             use_cache=False, device=CPU)
    assert states == reference
    assert stub.calls[-64:] == [(False, step, step) for step in range(128, 128 + 64)]
    assert stack.modules[0].cache is None

    # The last incomplete group still has fixed physical B8 and all output ordinals are real.
    partial = rows[:2]
    data, mask = pack_b8(torch, partial, TEST_WIDTH, PAD, CPU)
    assert data.shape == mask.shape == (BATCH, TEST_WIDTH)
    assert torch.equal(data[0], data[2]) and torch.equal(mask[0], mask[2])
    assert int(mask[1].sum()) == len(partial[1]["tokens"])
    result = decode_batch(torch, None, stack, stub, partial, TEST_WIDTH, PAD, FAKE_CODEBOOK, device=CPU)
    assert [row["ordinal"] for row in result["rows"]] == [0, 1]
    assert result["forwards"] == 3
    return states["forwards"]


def assert_invalid(fault, reason):
    stack = Stack()
    try:
        decode_batch(torch, None, stack, StubForward(fault=fault), generated_rows(TEST_WIDTH), TEST_WIDTH,
                     PAD, FAKE_CODEBOOK, device=CPU)
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("invalid scores or KV were admitted")
    assert stack.reset_count == 2 and stack.modules[0].cache is None


def main():
    torch.set_num_threads(1)
    canonical = columns(FAKE_CODEBOOK)
    assert canonical[:4] == (EMPTY, OPEN, CLOSE, COMMA)
    native_rounds = compare_paths()
    clock_stub = StubForward()
    timer = time_forced_batch(torch, None, Stack(), clock_stub, TEST_WIDTH, PAD, canonical, device=CPU)
    assert timer["physical_batch"] == BATCH and timer["forwards"] == 65 and timer["seconds"] > 0
    assert clock_stub.calls == [(True, 128, 128)] + [(True, 1, n) for n in range(129, 128 + 65)]
    assert_invalid("cache", "cache length")
    assert_invalid("nonfinite", "nonfinite legal score")

    qualification = qualify_generated(torch, None, Stack(), StubForward(), [TEST_WIDTH, 1024], PAD,
                                      canonical, device=CPU)
    assert qualification["passed"]
    assert {x["width"] for x in qualification["widths"]} == {128, 1024}
    for tested in qualification["widths"]:
        assert len(set(tested["generated_prompt_lengths"])) == BATCH
        assert tested["first_prefill_candidates_bitwise_equal"]
        assert all(trial["forwards"] == 65 for trial in tested["budget_calibration"])
    for fault, check in (("first", "first_action_exact"), ("later", "complete_path_exact"),
                         ("repeat-only-bits", "cached_repeat_exact")):
        result = qualify_generated(torch, None, Stack(), StubForward(fault=fault), [TEST_WIDTH], PAD,
                                   canonical, device=CPU)
        assert not result["passed"] and result["widths"][0][check] is False, (fault, result)
        if fault == "later":
            assert result["widths"][0]["first_action_exact"] is True

    receipt = {"generated_stub_cpu_only": True, "physical_batch": BATCH,
               "generated_exact_parity_widths": [128, 1024], "ordinary_max_decision_forwards": native_rounds,
               "forced_timing_forwards": 65, "partial_final_batch_verified": True,
               "literal_codebook_empty_open_comma_close": [EMPTY, OPEN, COMMA, CLOSE],
               "reject_first_action_later_action_and_cached_repeat_faults": True,
               "reject_nonfinite_legal_score_and_wrong_kv_width": True}
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
