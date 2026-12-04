"""Check the stock worker's capsule and exact teacher-forced index with invented IDs."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import native_contract as native
from run_upstream_stock import CAPSULE, answer_likelihood, admit_wire


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Expected a fixed-contract rejection")


def make_cases():
    protocol = "a" * 64
    pins = {"protocol_sha256": protocol, "manifest_sha256": "b" * 64, "fixture_sha256": "c" * 64,
            "shards_sha256": {"nq-fresh-00000.parquet": "d" * 64}, "tokenizer_sha256": native.TOKENIZER_SHA256,
            "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256}
    rows = []
    for index in range(48):
        width = 2100 if index < 24 else 4200
        intact = native.HEADER + [9] * (width - len(native.HEADER) - len(native.SUFFIX)) + native.SUFFIX
        removed, sham = intact.copy(), intact.copy()
        removed[10], sham[12] = 17, 17
        rows.append({"id": f"{index + 1:064x}", "prompt_width": width, "receiver": width - 7,
                     "views": {"intact": intact, "removed": removed, "sham": sham}, "target": [26, 51]})
    return {"study": CAPSULE, "pins": pins, "rows": rows}, protocol


def capsule_contract():
    good, pin = make_cases()
    assert len(admit_wire(good, pin)) == 48
    fewer = deepcopy(good)
    fewer["rows"].pop()
    rejects(lambda: admit_wire(fewer, pin))
    leaked = deepcopy(good)
    leaked["rows"][0]["question"] = "invented target"
    rejects(lambda: admit_wire(leaked, pin))
    duplicate = deepcopy(good)
    duplicate["rows"][0]["id"] = duplicate["rows"][1]["id"]
    rejects(lambda: admit_wire(duplicate, pin))
    suffix = deepcopy(good)
    item = suffix["rows"][0]
    item["views"]["removed"][item["receiver"]] = 7
    rejects(lambda: admit_wire(suffix, pin))


class InventedModel:
    config = SimpleNamespace(vocab_size=6)

    def model(self, *, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert input_ids.tolist() == [[1, 2, 3, 4]]
        assert attention_mask.tolist() == [[True] * 4] and position_ids.tolist() == [[0, 1, 2, 3]]
        assert past_key_values is None and not use_cache
        return SimpleNamespace(last_hidden_state=input_ids[:, :, None].float(), past_key_values=None)

    def lm_head(self, values):
        # Vocabulary scores are identifiable from each source row.
        return values * torch.arange(6).float()


class InventedStack:
    def __init__(self):
        self.open = False

    def context(self, mask, use_cache):
        assert not self.open and not use_cache and mask.shape == (1, 4)
        self.open = True

    def reset(self):
        self.open = False


def likelihood_alignment():
    stack = InventedStack()
    measured = answer_likelihood(InventedModel(), stack, [1, 2, 3], [4, 5], nullcontext, device="cpu")
    expected = torch.stack((F.log_softmax(torch.arange(6).float() * 3., dim=0)[4],
                            F.log_softmax(torch.arange(6).float() * 4., dim=0)[5]))
    torch.testing.assert_close(measured.words, expected, rtol=0., atol=0.)
    assert measured.summaries()["summed"] == float(expected.double().sum())
    assert not stack.open


if __name__ == "__main__":
    capsule_contract()
    likelihood_alignment()
    print("Invented sealed capsule and exact teacher-forced answer-row fixtures passed.")
