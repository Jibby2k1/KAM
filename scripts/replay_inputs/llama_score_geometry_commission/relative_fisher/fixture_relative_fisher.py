"""Generated fixture for the relative-dose worker and the complementary keyless pool."""
from copy import deepcopy
from types import ModuleType, SimpleNamespace
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

loader = ModuleType("kam_adapter_preservation")
loader.load_registered_model = None
loader.model_identity = None
sys.modules["kam_adapter_preservation"] = loader
transformers = ModuleType("transformers")
transformers.AutoTokenizer = None
sys.modules["transformers"] = transformers

from native_fisher_relative import (AttentionSite, PHYSICAL_ORDER, admit_complement, compare, relative_doses,
                                    summarize_relative)
from keyless_fisher_complement import FORMAT, build, encode_text_only, pin


def rejected(message, operation):
    try:
        operation()
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError("admitted an invalid generated case")


class GeneratedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=[SimpleNamespace(
            self_attn=SimpleNamespace(o_proj=SimpleNamespace(weight=torch.eye(4))))])
        rng = torch.Generator().manual_seed(409)
        self.k = torch.randn((1, 1, 256, 4), generator=rng).bfloat16()
        self.v = torch.randn((1, 1, 256, 4), generator=rng).bfloat16()
        self.suffix = torch.randn((4, 32), generator=rng)

    def forward(self, ids, use_cache=False, logits_to_keep=0):
        query = torch.tensor([8, 2, -1, 1], dtype=torch.bfloat16).repeat(1, 1, ids.shape[-1], 1)
        head = F.scaled_dot_product_attention(query, self.k, self.v, is_causal=True)
        self.last = head[0, 0, -1].double().clone()
        logits = head[0].float() @ self.suffix
        return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)


def make_unit(p):
    return np.array([np.sqrt(p[1] / p[0]), -np.sqrt(p[0] / p[1])])[:, None]


class Tokenizer:
    bos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


torch.set_num_threads(1)
p = np.array([.999, .001])
(half, full), peak = relative_doses(p, make_unit(p))
assert 0 < half == full / 2 < full < 1 / 16
np.testing.assert_allclose(full * peak, .5)
np.testing.assert_allclose(half * peak, .25)
p = np.array([.5, .5])
(half, full), _ = relative_doses(p, make_unit(p))
assert half == 1 / 16 and full == 1 / 8

model = GeneratedModel()
ids = torch.arange(256)[None]
site = AttentionSite(model, 0)
with torch.inference_mode():
    represented = []
    site.forward(ids, delta=np.full(4, .000001), represented=represented)
    assert np.array_equal(represented[0][1], model.last.numpy())
    assert np.array_equal(*represented[0])
    site.forward(ids, delta=np.full(4, .0625), represented=represented)
    assert np.array_equal(represented[1][1], model.last.numpy())
    assert not np.array_equal(*represented[1])
    actual = compare(model, ids, 0, 3)
assert actual["dose"]["half"] == actual["dose"]["full"] / 2
assert actual["stock_and_prefix_exact"]
assert actual["radial_lift_terminal_linf"] == 0
assert any(not np.asarray(actual["physical_resolution"][i]["head_same_across_doses"]).all()
           for i in range(len(PHYSICAL_ORDER)))

copies = [deepcopy(actual) for _ in range(12)]
for i, row in enumerate(copies):
    row["physical"]["full"][1]["fisher"] += .5 + i
summary = summarize_relative(copies)
assert summary["distinct_score_dose_views"] == len(copies)
assert summary["dose"]["half"]["rms"]["min"] == actual["dose"]["half"]
interaction = summary["contrasts"]["non_affine_minus_affine"]["full_minus_half_interaction"]
assert interaction["paired_interval"][0] < interaction["mean"] < interaction["paired_interval"][1]
assert "source_id" not in json.dumps(summary)

records = [{"id":f"secret-{i:03d}", "question":f"Which clue {i:03d}?",
            "paragraphs": [{"title": "shared", "paragraph_text": "word " * 70,
                            "is_supporting": True}],
            "answer": f"fake-target-{i:03d}"} for i in range(96)]
qualification = json.dumps({"qualified":True}).encode()
role = json.dumps({"rows":records[::-1]}).encode()
ordered = sorted(records, key=lambda row: pin(("fisher-held-v1:" + row["id"]).encode()))
tokenizer = Tokenizer()
envelope = {"format": FORMAT, "parent_qualification_sha256": pin(qualification),
            "parent_role_sha256": pin(role)}
prior = json.dumps({**envelope, "rows": [encode_text_only(tokenizer, row) for row in ordered[:48]]}).encode()
wire, receipt = build(tokenizer, qualification, role, prior, pin(prior))
token_bank = json.loads(wire)["rows"]
expected = [encode_text_only(tokenizer, row) for row in ordered[48:]]
assert token_bank == expected
assert set(json.loads(wire)) == set(envelope) | {"rows"}
assert "fake-target" not in str(wire) and "secret-" not in str(wire)
assert "rows" in receipt and receipt["rows"] == 48 and not receipt["uses_outcome_labels"]
assert receipt["keyless_sha256"] == pin(wire)
assert admit_complement(wire, receipt, pin(wire), 256) == token_bank
bad_receipt = {**receipt, "hash_range": {"start": 0, "stop_exclusive": 48, "source_size": 96}}
rejected("complementary seal", lambda: admit_complement(wire, bad_receipt, pin(wire), 256))
rejected("registered source commitment", lambda: build(tokenizer, qualification, role, prior, "0" * 64))
wrong = json.dumps({**envelope, "rows": token_bank}).encode()
rejected("do not replay", lambda: build(tokenizer, qualification, role, wrong, pin(wrong)))
print("Verified cap-active and ceiling-active doses, actual BF16 writes and equality counts, pooled paired intervals, complementary hash slices, source replay, and label-free outputs.")
