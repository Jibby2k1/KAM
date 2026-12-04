"""Generated CPU checks for the exact native two-cut transport contract."""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

import native_contract as native
import review_stock as old
from run_source_span import (ARTICLES, HOSTS, ORIGINAL_WIRE, PROTOCOL, RANGE_RECEIPT, RANGE_STUDY, WIDTH_BANDS,
                             admit_ranges, decode_ranges, extremes, native_case, publish)
from run_upstream_stock import answer_likelihood
from span_exchange import CUTS, SETS, SourcePositions, SpanExchange, same_words


class GeneratedAdapter(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.register_buffer("row", torch.linspace(0.01, 0.2, hidden, dtype=torch.bfloat16))

    def forward(self, x):
        return x * self.row + x.flip(-1)


class GeneratedBackbone(nn.Module):
    def __init__(self, adapter, hidden, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.adapter = adapter

    def forward(self, input_ids, **options):
        assert options["attention_mask"].all() and not options["use_cache"]
        vec = self.embed_tokens(input_ids)
        upstream = vec + vec.cumsum(dim=1) / 5
        middle = self.adapter(upstream)
        return SimpleNamespace(last_hidden_state=middle + middle.cumsum(dim=1) / 7, past_key_values=None)


class GeneratedModel(nn.Module):
    def __init__(self, adapter, hidden=8, vocab=64):
        super().__init__()
        self.model = GeneratedBackbone(adapter, hidden, vocab)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(vocab_size=vocab)


class GeneratedStack:
    def __init__(self, adapter):
        self.modules = [None, adapter]

    def reset(self):
        pass

    def context(self, mask, use_cache):
        assert mask.all() and not use_cache


def seals():
    wire = {"study": "kam-nq-upstream-development-capsule-v1", "pins": {
        "protocol_sha256": old.PROTOCOL_SHA256, "manifest_sha256": "1" * 64, "fixture_sha256": "2" * 64,
        "shards_sha256": "3" * 64, "tokenizer_sha256": native.TOKENIZER_SHA256,
        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256,
    }, "rows": []}
    capsule = {"study": RANGE_STUDY, "protocol_sha256": PROTOCOL, "wire_sha256": ORIGINAL_WIRE,
               "archive_manifest_sha256": "1" * 64, "archive_fixture_sha256": "2" * 64, "rows": []}
    for ordinal in range(ARTICLES):
        width = 2049 + ordinal if ordinal < 26 else 4100 + ordinal
        intact = native.HEADER + [10] * (width - len(native.HEADER) - len(native.SUFFIX)) + native.SUFFIX
        intact[7:12] = [8, 8, 4, 2, 7]
        intact[15:18] = [5, 6, 3]
        intact[31:34] = [1, 2, 3]
        intact[40:42] = [11, 12]
        removed, sham = intact.copy(), intact.copy()
        removed[7:10] = intact[31:34]
        removed[10:12] = intact[40:42]
        sham[15:18] = intact[31:34]
        sham[19:21] = intact[40:42]
        item = {"id": f"{ordinal:064x}", "prompt_width": width, "receiver": width - len(native.SUFFIX) - 1}
        wire["rows"].append({**item, "views": {"intact": intact, "removed": removed, "sham": sham}, "target": [9, 4]})
        capsule["rows"].append({**item, "edit_ranges": [
            {"removed": [7, 10], "sham": [15, 18], "donor": [31, 34]},
            {"removed": [10, 12], "sham": [19, 21], "donor": [40, 42]},
        ]})
    pin = sha256(native.canon(capsule)).hexdigest()
    receipt = {**{key: val for key, val in capsule.items() if key not in ("study", "rows")},
               "study": RANGE_RECEIPT, "range_capsule_sha256": pin, "articles": ARTICLES, "articles_by_width": WIDTH_BANDS,
               "span_pairs_total": 104, "witness_tokens_total": 260, "mean_witness_tokens": 5.,
               "development_only": True, "native_forward_run": False}
    return wire, capsule, receipt, pin


def fails(function, phrase):
    try:
        function()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError(f"fixture expected fail-closed guard: {phrase}")


def small_case(wire, entries, ordinal, width, target):
    row = dict(wire["rows"][ordinal], prompt_width=width, receiver=width-5, target=target)
    row["views"] = {name: [6] * 5 + values[5:width] for name, values in row["views"].items()}
    entry = dict(entries[ordinal], prompt_width=width, receiver=width-5)
    payload = {"study": RANGE_STUDY, "wire_sha256": ORIGINAL_WIRE, "rows": [entry]}
    result, _, _ = decode_ranges(payload, [row], {"wire_sha256": ORIGINAL_WIRE})
    return result[0]


@torch.inference_mode()
def run():
    torch.manual_seed(139)
    torch.set_num_threads(1)
    wire, capsule, receipt, pin = seals()
    admitted = admit_ranges(capsule, receipt, wire, pin)
    assert len(admitted) == ARTICLES and extremes(admitted) == (0, ARTICLES - 1)
    assert len(admitted[0].positions.witness) == len(admitted[0].positions.control) == 5
    fails(lambda: admit_ranges(capsule, dict(receipt, mean_witness_tokens=4.99), wire, pin), "audit totals")
    fails(lambda: admit_ranges(dict(capsule, rows=capsule["rows"][::-1]), receipt, wire, pin), "wire order")
    fails(lambda: SourcePositions((1, 2), (2, 3), 6), "overlap")
    fails(lambda: SourcePositions((1, 5), (3,), 5), "invalid")
    wire["rows"][0]["views"]["removed"][23] += 1
    fails(lambda: admit_ranges(capsule, receipt, wire, pin), "source/donor replay")
    wire["rows"][0]["views"]["removed"][23] -= 1
    capsule["rows"][0]["edit_ranges"][1]["donor"] = [33, 35]
    fails(lambda: admit_ranges(capsule, receipt, wire, pin), "intervals overlap")
    capsule["rows"][0]["edit_ranges"][1]["donor"] = [41, 43]
    fails(lambda: admit_ranges(capsule, receipt, wire, pin), "source/donor replay")
    capsule["rows"][0]["edit_ranges"][1]["donor"] = [40, 42]

    adapter = GeneratedAdapter(8).eval()
    model, stack = GeneratedModel(adapter).eval(), GeneratedStack(adapter)
    rows = [small_case(wire, capsule["rows"], 0, 52, [26]),
            small_case(wire, capsule["rows"], 51, 63, [26, 29, 63])]
    output = []
    for index, case in enumerate(rows):
        reference = {host: answer_likelihood(model, stack, case.row["views"][host], case.row["target"],
                                              nullcontext, device="cpu").summaries() for host in HOSTS}
        measured = native_case(model, stack, nullcontext, case, index, reference, canary=True, device="cpu", hidden=8)
        assert measured["stock"] == reference
        assert measured["cuts"]["embedding"]["removed"]["union"]["score"] == reference["sham"]
        assert measured["cuts"]["embedding"]["sham"]["union"]["score"] == reference["removed"]
        assert all(set(measured["cuts"][cut][host]) == set(SETS) for cut in CUTS for host in HOSTS)
        assert measured["cuts"]["embedding"]["removed"]["union"]["geometry"]["row_count"] == 10
        assert measured["cuts"]["post_block16"]["removed"]["union"]["score"] != reference["sham"]
        assert not model.model.embed_tokens._forward_hooks and not adapter._forward_hooks
        output.append(measured)

    first = rows[0]
    hook = SpanExchange(model.model.embed_tokens, adapter, first.positions, 8)
    with hook.installed(first.width):
        answer_likelihood(model, stack, first.row["views"]["removed"], first.row["target"], nullcontext, device="cpu")
    bank = hook.banks["post_block16"]
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        metadata = {key: pin for key in ("protocol_sha256", "wire_sha256", "stock_review_sha256",
                                        "range_capsule_sha256", "range_receipt_sha256")}
        metadata.update(seed=1, arm="top4-silu", age=256)
        publish(root / "canary", dict(metadata, phase="canary"), (0, 1), 2, None)
        assert {file.name for file in (root / "canary").iterdir()} == {"execution.safe.json"}
        scored = root / "scored"
        publish(scored, dict(metadata, phase="span"), range(2), 2, output)
        tape = scored / "span-scores.private.json"
        actual = json.loads((scored / "execution.safe.json").read_bytes())
        assert actual["score_tape_sha256"] == sha256(tape.read_bytes()).hexdigest()
        assert {"score", "geometry"} == set(json.loads(tape.read_bytes())["rows"][0]["cuts"]["embedding"]["sham"]["W"])
        fails(lambda: publish(scored, dict(metadata, phase="span"), range(2), 2, output), "already exist")

    def wrong_host():
        with hook.installed(first.width, cut="post_block16", group="W", host=bank, donor=bank):
            answer_likelihood(model, stack, first.row["views"]["sham"], first.row["target"], nullcontext, device="cpu")
    fails(wrong_host, "passive capture")
    assert not adapter._forward_hooks
    fails(lambda: native_case(model, stack, nullcontext, first, 0, {host: {} for host in HOSTS},
                              canary=False, device="cpu", hidden=8), "sealed original stock")
    print("Generated range lineage, mirror splices, future causality, exact embedding controls and sealed output passed.")


if __name__ == "__main__":
    os.umask(0o077)
    run()
