"""Generated-only checks for singleton WikiSQL native stock scoring."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import run_stock as stock


def must_fail(action, part):
    try:
        action()
    except (ValueError, OSError) as error:
        assert part in str(error), str(error)
    else:
        raise AssertionError("a malformed invented input was admitted")


def generated_wire():
    rows = []
    for ordinal in range(stock.VIEWS):
        width_middle = 1 + ordinal % 8
        tokens = [*stock.USER_HEADER, 500 + ordinal, *([77] * (width_middle - 1)), *stock.ASSISTANT_SUFFIX]
        rows.append({"case_id": f"{1000 + ordinal // 12:064x}", "id": f"{ordinal:064x}", "input_ids": tokens})
    return {"study": stock.WIRE_STUDY, "protocol_sha256": stock.PROTOCOL_PIN, "shard_index": 1,
            "option_token_ids": [32, 33], "rows": rows}


def bad_views():
    wire = generated_wire()
    for bad, reason in (
        ({"answer": "B"}, "envelope"),
        ({"rows": wire["rows"][1:]}, "envelope"),
        ({"shard_index": True}, "envelope"),
        ({"owner_path": "irrelevant"}, "envelope"),
        ({"option_token_ids": [33, 32]}, "envelope"),
    ):
        must_fail(lambda: stock.validate_wire({**wire, **bad}, 1), reason)

    for bad, reason in (
        ({"id": wire["rows"][0]["id"]}, "strict view order"),
        ({"answer": 32}, "strict view order"),
        ({"input_ids": [128000, True, *wire["rows"][1]["input_ids"][2:]]}, "chat geometry"),
        ({"input_ids": [*stock.USER_HEADER, 128009, *stock.ASSISTANT_SUFFIX]}, "chat geometry"),
        ({"input_ids": [*stock.USER_HEADER, *([42] * (stock.MAX_CONTEXT - 10)), *stock.ASSISTANT_SUFFIX]},
         "context bound"),
        ({"case_id": wire["rows"][15]["case_id"]}, "rosters"),
    ):
        altered = deepcopy(wire)
        altered["rows"][1].update(bad)
        must_fail(lambda: stock.validate_wire(altered, 1), reason)

    # Exactly 8191 prompt words are allowed, leaving the one-token answer inside the 8192 cap.
    wire["rows"][1]["input_ids"] = [*stock.USER_HEADER, *([42] * 8181), *stock.ASSISTANT_SUFFIX]
    assert len(stock.validate_wire(wire, 1)[1]["input_ids"]) == 8191
    must_fail(lambda: json.loads('{"rows":[],"rows":[]}', object_pairs_hook=stock.unique_fields), "duplicate field")
    assert stock.scheduler_identity(1, {"SLURM_JOB_ID": "123", "SLURM_ARRAY_JOB_ID": "120",
                                        "SLURM_ARRAY_TASK_ID": "1"}) == ("123", "120")
    must_fail(lambda: stock.scheduler_identity(2, {"SLURM_JOB_ID": "123", "SLURM_ARRAY_JOB_ID": "120",
                                                   "SLURM_ARRAY_TASK_ID": "1"}), "Slurm array task")


class ToyModel:
    def __init__(self):
        self.calls = Counter()
        self.cache = None

    def model(self, *, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert not torch.is_grad_enabled()
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.dtype == torch.long
        assert attention_mask.dtype == torch.bool and bool(attention_mask.all())
        assert torch.equal(position_ids[0], torch.arange(input_ids.shape[1]))
        assert past_key_values is None and use_cache is False
        ordinal = int(input_ids[0, len(stock.USER_HEADER)]) - 500
        self.calls[ordinal] += 1
        hidden = torch.full((*input_ids.shape, 2), fill_value=-1, dtype=torch.bfloat16)
        hidden[0, -1] = torch.tensor([float(ordinal), float(input_ids.shape[1])])
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=self.cache)

    def lm_head(self, hidden):
        assert hidden.shape == (1, 2) and hidden.dtype == torch.bfloat16
        ordinal = int(hidden[0, 0])
        assert int(hidden[0, 1]) == 11 + ordinal % 8
        out = torch.full((1, stock.VOCABULARY), -2, dtype=hidden.dtype)
        out[0, stock.CHOICES[0]] = ordinal / 8
        out[0, stock.CHOICES[1]] = ordinal / 8 + (ordinal % 2)
        if ordinal % 3 == 0:
            out[0, 71] = out.max() + 1
        return out


def generated_scores():
    model = ToyModel()
    rows = stock.validate_wire(generated_wire(), 1)

    def native(tokens):
        return stock.b1_last_logits(model, tokens, device="cpu", mixed_precision=nullcontext)

    records, widths = stock.score_rows(rows, native)
    assert widths == [11, 18]
    assert model.calls == Counter({index: 1 + (index in (0, stock.VIEWS - 1)) for index in range(stock.VIEWS)})
    expected = [71, 33, 32]
    assert [entry["top1_token_id"] for entry in records[:3]] == expected
    assert [(entry["a_logit"], entry["b_logit"]) for entry in records[:3]] == [(0., 0.), (.125, 1.125), (.25, .25)]
    assert [entry["id"] for entry in records] == [original["id"] for original in rows]

    # The repeated canary compares the entire vocab and distinguishes signed zero even off A/B.
    repeated = torch.ones(stock.VOCABULARY, dtype=torch.float32)
    call = iter([0.0, -0.0])

    def unstable(tokens):
        repeated[80] = next(call)
        return repeated

    must_fail(lambda: stock.score_rows(rows, unstable), "FP32 score word")
    corrupt = torch.full((stock.VOCABULARY,), float("nan"), dtype=torch.float32)
    must_fail(lambda: stock.score_rows(rows, lambda _tokens: corrupt), "not finite")
    model.cache = object()
    must_fail(lambda: native(rows[0]["input_ids"]), "cache or BF16 dtype")
    return records, widths


def custody(records, widths):
    with TemporaryDirectory() as path:
        root = Path(path)
        protocol = root / "PROTOCOL.md"
        protocol.write_text("invented protocol")
        protocol_pin = sha256(protocol.read_bytes()).hexdigest()
        shard = root / "shard-1.json"
        with patch.object(stock, "PROTOCOL_PIN", protocol_pin):
            shard.write_text(json.dumps(generated_wire()))
            shard.chmod(0o600)
            shard_pin = sha256(shard.read_bytes()).hexdigest()
            args = SimpleNamespace(protocol=protocol, protocol_sha256=protocol_pin, shard_index=1, wire=shard,
                                   wire_sha256=shard_pin, output_dir=root / "out")
            assert len(stock.admit_wire(args)) == stock.VIEWS
            args.wire_sha256 = "0" * 64
            must_fail(lambda: stock.admit_wire(args), "digest changed")
            args.wire_sha256 = shard_pin
            shard.chmod(0o644)
            must_fail(lambda: stock.admit_wire(args), "mode 0600")
            shard.chmod(0o600)
            link = root / "alias.json"
            link.symlink_to(shard)
            must_fail(lambda: stock.signed(link, shard_pin, owner_private=True), "Too many levels")
            stock.publish(args.output_dir, args, "123", "120", stock.REFERENCE_PRECISION, records, widths)
            safe = json.loads((args.output_dir / stock.RECEIPT_NAME).read_bytes())
            tape = (args.output_dir / stock.TAPE_NAME).read_bytes()
            raw = json.loads(tape)
            assert raw["study"] == stock.TAPE_STUDY and safe["study"] == stock.RECEIPT_STUDY
            assert raw["records"] == records and safe["score_tape_sha256"] == sha256(tape).hexdigest()
            assert "records" not in safe and "score_tape_sha256" not in raw
            assert safe["canary_compared_words"] == 256512 and safe["job_id"] == "123" and not safe["owner_key_opened"]
            for artifact in args.output_dir.iterdir():
                assert stat.S_IMODE(artifact.stat().st_mode) == 0o600
            must_fail(lambda: stock.admit_wire(args), "unused result directory")


def model_manifest():
    with TemporaryDirectory() as path:
        root = Path(path)
        directory = root / "model"
        directory.mkdir()
        (root / "model-origin.txt").write_text(f"{stock.MODEL_ID}\n{stock.MODEL_REVISION}\n")
        weights = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
        names = ["config.json", "tokenizer.json", "model.safetensors.index.json", *weights]
        pins = {}
        for name in [*names, "tokenizer_config.json"]:
            (directory / name).write_text(name)
            pins[name] = sha256(name.encode()).hexdigest()
        manifest = root / "model-sha256.txt"
        manifest.write_text("".join(f"{pins[name]}  {name}\n" for name in names))
        with patch.multiple(stock, MODEL_RECEIPT=sha256(manifest.read_bytes()).hexdigest(),
                            TOKENIZER_PIN=pins["tokenizer.json"],
                            TOKENIZER_CONFIG_PIN=pins["tokenizer_config.json"]):
            assert stock.admit_model(root) == directory
            (directory / weights[-1]).write_text("wrong")
            must_fail(lambda: stock.admit_model(root), "digest changed")


def main():
    torch.set_num_threads(1)
    bad_views()
    records, widths = generated_scores()
    custody(records, widths)
    model_manifest()
    print("PASS invented 96-view custody, native B1 and BF16 geometry, exact duplicate full-vocab words, off-label and tied logits, and full model fingerprints")


if __name__ == "__main__":
    main()
