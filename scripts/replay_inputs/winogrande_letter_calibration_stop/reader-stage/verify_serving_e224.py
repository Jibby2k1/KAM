"""Generated CPU B8 geometry and independent calibration-only token wire audit."""

from argparse import ArgumentParser
from collections import Counter
from itertools import islice
import os
from pathlib import Path
from types import SimpleNamespace

from common import bucket_for, checked, digest, require, write
from prepare_source import open_tokenizer
from reader import prepare_batch, scalar_geometry
from release_e224 import checked_role, design
from serve_e224 import authenticate_wire


def generated():
    import torch
    from reader import synthetic
    torch.set_num_threads(1)
    tested = 0
    for width in (64, 128):
        prompts = synthetic(8, width, 88125 + width)
        for row in prompts:
            row["keep"] = list(range(len(row["context"])))
        batch = prepare_batch(torch, prompts, width, 0, "cpu", [362, 426])
        require(scalar_geometry(torch, batch, prompts, width), "generated B8 absolute causal truth failed")
        for i, row in enumerate(prompts):
            n = len(row["context"])
            require(batch.valid[i].tolist() == [False] * (width - n) + [True] * n
                    and batch.local_keys[i].tolist() == batch.valid[i].tolist()
                    and batch.positions[i, -n:].tolist() == list(range(n))
                    and batch.target_positions[i].item() == width - 1, "generated padded full support differed")
            tested += 1
    return {"generated_only": True, "native_files_opened": 0, "independent_generated_B8_mask_rows": tested,
            "absolute_positions_and_query_validity_exact": True, "literal_full_mask_no_truncation": True}


def native_calibration(a):
    cfg, lock, _, qualification = design()
    request = SimpleNamespace(source=a.calibration / "role-source-receipt.json", role="calibration", source_pin=a.pin)
    rec = checked_role(request, cfg, lock, qualification)
    raw = checked(a.source_root / "calibration/reader-private/source.json", rec["qualified_blind_source_sha256"])
    path = a.calibration / "reader-private/wire.json"
    wire = checked(path, rec["reader_wire_sha256"])
    authenticate_wire(path, rec, cfg, lock)
    tokenizer = open_tokenizer(a.tokenizer, cfg)
    prompt = lock["prompt"]
    lengths, mirror_diff = Counter(), 0
    for i, row in enumerate(raw["records"]):
        a0, a1 = row["options"]
        pair = list(islice(wire["rows"], 2 * i, 2 * i + 2))
        verify_pair = []
        for j, ((left, right), v) in enumerate(zip(((a0, a1), (a1, a0)), pair, strict=True)):
            expected = "".join((prompt["front"], row["sentence"], prompt["choice_separator"],
                                left, prompt["choice_b_separator"], right, prompt["suffix"]))
            ids = v["context"]
            require(v["id"] == i and v["view"] == j and v["keep"] == list(range(len(ids)))
                    and tokenizer.decode(ids, skip_special_tokens=False) == expected
                    and tokenizer.encode(expected, add_special_tokens=False).ids == ids,
                    "native calibration reader prompt changed")
            verifier_tail = [(tokenizer.encode(expected + text, add_special_tokens=False).ids, lab)
                             for text, lab in zip(cfg["label_token_tail"], rec["label_ids"], strict=True)]
            require(all(z == ids + [lab] for z, lab in verifier_tail), "native completion boundary changed")
            verify_pair.append(ids)
            lengths[str(bucket_for(len(ids), cfg))] += 1
        mirror_diff += verify_pair[0] != verify_pair[1]
    require(lengths == rec["width_buckets"] and mirror_diff == rec["rows"], "both option orders fail complete verification")
    return {"study": lock["study"], "role": "calibration", "receipt_sha256": a.pin, "reader_only_bytes_touched": True,
            "reader_wire_sha256": digest(path), "exact_full_prompt_view_roundtrips": rec["presentations"],
            "distinct_forward_and_mirror_cases": mirror_diff, "width_buckets": dict(lengths),
            "scorer_or_held_files_opened": 0, "actual_model_outputs_opened_or_generated": 0}


def main(a):
    result = generated() if a.calibration is None else native_calibration(a)
    print("E224 independent serving audit", write(a.output, result, sync=True))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("calibration", "source-root", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=name == "output")
    p.add_argument("--pin")
    main(p.parse_args())
