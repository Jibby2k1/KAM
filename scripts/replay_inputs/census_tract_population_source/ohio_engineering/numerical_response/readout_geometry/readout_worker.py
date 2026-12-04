"""Blind native reader for the crossed Ohio prompt-by-vocabulary diagnostic."""

from argparse import ArgumentParser
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from readout_binding import (
    FAMILIES, INVENTORIES, JOB, OLD_PROTOCOL, PAIR_SLOTS, PROMPTS, SAFE_NAME, TAPE_NAME,
    TAPE_STUDY, VIEWS, VOCABULARY, WIDTH, WORKER_STUDY, load_response, metadata, old_grade, require, validate_stage,
)


@dataclass(frozen=True, repr=False)
class Observation:
    logits: torch.Tensor
    last: torch.Tensor
    old_index: torch.Tensor


def observe(model, words, shared_index, native, *, device, mixed_precision, width=WIDTH):
    """Read full native logits with the exact old helper, observing two hidden rows."""
    require(type(shared_index) is int and 0 <= shared_index < len(words), "bad original last position")
    capture = []

    def hook(_module, _args, output):
        hidden = output.last_hidden_state
        require(len(capture) == 0 and hidden.shape == (1, len(words), width)
                and hidden.dtype == torch.bfloat16, "unexpected native hidden words or duplicate capture")
        capture.append(hidden[0, [len(words) - 1, shared_index]].clone())

    handle = model.model.register_forward_hook(hook)
    try:
        raw = native.checked_logits(native.b1_last_logits(model, words, device=device, mixed_precision=mixed_precision))
    finally:
        handle.remove()
    require(len(capture) == 1, "missing native decoder-state capture")
    return Observation(raw, capture[0][0], capture[0][1])


@dataclass(frozen=True, repr=False)
class ContrastRows:
    rows: dict = field(repr=False)
    norms: dict = field(repr=False)


@torch.no_grad()
def contrast_rows(head_weight, *, width=WIDTH):
    require(head_weight.dtype == torch.bfloat16 and head_weight.shape == (VOCABULARY, width),
            "exact native BF16 LM-head rows required")
    rows, norms = {}, {}
    for inventory, tokens in INVENTORIES.items():
        lifted = head_weight[list(tokens)].to(device="cpu", dtype=torch.float64)
        delta = torch.stack([lifted[a] - lifted[b] for a, b in PAIR_SLOTS])
        radius = torch.linalg.vector_norm(delta, dim=1)
        require(bool(torch.isfinite(delta).all() and (radius > 0).all()), "unresolved native option contrast row")
        rows[inventory], norms[inventory] = delta, radius
    return ContrastRows(rows, norms)


def summarize_logits(observed, response, native):
    scores = observed.logits
    cells = {name: response.letter_read(scores, ids, native) for name, ids in INVENTORIES.items()}
    tops = {cell["top1_token_id"] for cell in cells.values()}
    require(len(tops) == 1, "inventories disagree on the full-vocabulary argmax")
    normalizer = float(torch.logsumexp(scores.to(torch.float64), dim=0))
    require(math.isfinite(normalizer), "full-vocabulary normalizer is not finite")
    return {"top1_token_id": tops.pop(), "full_logsumexp": normalizer,
            "logits": {name: cell["choice_logits"] for name, cell in cells.items()}}


@torch.no_grad()
def summarize_geometry(empty, prefill, frozen, native):
    require(native.same_words(empty.last, empty.old_index), "empty-prompt endpoint index disagrees")
    h0, h1, common = (x.detach().to(device="cpu", dtype=torch.float64)
                      for x in (empty.last, prefill.last, prefill.old_index))
    diff = h1 - h0
    radius = float(torch.linalg.vector_norm(diff))
    same = native.same_words(empty.last, prefill.old_index)
    original_words = empty.last.contiguous().view(torch.int16)
    extended_words = prefill.old_index.contiguous().view(torch.int16)
    drift = common - h0
    parity = {"same_words": same, "n_changed_words": int((original_words != extended_words).sum()),
              "delta_l2": float(torch.linalg.vector_norm(drift)), "max_abs": float(drift.abs().max())}
    require(same == (parity["n_changed_words"] == 0), "common-position parity count disagrees")
    pairs = {}
    for inventory, weights in frozen.rows.items():
        contrast_norms = frozen.norms[inventory]
        initial, final, change = (weights @ x for x in (h0, h1, diff))
        pairs[inventory] = []
        for a, b, d, norm in zip(initial.tolist(), final.tolist(), change.tolist(), contrast_norms.tolist(), strict=True):
            cosine = d / (norm * radius) if radius else None
            scalars = (radius, a, b, d, norm) if cosine is None else (radius, a, b, d, norm, cosine)
            require(all(math.isfinite(x) for x in scalars) and abs((b-a)-d) <= 2e-11*max(1., abs(a), abs(b), abs(d)),
                    "ideal two-endpoint readout decomposition failed")
            require(cosine is None or abs(cosine) <= 1. + 1e-12, "projected displacement violates cosine bound")
            pairs[inventory].append({"empty": a, "prefill": b, "delta": d, "row_l2": norm,
                                     "cosine": None if cosine is None else min(1., max(-1., cosine))})
    return {"displacement_l2": radius, "common": parity, "pairs": pairs}


def score_rows(rows, read, frozen, response, native):
    widths = [len(row[response.ABC]) for row in rows]
    short = min(range(len(rows)), key=lambda i: (widths[i], i))
    long = max(range(len(rows)), key=lambda i: (widths[i], i))
    require(short != long, "two distinct blind extreme-width canary views required")
    canaries = {short, long}
    records = []
    for index, row in enumerate(rows):
        empty, prefill = row[response.ABC], row[response.PREFILL]
        require(prefill == empty + list(response.PREFILL_APPEND), "only the original two answer prefix words may append")
        before, after = read(empty, len(empty)-1), read(prefill, len(empty)-1)
        if index in canaries:
            for words, captured in ((empty, before), (prefill, after)):
                repeat = read(words, len(empty)-1)
                require(all(native.same_words(a, b) for a, b in ((captured.logits, repeat.logits),
                            (captured.last, repeat.last), (captured.old_index, repeat.old_index))),
                        "duplicate native geometry input changed registered score or hidden words")
        prompts = {name: summarize_logits(obs, response, native)
                   for name, obs in zip(PROMPTS, (before, after), strict=True)}
        records.append({"id": row["id"], "prompts": prompts,
                        "geometry": summarize_geometry(before, after, frozen, native)})
    return records, [widths[short], widths[long]]


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tokenizers import Tokenizer
    import readout_binding

    response = load_response(args.response_helper)
    stock = response.load_stock_helper(args.stock_helper)
    native = stock.load_native_helper(args.native_helper)
    validate_stage(stock, args.stage_manifest, args.stage_sha256, args.protocol, args.protocol_sha256, __file__)
    require(args.old_grade_sha256 == readout_binding.OLD_GRADE, "unmatched original Ohio outcome authority")
    old_grade(stock, args.old_grade, issuance_sha=args.issuance_sha256)
    old_request = SimpleNamespace(**vars(args))
    old_request.protocol, old_request.protocol_sha256 = args.old_protocol, OLD_PROTOCOL
    rows, available = response.admit(old_request, stock)
    require(available is True, "the exact old Ohio prefill must be complete")

    job = os.environ.get("SLURM_JOB_ID", "")
    require(JOB.fullmatch(job) and "SLURM_ARRAY_TASK_ID" not in os.environ, "single native Ohio GPU allocation required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION, "same registered B1 RTX runtime required")
    directory = native.admit_model(args.model_root)
    tokenizer_bytes = stock.pinned_bytes(directory / "tokenizer.json", native.TOKENIZER_PIN, max_bytes=16*1024**2)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    check_text = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nUse the supplied table."
                  "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer:")
    check_prefix = tokenizer.encode(check_text, add_special_tokens=False).ids
    require(tuple(check_prefix[-2:]) == response.PREFILL_APPEND
            and all(tokenizer.encode(letter, add_special_tokens=False).ids == [bare]
                    and tokenizer.encode(check_text+" "+letter, add_special_tokens=False).ids == check_prefix+[space]
                    for letter, bare, space in zip("ABC", INVENTORIES["bare"], INVENTORIES["space"], strict=True)),
            "registered exact bare and space-prefilled option labels changed")
    model = native.load_reader(directory)
    device_reader = lambda tokens, index: observe(
        model, tokens, index, native, device="cuda", mixed_precision=lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    frozen = contrast_rows(model.lm_head.weight)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records, widths = score_rows(rows, device_reader, frozen, response, native)
    require(len(records) == VIEWS and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "native runtime or frozen cohort changed before publication")
    header = metadata(args, stock, native, job, widths)
    require(header["families"] == FAMILIES, "registered county count changed")
    args.output_dir.mkdir(mode=0o700)
    tape_sha = native.write_once(args.output_dir / TAPE_NAME, header | {"study": TAPE_STUDY, "records": records})
    safe_sha = native.write_once(args.output_dir / SAFE_NAME, header | {"study": WORKER_STUDY, "score_tape_sha256": tape_sha})
    return safe_sha


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("wire", "issuance", "protocol", "stage-manifest", "stock-helper", "native-helper", "response-helper",
                 "old-protocol", "old-grade", "model-root", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("wire-sha256", "issuance-sha256", "protocol-sha256", "stage-sha256", "old-grade-sha256"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        pin = run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
        raise SystemExit(f"Ohio blind readout geometry stopped ({type(error).__name__}).") from None
    print(pin, SAFE_NAME)


if __name__ == "__main__":
    main()
