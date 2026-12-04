"""Measure one locked NQ development fit and capture native block-16 write rows."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.nn import functional as F

import native_contract as native
from up_exchange import SingleUpExchange, same_words

STUDY = "kam-nq-upstream-development-stock-v1"
CAPSULE = "kam-nq-upstream-development-capsule-v1"
WORLDS = ("intact", "removed", "sham")
AGES = (64, 256)
ARMS = native.ARMS
SITE_INDEX = 1
HIDDEN = 4096
MAX_LENGTH = 8192
ROWS = 56
SHA_FIELDS = {"protocol_sha256", "manifest_sha256", "fixture_sha256", "shards_sha256",
              "tokenizer_sha256", "tokenizer_config_sha256"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_ids(values, maximum=native.VOCAB_SIZE):
    return type(values) is list and all(type(x) is int and 0 <= x < maximum for x in values)


def admit_wire(payload, protocol_sha):
    require(type(payload) is dict and set(payload) == {"study", "pins", "rows"}
            and payload["study"] == CAPSULE, "the NQ wire schema differs")
    pins, rows = payload["pins"], payload["rows"]
    require(type(pins) is dict and set(pins) == SHA_FIELDS and pins["protocol_sha256"] == protocol_sha
            and pins["tokenizer_sha256"] == native.TOKENIZER_SHA256
            and pins["tokenizer_config_sha256"] == native.TOKENIZER_CONFIG_SHA256,
            "the owner source and native tokenizer commitments differ")
    require(type(rows) is list and 48 <= len(rows) <= ROWS, "the sealed source gate did not pass")
    previous, lower = "", 0
    for row in rows:
        require(set(row) == {"id", "prompt_width", "receiver", "views", "target"}
                and type(row["id"]) is str and native.HEX.fullmatch(row["id"]) and row["id"] > previous,
                "an opaque development identity is missing, duplicated or unordered")
        previous = row["id"]
        width, receiver, views, target = (row[k] for k in ("prompt_width", "receiver", "views", "target"))
        require(type(width) is int and 2048 < width <= 8128 and type(receiver) is int
                and len(native.HEADER) <= receiver < width - len(native.SUFFIX),
                "the question receiver or archived context width is out of scope")
        require(type(views) is dict and set(views) == set(WORLDS)
                and all(valid_ids(seq) and len(seq) == width and seq[:len(native.HEADER)] == native.HEADER
                        and seq[-len(native.SUFFIX):] == native.SUFFIX for seq in views.values()),
                "an archived prompt changed shape or template")
        require(valid_ids(target, maximum=128000) and 1 <= len(target) <= 32 and width + len(target) <= MAX_LENGTH,
                "the owner-verified answer continuation has unsupported words or length")
        intact, removed, sham = (views[k] for k in WORLDS)
        require(intact[receiver:] == removed[receiver:] == sham[receiver:] and intact != removed
                and intact != sham and removed != sham, "a stock world edits the question suffix or omits its intervention")
        lower += width <= 4096
    require(20 <= lower <= 28 and 20 <= len(rows) - lower <= 28, "a fixed source width band is incomplete")
    return rows


@dataclass(frozen=True)
class NativeLikelihood:
    words: torch.Tensor

    def summaries(self):
        scores = self.words.double()
        return {"mean": float(scores.mean()), "first": float(scores[0]), "summed": float(scores.sum())}


@torch.inference_mode()
def answer_likelihood(model, stack, prompt_ids, target_ids, mixed_precision, device="cuda"):
    width = len(prompt_ids)
    combined = torch.tensor([prompt_ids + target_ids[:-1]], dtype=torch.long, device=device)
    target = torch.tensor(target_ids, dtype=torch.long, device=device)
    mask = torch.ones_like(combined, dtype=torch.bool)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    stack.reset()
    stack.context(mask, False)
    try:
        with mixed_precision():
            result = model.model(input_ids=combined, attention_mask=mask, position_ids=positions,
                                 past_key_values=None, use_cache=False)
            hidden = result.last_hidden_state
            require(result.past_key_values is None and hidden.shape[:2] == combined.shape,
                    "the native backbone changed the registered unpadded sequence")
            logits = model.lm_head(hidden[0, width - 1:])
        require(logits.shape == (len(target_ids), model.config.vocab_size) and bool(torch.isfinite(logits).all()),
                "the native gold-answer rows are not finite or aligned")
        logp = F.log_softmax(logits.float(), dim=-1).gather(1, target[:, None]).squeeze(1)
        require(bool(torch.isfinite(logp).all()), "nonfinite target likelihood")
        return NativeLikelihood(logp.detach().clone())
    finally:
        stack.reset()


def observe_score(model, stack, mixed, row, world, *, edit=None, target=None):
    patch = SingleUpExchange(stack.modules[SITE_INDEX], row["receiver"])
    with patch.installed(**(edit or {})):
        likelihood = answer_likelihood(model, stack, row["views"][world], row["target"] if target is None else target, mixed)
    require(patch.calls == 1 and patch.last is not None, "the registered adapter did not produce one write")
    write = patch.last
    require(all(x.dtype == torch.bfloat16 and x.shape == (HIDDEN,) and bool(torch.isfinite(x).all())
                for x in (write.incoming, write.stock_up, write.issued_up, write.outgoing)),
            "native question row dtype or width differs")
    return likelihood, write


def same_writes(first, second):
    return all(same_words(getattr(first, field), getattr(second, field))
               for field in ("incoming", "stock_up", "issued_up", "outgoing"))


def canary_case(model, stack, mixed, row):
    prompt, target = row["views"]["intact"], row["target"]
    plain = answer_likelihood(model, stack, prompt, target, mixed)
    passive, stock = observe_score(model, stack, mixed, row, "intact")
    zero, zero_row = observe_score(model, stack, mixed, row, "intact",
                                  edit={"alpha": 0., "donor": None, "reference": stock})
    self_swap, self_row = observe_score(model, stack, mixed, row, "intact",
                                       edit={"alpha": .5, "donor": stock.stock_up, "reference": stock})
    detached = answer_likelihood(model, stack, prompt, target, mixed)
    require(all(same_words(plain.words, x.words) for x in (passive, zero, self_swap, detached))
            and same_writes(stock, zero_row) and same_writes(stock, self_row), "native passive/zero/self/detach replay differs")
    # With one target token, add just one future input word to each canary call.
    # The receiver and source are identical and neither canary outcome is retained.
    first = target if len(target) > 1 else target + [target[0]]
    alternative = [(1 if item == 0 else 0) for item in first[:-1]] + first[-1:]
    _, ordinary = observe_score(model, stack, mixed, row, "intact", target=first)
    _, future = observe_score(model, stack, mixed, row, "intact", target=alternative)
    require(same_writes(ordinary, future), "future answer words changed the pre-answer write")


def seal_fit(args, identity, indices, records, output):
    require(not os.path.lexists(output), "the fit destination already exists")
    working = Path(mkdtemp(prefix=f".partial-{args.phase}-{args.seed}-", dir=output.parent))
    linked = None
    if args.phase == "stock":
        rows = working / "native-rows.private.pt"
        torch.save(records, rows)
        with rows.open("rb") as stream:
            linked = file_digest(stream, "sha256").hexdigest()
    native.write_once(working / "execution.safe.json", {
        **identity, "articles": len(indices), "prediction_mode": "fixed_teacher_forced_gold",
        "native_score_rows_only": True, "four_matched_states": True,
        "edit_continuations_run": False, "native_row_capture_sha256": linked,
    })
    os.rename(working, output)
    with (output / "execution.safe.json").open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), output.name)


def run(args):
    from run_native_forward import approved_imports, native_precision, read_reference_fits

    native.owner_dir(args.stage)
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact registered RTX precision is required")
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    job = os.environ.get("SLURM_JOB_ID", "")
    require(native.JOB.fullmatch(job), "the native worker needs a registered scheduler job")
    rows = admit_wire(native.read_json(args.wire, args.wire_sha256, private=True), args.protocol_sha256)
    authority = native.fit_authority(args.fit_authority)
    relevant = lambda row: row["prompt_width"] + len(row["target"]) - 1
    low, high = min(range(len(rows)), key=lambda i: (relevant(rows[i]), i)), max(
        range(len(rows)), key=lambda i: (relevant(rows[i]), -i))
    require(low != high, "distinct shortest and longest native widths are required")
    indices = sorted((low, high)) if args.phase == "canary" else list(range(len(rows)))
    fits = read_reference_fits(args.work, authority, args.seed)
    registered = verify_registered_model(args.root, [x["identity"] for x in fits.fits.values()])
    require(registered == (native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]), "the native model lineage differs")
    banks, pins = admit_weights(args.work, fits, args.seed)
    identity = {"study": STUDY, "phase": args.phase, "seed": args.seed, "job_id": job,
                "protocol_sha256": args.protocol_sha256, "source_manifest_sha256": args.source_manifest_sha256,
                "wire_sha256": args.wire_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
                "fit_authority_sha256": native.FIT_AUTHORITY_SHA256, "native_precision": native.REFERENCE_PRECISION,
                "checkpoints_sha256": {arm: {str(age): pins[arm][str(age)] for age in AGES} for arm in ARMS},
                "canary_sha256": args.canary_sha256}
    if args.phase == "stock":
        previous = native.read_json(args.stage / f"canary-{args.seed}" / "execution.safe.json", args.canary_sha256, private=True)
        require(all(previous[key] == identity[key] for key in identity if key not in ("phase", "job_id", "canary_sha256"))
                and previous["phase"] == "canary" and previous["articles"] == 2
                and previous["native_row_capture_sha256"] is None and not previous["edit_continuations_run"],
                "the independent technical canary no longer matches the fixed fit")
    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and native.LAYERS[SITE_INDEX] == 15 and not model.training,
            "native adapter location or model mode differs")
    entries = []
    for arm in ARMS:
        stack = LiveTokenStack(model, args.seed, arm)
        stack.modules.eval()
        try:
            require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"], "initial native state differs")
            for age in AGES:
                state, state_fingerprint = banks[arm, age]
                stack.modules.load_state_dict(state, strict=True)
                require(fingerprint(stack.modules.state_dict()) == state_fingerprint, "native checkpoint words differ")
                for ordinal in indices:
                    row = rows[ordinal]
                    if args.phase == "canary":
                        canary_case(model, stack, mixed_precision, row)
                        for world in WORLDS[1:]:
                            observe_score(model, stack, mixed_precision, row, world)
                    else:
                        offset = ordinal % len(WORLDS)
                        cells = {}
                        for world in WORLDS[offset:] + WORLDS[:offset]:
                            scores, capture = observe_score(model, stack, mixed_precision, row, world)
                            shape, stride, offset, dtype, device = capture.full_layout
                            cells[world] = {**scores.summaries(), "incoming": capture.incoming.cpu(),
                                            "up": capture.stock_up.cpu(), "outgoing": capture.outgoing.cpu(),
                                            "layout": (list(shape), list(stride), offset, str(dtype), str(device))}
                        entries.append({"id": row["id"], "arm": arm, "age": age, "worlds": cells})
        finally:
            stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "native precision changed during the fit")
    seal_fit(args, identity, indices, entries, args.stage / f"{args.phase}-{args.seed}")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("stage", "root", "work", "protocol", "wire", "fit-authority"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    for key in ("protocol-sha256", "wire-sha256", "source-manifest-sha256"):
        cli.add_argument(f"--{key}", required=True)
    cli.add_argument("--phase", choices=("canary", "stock"), required=True)
    cli.add_argument("--seed", choices=native.SEEDS, type=int, required=True)
    cli.add_argument("--canary-sha256")
    args = cli.parse_args()
    require((args.phase == "canary") == (args.canary_sha256 is None), "stock run requires a separate pinned canary")
    run(args)


if __name__ == "__main__":
    main()
