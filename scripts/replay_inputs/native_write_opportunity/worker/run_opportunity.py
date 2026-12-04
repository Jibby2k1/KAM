"""Observe native stock adapter writes and test local dose. Never score an answer."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn

import opportunity_contract as spec
from even_intervention import same_words
from native_write_observation import ObserveNativeWrite
from write_geometry import anchor_digest, common_target, full_cell, matched_cell, metric_summary, require_stock_anchor, withdrawal


@dataclass
class ReadoutGuard:
    attempts: int = 0

    def reject(self):
        self.attempts += 1
        raise RuntimeError("vocabulary readout is closed during native opportunity census")


class BlockedHead(nn.Module):
    def __init__(self, guard):
        super().__init__()
        self.guard = guard

    def __getattr__(self, name):
        if name in ("weight", "bias"):
            self.guard.reject()
        return super().__getattr__(name)

    def forward(self, *args, **kwargs):
        self.guard.reject()


@contextmanager
def close_readout(model):
    guard = ReadoutGuard()
    original = model.lm_head
    sentinel = BlockedHead(guard)
    model.lm_head = sentinel

    def block_outer(_module, _args):
        guard.reject()

    hook = model.register_forward_pre_hook(block_outer, prepend=True)
    try:
        yield guard
    finally:
        hook.remove()
        intact = model.lm_head is sentinel
        model.lm_head = original
        spec.require(intact, "vocabulary guard was removed before completion")


@torch.inference_mode()
def backbone_only(model, stack, ids, mask, mixed_precision):
    spec.require(ids.ndim == 2 and ids.shape == mask.shape and ids.shape[0] == 1
                 and ids.dtype == torch.long and mask.dtype == torch.bool and bool(mask.all()),
                 "native hidden-state call needs unpadded batch one")
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -ids.size(1):]
    stack.reset()
    stack.context(mask, False)
    try:
        with mixed_precision():
            result = model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 past_key_values=None, use_cache=False)
        hidden = result.last_hidden_state
        spec.require(result.past_key_values is None and hidden.shape == (1, ids.shape[1], model.config.hidden_size)
                     and hidden.dtype == torch.bfloat16 and bool(torch.isfinite(hidden).all()),
                     "native hidden-state geometry or uncached precision changed")
        return hidden
    finally:
        stack.reset()


def capture(model, stack, ids, mask, mixed_precision, observers):
    with ExitStack() as exits:
        for observer in observers:
            exits.enter_context(observer.installed())
        hidden = backbone_only(model, stack, ids, mask, mixed_precision)
    observed = tuple(observer.last for observer in observers)
    spec.require(len(observed) == len(spec.LAYERS) and all(observer.calls == 1 and observer.last is not None
                                                         for observer in observers),
                 "the native registered adapter observation did not complete once per site")
    # Keep each case's tensors only in the caller, outside captured hooks.
    for observer in observers:
        observer.last = None
    return hidden, observed


def verify_helpers():
    for name, expected in spec.HELPERS.items():
        found = find_spec(name)
        spec.require(found is not None and found.origin is not None, "an exact native helper could not be resolved")
        spec.old.signed(Path(found.origin), expected, bytes_out=False)


def run_pass(model, mixed_precision, arrays, width_canary, banks, fits, stack_type, fingerprint, seed, phase,
             first, targets, second):
    for arm in spec.ARMS:
        stack = stack_type(model, seed, arm)
        stack.modules.eval()
        observers = tuple(ObserveNativeWrite(module) for module in stack.modules)
        try:
            spec.require(fingerprint(stack.modules.state_dict()) == fits.fits[arm]["identity"]["initial_sha256"],
                         "fresh adapter initialization differs from archived native stack")
            for age in spec.AGES:
                weights, expected = banks[arm, age]
                stack.modules.load_state_dict(weights, strict=True)
                spec.require(fingerprint(stack.modules.state_dict()) == expected, "issued checkpoint words changed")
                state = spec.STATES.index((arm, age))
                for family_ordinal, family in enumerate(arrays):
                    for mirror, (ids, mask, view) in enumerate(family):
                        repeat_case = phase == 0 and family_ordinal in width_canary
                        if repeat_case:
                            plain = backbone_only(model, stack, ids, mask, mixed_precision)
                        hidden, tapes = capture(model, stack, ids, mask, mixed_precision, observers)
                        fingerprints = tuple(anchor_digest(tape) for tape in tapes)
                        if repeat_case:
                            repeated, repeated_tapes = capture(model, stack, ids, mask, mixed_precision, observers)
                            spec.require(same_words(plain, hidden) and same_words(hidden, repeated)
                                         and fingerprints == tuple(anchor_digest(tape) for tape in repeated_tapes),
                                         "width-extreme stock/capture words changed")
                            del hidden, repeated, repeated_tapes
                            detached = backbone_only(model, stack, ids, mask, mixed_precision)
                            spec.require(same_words(plain, detached), "width-extreme observer detach replay changed stock")
                            del plain, detached
                        else:
                            del hidden
                        for site, tape in enumerate(tapes):
                            require_stock_anchor(tape)
                            location = family_ordinal, site, state * 2 + mirror
                            if phase == 0:
                                basis = withdrawal(tape, view["evidence"], view["same_article"])
                                first[location] = full_cell(tape, basis), fingerprints[site]
                            else:
                                cell, expected_words = first[location]
                                spec.require(fingerprints[site] == expected_words, "stock anchor words changed across passes")
                                flags, target, native = targets[family_ordinal, site]
                                if flags[-1]:
                                    basis = withdrawal(tape, view["evidence"], view["same_article"])
                                    second[location] = matched_cell(tape, basis, cell, target, native)
                        del tape, tapes
                spec.require(fingerprint(stack.modules.state_dict()) == expected,
                             "native capture or projection changed checkpoint words")
        finally:
            stack.reset()
            stack.close()


def prepare_arrays(rows, device):
    return tuple(tuple((ids, torch.ones_like(ids, dtype=torch.bool), view)
                       for view in row["presentations"]
                       for ids in (torch.tensor([view["tokens"]], device=device, dtype=torch.long),))
                 for row in rows)


def compute(model, mixed_precision, rows, widths, banks, fits, stack_type, fingerprint, seed):
    arrays = prepare_arrays(rows, "cuda")
    width_canary = {ordinal // 2 for ordinal in spec.old.extreme_ordinals(widths)}
    first, second = {}, {}
    with close_readout(model) as guard:
        run_pass(model, mixed_precision, arrays, width_canary, banks, fits, stack_type, fingerprint, seed,
                 0, first, {}, second)
        targets = {(i, site): common_target([first[i, site, cell][0] for cell in range(spec.CELLS)])
                   for i in range(len(rows)) for site in range(len(spec.LAYERS))}
        run_pass(model, mixed_precision, arrays, width_canary, banks, fits, stack_type, fingerprint, seed,
                 1, first, targets, second)
    spec.require(guard.attempts == 0, "a vocabulary readout was attempted")
    return assemble(rows, first, targets, second)


def assemble(rows, first, targets, second):
    expected_sites = {(i, site) for i in range(len(rows)) for site in range(len(spec.LAYERS))}
    spec.require(set(targets) == expected_sites and set(first) == {
        (i, site, cell) for i, site in expected_sites for cell in range(spec.CELLS)
    } and set(second) == {
        (i, site, cell) for (i, site), target in targets.items() if target[0][-1] for cell in range(spec.CELLS)
    }, "incomplete two-pass cell membership")
    packed, metrics = [], []
    backgroundless = dict.fromkeys(map(str, spec.LAYERS), 0)
    for i, row in enumerate(rows):
        sites = []
        for site, layer in enumerate(spec.LAYERS):
            flags = targets[i, site][0]
            diagnostics = [second[i, site, cell] for cell in range(spec.CELLS)] if flags[-1] else []
            norm_pass = flags[-1] and all(cell[0] for cell in diagnostics)
            radial_pass = norm_pass and all(cell[1] for cell in diagnostics)
            sites.append([*flags, norm_pass, radial_pass])
            backgroundless[str(layer)] += sum(first[i, site, cell][0].backgroundless_heads for cell in range(spec.CELLS))
            if radial_pass:
                metrics.extend(cell[2] for cell in diagnostics)
        packed.append({"id": row["id"], "sites": sites, "nominated_site": spec.nominated_site(sites)})
    summary, _ = spec.summarize_bits(packed, [row["id"] for row in rows])
    return packed, summary, metric_summary(metrics), backgroundless


def run(args):
    from run_native_forward import approved_imports, native_precision, read_reference_fits

    spec.check_stage(args.stage, args.protocol, args.protocol_sha256, args.source_manifest_sha256,
                     (Path(__file__), Path(withdrawal.__code__.co_filename)))
    verify_helpers()
    approved_imports(args.stage)
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import admit_weights, verify_registered_model

    authority = spec.old.fit_authority(args.fit_authority)
    spec.require(torch.cuda.is_available() and native_precision() == spec.old.REFERENCE_PRECISION,
                 "native resource precision differs from the archive")
    job = os.environ.get("SLURM_JOB_ID", "")
    spec.require(spec.old.JOB.fullmatch(job) and (args.seed == spec.SEEDS[0] if args.canary else
                 os.environ.get("SLURM_ARRAY_TASK_ID") == str(spec.SEEDS.index(args.seed))),
                 "the native worker requires its registered canary or fit task")
    wire, widths = spec.wire_rows(args.wire, args.wire_sha256, args.protocol_sha256)
    lin = spec.lineage(wire, args.wire_sha256, args.protocol_sha256, args.source_manifest_sha256, authority, args.seed)
    canary_path = args.stage / f"opportunity-canary-{spec.SEEDS[0]}.safe.json"
    if not args.canary:
        canary = spec.old.read_json(canary_path, args.canary_sha256, private=True)
        canary_lineage = spec.lineage(wire, args.wire_sha256, args.protocol_sha256, args.source_manifest_sha256,
                                      authority, spec.SEEDS[0])
        spec.check_canary(canary, canary_lineage, widths)
    rows = wire["rows"]
    if args.canary:
        selected = sorted({i // 2 for i in spec.old.extreme_ordinals(widths)})
        rows = [rows[i] for i in selected]
        widths = tuple(len(view["tokens"]) for row in rows for view in row["presentations"])
    fits = read_reference_fits(args.work, authority, args.seed)
    runtime = verify_registered_model(args.root, [fit["identity"] for fit in fits.fits.values()])
    spec.require(runtime == (spec.old.MODEL, spec.old.REVISION, spec.old.REFERENCE_PRECISION["gpu"]), "wrong backbone")
    spec.old.signed(args.root / "model/tokenizer.json", spec.old.TOKENIZER_SHA256, bytes_out=False)
    spec.old.signed(args.root / "model/tokenizer_config.json", spec.old.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    banks, pins = admit_weights(args.work, fits, args.seed)
    spec.require(all(pins[arm][str(age)] == lin["checkpoint_sha256"][arm][str(age)] for arm, age in spec.STATES),
                 "native weights differ from the independently committed checkpoints")
    model, _ = load_registered_model(args.root)
    spec.require(tuple(layers_for(model)) == spec.LAYERS and not model.training, "registered residual sites or model mode differ")
    with torch.inference_mode():
        packed, summary, metrics, backgroundless = compute(model, mixed_precision, rows, widths, banks, fits,
                                                           LiveTokenStack, fingerprint, args.seed)
    spec.require(native_precision() == spec.old.REFERENCE_PRECISION, "native precision changed during census")
    if args.canary:
        safe = {"study": spec.WORKER, "phase": "canary", **lin, "job_id": job, "families": 2,
                "presentations": 4, "widths": list(widths), "guards": spec.GUARDS,
                "stock_passes": 2, "numerical_opportunities_exported": False}
        spec.old.write_once(canary_path, safe)
        return
    destination = args.stage / f"opportunity-{args.seed}"
    spec.require(not os.path.lexists(destination), "fit output already exists")
    temp = Path(mkdtemp(prefix=f".opportunity-{args.seed}-", dir=args.stage))
    tape = {"study": spec.TAPE, **lin, "job_id": job, "rows": packed}
    spec.old.write_once(temp / "families.private.json", tape)
    safe = {"study": spec.WORKER, "phase": "fit", **lin, "job_id": job, "array_index": spec.SEEDS.index(args.seed),
            "families": len(rows), "presentations": len(widths), "stock_passes": 2, "guards": spec.GUARDS,
            "canary_sha256": args.canary_sha256, "summary": summary, "dose": metrics,
            "heads_without_background": backgroundless, "tape_sha256": sha256(spec.old.canon(tape)).hexdigest()}
    spec.old.write_once(temp / "receipt.safe.json", safe)
    os.rename(temp, destination)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "work", "stage", "wire", "protocol", "fit-authority"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("wire-sha256", "protocol-sha256", "source-manifest-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--canary-sha256")
    parser.add_argument("--seed", choices=spec.SEEDS, required=True, type=int)
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args()
    spec.require(args.canary ^ (args.canary_sha256 is not None), "choose exactly canary or independently pinned full fit")
    run(args)


if __name__ == "__main__":
    main()
