"""Replay same-position fact swaps before the first option on strict WikiSQL."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path

from donor_order import admit_residual
from native_intervene import HELD_PAIRS, SEEDS, raw_margins, read_json
from native_short_intervene import admit_gate, admit_reference, load_short_layout
from preoption_boundary import verify_preoption_row
from residual_patch import (
    CONTROL_NORM_RTOL, LAYERS, STRICT_LAYOUT_SHA256, adapter_map, admit_protected, control_patch,
    owner_directory, patch_audit, run_tapped, same_words, write_json,
)


PROTOCOL = "kam-wikisql-strict-preoption-patch-v1"
BOUNDARY_PROTOCOL = "kam-wikisql-preoption-boundary-v1"
RECIPIENTS = ("factual", "changed")
DONORS = (*RECIPIENTS, "sham")
LANES = {
    "flash_to_protected": ("flash", "protected"),
    "protected_to_protected": ("protected", "protected"),
    "flash_to_flash": ("flash", "flash"),
}


def load_positions(cases, wire, key, layout, layout_sha, boundary, tokenizer_path):
    from tokenizers import Tokenizer

    with tokenizer_path.open("rb") as handle:
        tokenizer_sha = file_digest(handle, "sha256").hexdigest()
    if (tokenizer_sha != layout["tokenizer_sha256"] or boundary.get("protocol") != BOUNDARY_PROTOCOL
            or boundary.get("layout_manifest_sha256") != layout_sha or boundary.get("tokenizer_sha256") != tokenizer_sha
            or boundary.get("paired_components") != HELD_PAIRS or boundary.get("mirrored_option_prefix_exact") is not True
            or boundary.get("cuda_model_scoring_performed") is not False):
        raise ValueError("the source tokenizer and CPU causal-boundary receipt must match the sealed layout")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prefix, future = [], []
    for case, row, labels in zip(cases, wire["rows"], key["rows"], strict=True):
        position = verify_preoption_row(row, labels, tokenizer)
        if case["id"] != row["id"] or not case["eligible"] or not 0 <= position < case["width"] - 1:
            raise ValueError("the 48 qualified cases require their exact pre-option positions")
        case["preoption"] = position
        prefix.append(position + 1)
        future.append(case["width"] - position - 1)
    if (boundary.get("causal_prefix_length_range") != [min(prefix), max(prefix)]
            or boundary.get("tokens_after_boundary_range") != [min(future), max(future)]):
        raise ValueError("native pre-option positions did not reproduce the published CPU ranges")
    return tokenizer_sha


def norm_geometry_direction(recipient, donor):
    """Equal displacement and result norm, perpendicular to the donor delta.

    Writing d=donor-recipient, preservation of the resulting norm at equal
    displacement requires recipient·control=recipient·d. On d-orthogonal
    vectors this depends only on the projection of recipient onto d-perp.
    """
    import torch

    base, target = recipient.flatten().double(), donor.flatten().double()
    delta = target - base
    length = float(delta.norm())
    if not length:
        return delta.reshape_as(recipient), True
    axis = delta / length
    dot = float(base @ delta)
    lateral = base - (base @ axis) * axis
    width = float(lateral.norm())
    threshold = 32 * torch.finfo(torch.float64).eps * max(1., float(base.norm()))
    if width <= threshold:
        if abs(dot) > threshold * length:
            return None, False
        normal = None
        coefficient = 0.
    else:
        normal = lateral / width
        coefficient = dot / width
        if abs(coefficient) > length * (1 + 32 * torch.finfo(torch.float64).eps):
            return None, False
        coefficient = max(-length, min(length, coefficient))

    def reject(candidate):
        candidate = candidate - (candidate @ axis) * axis
        return candidate if normal is None else candidate - (candidate @ normal) * normal

    # Rotate coordinate pairs before projecting so the usual control remains
    # distributed. A deterministic coordinate handles degenerate rotations.
    rotated = (torch.stack((-axis[1::2], axis[::2]), dim=1).flatten()
               if axis.numel() % 2 == 0 else axis.roll(1))
    shift = reject(rotated)
    shift_size = float(shift.norm())
    if shift_size <= 1e-12:
        occupied = axis.square() if normal is None else axis.square() + normal.square()
        unit = torch.zeros_like(axis)
        unit[int(torch.argmin(occupied))] = 1.
        shift = reject(unit)
        shift_size = float(shift.norm())
    if shift_size <= 1e-12:
        return None, False
    remainder = max(0., (length - coefficient) * (length + coefficient))**.5
    direction = (shift / shift_size) * remainder
    if normal is not None:
        direction = direction + coefficient * normal
    return direction.reshape_as(recipient), True


def cast_matched_direction(recipient, donor, direction):
    """Preserve the direction and fit the represented displacement after cast."""
    base = recipient.double()
    target = float((donor.double() - base).norm())
    if not target:
        return recipient

    def issue(scale):
        values = (base + scale * direction).to(recipient.dtype)
        size = float((values.double() - base).norm())
        return values, size

    best, best_size = issue(1.)
    best_error = abs(best_size - target)
    if best_error <= target * CONTROL_NORM_RTOL:
        return best
    low, high = 0., 2.
    for _ in range(12):
        _, size = issue(high)
        if size >= target:
            break
        high *= 2.
    for _ in range(22):
        scale = (low + high) / 2
        candidate, size = issue(scale)
        error = abs(size - target)
        if error < best_error:
            best, best_error = candidate, error
        if size < target:
            low = scale
        else:
            high = scale
    return best


def sham_patch(recipient, donor):
    import torch

    patches, feasible = [], []
    for left, right in zip(recipient, donor, strict=True):
        direction, compatible = norm_geometry_direction(left, right)
        proposal = (cast_matched_direction(left, right, direction) if compatible
                    else control_patch(left[None], right[None])[0])
        patches.append(proposal)
        feasible.append(compatible)
    return torch.stack(patches), feasible


def sham_audit(recipient, donor, patch, feasibility):
    result = patch_audit(recipient, donor, patch)
    norms = lambda words: words.double().flatten(start_dim=1).norm(dim=1).tolist()
    donor_norms, patch_norms = norms(donor), norms(patch)
    result.update({
        "result_norm_compatible_in_real_geometry": feasibility,
        "donor_result_norm": donor_norms,
        "sham_result_norm": patch_norms,
        "sham_result_relative_norm_error": [(b - a) / a if a else None
                                            for a, b in zip(donor_norms, patch_norms, strict=True)],
        "within_one_percent_result_norm": [abs(a - b) <= CONTROL_NORM_RTOL * a
                                           for a, b in zip(donor_norms, patch_norms, strict=True)],
    })
    return result


def signed_contrast(raw, expected):
    return [(changed - factual) * (2 * target - 1) for factual, changed, target in
            zip(raw["factual"], raw["changed"], expected["changed"], strict=True)]


def follows(raw, expected):
    return all(margin * (2 * target - 1) > 0 for margin, target in zip(raw, expected, strict=True))


def plane_stats(states):
    geometry = {}
    for layer in LAYERS:
        flash = states["changed"]["flash"][layer][:, :1].double() - states["factual"]["flash"][layer][:, :1].double()
        protected = (states["changed"]["protected"][layer][:, :1].double()
                     - states["factual"]["protected"][layer][:, :1].double())
        geometry[str(layer)] = {"f_sq": float(flash.square().sum()), "p_sq": float(protected.square().sum()),
                                "dot_fp": float((flash * protected).sum())}
    return geometry


def score_case(model, stack, projection, attention, attached, case, flash_raw, protected_raw, legacy):
    import torch

    from eval_kam_pretrained import next_logits

    width, preoption = case["width"], case["preoption"]
    answer_layer = LAYERS[-1]
    selectors = {layer: (preoption, width - 1) if layer == answer_layer else (preoption,) for layer in LAYERS}
    expected = {world["role"]: world["expected"] for world in case["worlds"]}
    tokens = {world["role"]: torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
              for world in case["worlds"]}
    fixed_flash = {world["role"]: flash_raw[i] for i, world in enumerate(case["worlds"])}
    stocks, states = {}, {}

    def read(ids):
        return next_logits(model, stack, ids, torch.ones_like(ids, dtype=torch.bool), projection=projection)[0]

    with attention.installed():
        for role, ids in tokens.items():
            if ids.shape != (2, width) or not same_words(ids[0, :preoption+1], ids[1, :preoption+1]):
                raise ValueError("the native mirror pair changed the sealed causal prefix or batch shape")
            states[role], stocks[role] = {}, {}
            for mode, prior in (("flash", fixed_flash[role]), ("protected", protected_raw[role])):
                attention.mode = mode
                stock = read(ids)
                if raw_margins(stock) != prior:
                    raise ValueError(f"native {mode} stock margins differ from the frozen reference")
                hooked, bank, _ = run_tapped(model, attached, selectors, lambda: read(ids))
                if not same_words(stock, hooked):
                    raise ValueError("state capture changed native terminal logit words")
                if any(not same_words(words[0, 0], words[1, 0]) for words in bank.values()):
                    raise ValueError(f"pre-option {mode} residual words differed across recipient mirrors")
                stocks[role][mode], states[role][mode] = stock, bank

        output = {}
        for role in RECIPIENTS:
            ids = tokens[role]

            def issue(policy, layer, positions, patch):
                attention.mode = policy
                selected = selectors[layer]
                original = states[role][policy][layer]
                result, _, audit = run_tapped(model, attached, {layer: selected}, lambda: read(ids),
                                               edit=(layer, positions, patch, original))
                if not all(audit.get(flag) is True for flag in
                           ("prior_adapter_ingress_exact", "suffix_ingress_exact", "unrelated_rows_exact")):
                    raise AssertionError("native single-row patch failed its boundary checks")
                return result

            # Positive control from the original experiment at the downstream
            # answer row, run on the identical world and option-order pair.
            answer_donor = states[role]["flash"][answer_layer][:, 1:2]
            answer_control = issue("protected", answer_layer, (width - 1,), answer_donor)
            if raw_margins(answer_control) != legacy[role]:
                raise ValueError("the known downstream answer-row transplant did not replay exactly")

            layers = {}
            for layer in LAYERS:
                self_scores = {}
                for target_policy in ("protected", "flash"):
                    own = states[role][target_policy][layer][:, :1]
                    replay = issue(target_policy, layer, (preoption,), own)
                    if not same_words(replay, stocks[role][target_policy]):
                        raise ValueError("pre-option self patch changed native terminal score words")
                    self_scores[target_policy] = raw_margins(replay)

                lanes = {}
                for name, (donor_policy, target_policy) in LANES.items():
                    own = states[role][target_policy][layer][:, :1]

                    def transplant(patch):
                        if same_words(patch, own):
                            return self_scores[target_policy]
                        return raw_margins(issue(target_policy, layer, (preoption,), patch))

                    raw, control, diagnostics = {}, {}, {}
                    for donor_role in DONORS:
                        donor = states[donor_role][donor_policy][layer][:, :1]
                        raw[donor_role] = transplant(donor)
                        measures = {"raw": patch_audit(own, donor, donor)}
                        if donor_role in RECIPIENTS:
                            sham, eligible = sham_patch(own, donor)
                            control[donor_role] = transplant(sham)
                            measures["control"] = sham_audit(own, donor, sham, eligible)
                        diagnostics[donor_role] = measures
                    lanes[name] = {
                        "raw": raw, "control": control, "diagnostics": diagnostics,
                        "donor_fact_recipient_signed": signed_contrast(raw, expected),
                        "control_fact_recipient_signed": signed_contrast(control, expected),
                        "raw_strict_both": {donor: follows(raw[donor], expected[donor]) for donor in DONORS},
                        "control_strict_both": {donor: follows(control[donor], expected[donor]) for donor in RECIPIENTS},
                    }
                layers[str(layer)] = {"lanes": lanes, "self_exact": True}
            output[role] = {
                "stock": {mode: raw_margins(scores) for mode, scores in stocks[role].items()},
                "answer_margin_replay_exact": True, "layers": layers,
            }

    return {"id": case["id"], "family": case["family"], "width": width, "preoption": preoption,
            "expected": expected, "mirror_boundary_words_exact": True,
            "recipients": output, "fact_geometry": plane_stats(states)}


def run(args):
    stage = args.stage
    layout_stage = args.layout_stage or stage
    reference_stage = args.reference_stage or layout_stage
    owner_directory(stage)
    owner_directory(layout_stage)
    owner_directory(reference_stage)
    destination = stage / f"preoption-patch-{args.seed}.private.json"
    if destination.exists() or destination.is_symlink():
        raise ValueError("pre-option tape already exists")
    layout, layout_sha = read_json(layout_stage / "short.safe.json")
    if layout_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("pre-option replay requires the exact original strict six-foil layout")
    gate, gate_sha = read_json(layout_stage / "short_competence.safe.json")
    admit_gate(gate, layout_sha)
    parent, parent_sha = read_json(layout_stage / "layout.safe.json")
    wire, wire_sha = read_json(layout_stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(layout_stage / "short.key.private.json", private=True)
    cpu_boundary, boundary_sha = read_json(args.boundary_receipt or stage / "preoption-boundary.safe.json")
    cases = load_short_layout(layout, wire, wire_sha, key, key_sha, parent, parent_sha)
    tokenizer = args.tokenizer or args.root / "model" / "tokenizer.json"
    tokenizer_sha = load_positions(cases, wire, key, layout, layout_sha, cpu_boundary, tokenizer)

    flash_file = args.competence_reference or reference_stage / f"short_competence-{args.seed}.private.json"
    protected_file = args.protected_reference or reference_stage / f"short-intervention-{args.seed}.private.json"
    residual_file = args.residual_reference or reference_stage / f"residual-patch-{args.seed}.private.json"
    flash, flash_sha = read_json(flash_file, private=True)
    protected, protected_sha = read_json(protected_file, private=True)
    residual, residual_sha = read_json(residual_file, private=True)
    flash_raw = admit_reference(flash, args.seed, layout_sha, cases)
    protected_raw = admit_protected(protected, args.seed, layout_sha, flash["adapter_sha256"], cases)
    answer_control = admit_residual(residual, args.seed, layout_sha, flash["adapter_sha256"],
                                    cases, flash_raw, protected_raw)

    import torch

    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    if not torch.cuda.is_available():
        raise ValueError("this replay requires the native HPG CUDA path")
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, attention = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        if adapter != flash["adapter_sha256"]:
            raise ValueError("the checkpoint differs from the pinned strict compact endpoint fit")
        attached, records = adapter_map(model, stack), []
        for case in cases:
            item = case["id"]
            records.append(score_case(model, stack, projection, attention, attached, case,
                                      flash_raw[item], protected_raw[item], answer_control[item]))
            if len(records) % 4 == 0:
                print(f"{len(records)} pre-option source components replayed", flush=True)

    write_json(destination, {
        "protocol": PROTOCOL, "seed": args.seed, "job_id": os.environ.get("SLURM_JOB_ID"),
        "model": "meta-llama/Meta-Llama-3-8B-Instruct", "adapter_sha256": adapter,
        "adapter_protocol": identity["protocol"], "layers": list(LAYERS), "policies": list(LANES),
        "paired_components": len(records), "layout_manifest_sha256": layout_sha,
        "parent_layout_sha256": parent_sha, "layout_wire_sha256": wire_sha, "layout_key_sha256": key_sha,
        "competence_gate_sha256": gate_sha, "tokenizer_sha256": tokenizer_sha,
        "preoption_boundary_sha256": boundary_sha, "flash_reference_sha256": flash_sha,
        "protected_reference_sha256": protected_sha, "residual_reference_sha256": residual_sha,
        "exact_native_mirror_and_stock_replay": True, "records": records,
        "scope": "same-table intervention before options, on original paired source; "
                 "norm matches assessed after BF16 cast and not used to remove any raw case",
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("layout-stage", "reference-stage", "boundary-receipt", "tokenizer",
                 "competence-reference", "protected-reference", "residual-reference"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
