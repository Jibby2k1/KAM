"""Held same-world Flash residual swaps into the protected WikiSQL stream."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import stat

from native_intervene import BLOCK, HELD_PAIRS, SEEDS, WORLDS, exact_logits, raw_margins, read_json
from native_short_intervene import (
    PROTOCOL as REFERENCE_PROTOCOL, VIEW, admit_gate, admit_reference, load_short_layout,
)


PROTOCOL = "kam-wikisql-strict-short-residual-patch-v1"
STRICT_LAYOUT_SHA256 = "61faa7d69092addeb73481746c4b0d3ff269a6eeeb1861a1b6f05d3c682d686b"
LAYERS = (8, 16, 24)
ADAPTER_LAYERS = (7, 15, 23, 31)
ARMS = ("cell", "cell_control", "background", "answer", "answer_control")
CONTROL_NORM_RTOL = 0.01


def add_sites(cases, key):
    """Choose the nearest audited background with the same in-block offset."""
    for case, labels in zip(cases, key["rows"], strict=True):
        if case["id"] != labels["id"] or not case["eligible"]:
            raise ValueError("residual patch requires the complete strict compact carrier")
        geometry = labels["geometries"][VIEW]
        start, stop = geometry["gold_span"]
        gold = geometry["gold_blocks"][0]
        clean = set(geometry["foil_blocks"]) - set(geometry["sham_blocks"])
        if not clean or clean.intersection(geometry["evidence_blocks"]):
            raise ValueError("strict carrier lacks an evidence-free same-offset background")
        background = min(clean, key=lambda block: (abs(block - gold), block))
        bg_start = background * BLOCK + start % BLOCK
        bg_stop = bg_start + stop - start
        if (bg_stop > (background + 1) * BLOCK or bg_stop > geometry["question_start"]
                or start % BLOCK != bg_start % BLOCK):
            raise ValueError("background span does not match the sealed cell geometry")
        for mirror in range(2):
            observed = {tuple(world["presentations"][mirror][bg_start:bg_stop]) for world in case["worlds"]}
            if len(observed) != 1:
                raise ValueError("the nominated background words vary across source worlds")
        sites = {
            "cell": tuple(range(start, stop)),
            "background": tuple(range(bg_start, bg_stop)),
            "answer": (case["width"] - 1,),
        }
        selected = sorted({row for rows in sites.values() for row in rows})
        if len(selected) != 2 * (stop - start) + 1:
            raise ValueError("residual patch sites overlap")
        case.update({"sites": sites, "selected": tuple(selected)})


def admit_protected(reference, seed, layout_sha, adapter_sha, cases):
    if (reference.get("protocol") != REFERENCE_PROTOCOL or reference.get("seed") != seed
            or reference.get("layout_manifest_sha256") != layout_sha
            or reference.get("adapter_sha256") != adapter_sha):
        raise ValueError("previous protected tape is not bound to the same fit and strict compact layout")
    rows = reference.get("baseline_records", ())
    indexed = {row["id"]: row for row in rows}
    if len(rows) != HELD_PAIRS or len(indexed) != HELD_PAIRS or set(indexed) != {case["id"] for case in cases}:
        raise ValueError("protected reference does not cover the whole sealed cohort")
    margins = {}
    for case in cases:
        saved = indexed[case["id"]]
        expected = {world["role"]: world["expected"] for world in case["worlds"]}
        values = saved["raw_margins"]["protected"]
        if (saved["width"] != case["width"] or saved["family"] != case["family"]
                or saved["expected"] != expected or set(values) != set(WORLDS)
                or any(len(pair) != 2 or any(
                    type(value) not in (float, int) or not math.isfinite(value) for value in pair)
                       for pair in values.values())):
            raise ValueError("previous protected tape lost its exact world and width commitments")
        margins[case["id"]] = values
    return margins


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def layer_input(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def same_words(left, right):
    return left is right or exact_logits(left, right)


def adapter_map(model, stack):
    """The frozen 32-layer Llama has adapters immediately before our sites."""
    if not stack.active or len(stack.handles) != len(stack.modules):
        raise ValueError("expected the active frozen sparse residual stack")
    by_handle = {handle.id: adapter for handle, adapter in zip(stack.handles, stack.modules, strict=True)}
    attached = {}
    for index, block in enumerate(model.model.layers):
        matches = [adapter for key, adapter in by_handle.items() if key in block._forward_hooks]
        if matches:
            if len(matches) != 1 or getattr(matches[0], "backend", None) != "sparse":
                raise ValueError("the layer does not have exactly one native sparse adapter")
            attached[index] = matches[0]
    if tuple(attached) != ADAPTER_LAYERS:
        raise ValueError("registered frozen adapters do not match the post-8/16/24 boundary convention")
    return attached


def unchanged_outside(issued, original, rows):
    for left, right in zip((-1, *rows), (*rows, original.size(1)), strict=True):
        if right > left + 1 and not same_words(issued[:, left + 1:right], original[:, left + 1:right]):
            return False
    return True


def run_tapped(model, attached, selectors, forward, *, edit=None):
    """Observe exact adapter→layer→next-layer boundaries and issue one edit."""
    import torch

    if edit is not None and (tuple(selectors) != (edit[0],) or not set(edit[1]).issubset(selectors[edit[0]])):
        raise ValueError("exactly one requested layer may receive the edit")
    blocks = model.model.layers
    adapter_outputs, entered, captured, returned, consumed = {}, set(), {}, {}, set()
    issued_audit = {}
    with ExitStack() as handles:
        for layer, rows in selectors.items():
            if tuple(sorted(set(rows))) != tuple(rows) or not rows:
                raise ValueError("selected rows must be strictly increasing")

            def adapter_hook(module, inputs, output, lane=layer):
                if lane in adapter_outputs:
                    raise AssertionError("the preceding sparse adapter fired more than once")
                adapter_outputs[lane] = hidden(output)

            def pre_hook(module, args, kwargs, lane=layer):
                if lane in entered or lane not in adapter_outputs:
                    raise AssertionError("requested layer did not execute after its registered sparse adapter")
                if not same_words(layer_input(args, kwargs), adapter_outputs.pop(lane)):
                    raise AssertionError("the requested layer did not consume the preceding adapter output")
                entered.add(lane)

            def boundary_hook(module, inputs, output, lane=layer, selected=rows):
                state = hidden(output)
                if (lane not in entered or lane in captured or state.ndim != 3
                        or state.size(0) != 2 or state.dtype != torch.bfloat16
                        or selected[-1] >= state.size(1) or selected[0] < 0):
                    raise ValueError("unexpected post-decoder-layer residual shape, dtype or visit count")
                indices = torch.tensor(selected, dtype=torch.long, device=state.device)
                selected_state = state.index_select(1, indices)
                if not bool(torch.isfinite(selected_state).all()):
                    raise ValueError("nonfinite selected residuals")
                captured[lane] = selected_state
                if edit is None:
                    returned[lane] = state
                    return None
                _, edit_rows, patch, reference = edit
                if not same_words(selected_state, reference):
                    raise AssertionError("the protected recipient changed before the residual patch")
                positions = torch.tensor(edit_rows, dtype=torch.long, device=state.device)
                if (patch.shape != (2, len(edit_rows), state.size(-1)) or patch.device != state.device
                        or patch.dtype != state.dtype or not bool(torch.isfinite(patch).all())):
                    raise ValueError("replacement must be finite BF16 words in the protected recipient layout")
                issued = state.clone()
                issued.index_copy_(1, positions, patch)
                if not unchanged_outside(issued, state, edit_rows):
                    raise AssertionError("unrelated residual rows changed at the edit boundary")
                if not same_words(issued.index_select(1, positions), patch):
                    raise AssertionError("the hook did not issue the requested residual patch words")
                issued_audit["unrelated_rows_exact"] = True
                returned[lane] = issued
                return (issued, *output[1:]) if isinstance(output, tuple) else issued

            def next_hook(module, args, kwargs, lane=layer):
                if lane not in returned or lane in consumed:
                    raise AssertionError("recipient suffix did not consume exactly one post-layer boundary")
                if not same_words(layer_input(args, kwargs), returned.pop(lane)):
                    raise AssertionError("recipient suffix received different residual words")
                consumed.add(lane)

            handles.callback(attached[layer - 1].register_forward_hook(adapter_hook).remove)
            handles.callback(blocks[layer].register_forward_pre_hook(pre_hook, with_kwargs=True).remove)
            handles.callback(blocks[layer].register_forward_hook(boundary_hook).remove)
            handles.callback(blocks[layer + 1].register_forward_pre_hook(next_hook, with_kwargs=True).remove)
        logits = forward()
    if entered != set(selectors) or consumed != entered or adapter_outputs or returned:
        raise AssertionError("incomplete registered residual boundaries")
    return logits, captured, issued_audit | {"prior_adapter_ingress_exact": True, "suffix_ingress_exact": True}


def vector_norm(delta):
    return delta.flatten(start_dim=1).norm(dim=1)


def cosine(left, right):
    denominators = vector_norm(left) * vector_norm(right)
    products = (left * right).flatten(start_dim=1).sum(1)
    return [min(1.0, max(-1.0, a / b)) if b > 0 else None
            for a, b in zip(products.tolist(), denominators.tolist(), strict=True)]


def control_patch(recipient, donor):
    """Fold each coordinate pair by 90° and match emitted, post-cast dose."""
    import torch

    anchor = recipient.double()
    delta = donor.double() - anchor
    if delta.size(-1) % 2:
        raise ValueError("the residual control requires paired hidden coordinates")
    direction = torch.stack((-delta[..., 1::2], delta[..., ::2]), dim=-1).flatten(-2)
    target = vector_norm(delta)
    shape = (-1,) + (1,) * (delta.ndim - 1)
    tolerance = target * CONTROL_NORM_RTOL

    def issue(scale):
        values = (anchor + scale.reshape(shape) * direction).to(recipient.dtype)
        dose = vector_norm(values.double() - anchor)
        return values, dose

    one = torch.ones_like(target)
    best, best_dose = issue(one)
    best_error = (best_dose - target).abs()
    if bool((best_error <= tolerance).all()):
        return best

    low, high = torch.zeros_like(target), 2 * one
    for _ in range(12):
        _, dose = issue(high)
        short = dose < target
        if not bool(short.any()):
            break
        high = torch.where(short, 2 * high, high)
    # Along a fixed signed direction, round-to-nearest displacements have
    # nondecreasing absolute magnitudes as the nonnegative scale increases.
    for _ in range(22):
        center = (low + high) / 2
        candidate, dose = issue(center)
        error = (dose - target).abs()
        take = error < best_error
        best = torch.where(take.reshape(shape), candidate, best)
        best_error = torch.minimum(error, best_error)
        short = dose < target
        low, high = torch.where(short, center, low), torch.where(short, high, center)
    return best


def patch_audit(recipient, donor, patch, *, answer_feature=None):
    import torch

    delta = donor.double() - recipient.double()
    actual = patch.double() - recipient.double()
    target_norm, realized_norm = vector_norm(delta), vector_norm(actual)
    num_elements = math.prod(actual.shape[1:])
    realized, target = realized_norm.tolist(), target_norm.tolist()
    audit = {
        "selected_rows": recipient.size(1),
        "raw_l2": target,
        "raw_rms": (target_norm / math.sqrt(num_elements)).tolist(),
        "issued_l2": realized,
        "issued_rms": (realized_norm / math.sqrt(num_elements)).tolist(),
        "issued_over_raw_norm": [a / b if b > 0 else None for a, b in zip(realized, target, strict=True)],
        "cosine_to_flash_delta": cosine(actual, delta),
        "within_one_percent_raw_norm": [abs(a - b) <= CONTROL_NORM_RTOL * b
                                        for a, b in zip(realized, target, strict=True)],
        "changed_rows": (actual != 0).any(dim=-1).sum(dim=-1).tolist(),
    }
    if answer_feature is not None:
        feature = answer_feature.double().reshape(1, 1, -1).expand_as(actual)
        audit["cosine_to_vocab_b_minus_a"] = cosine(actual, feature)
    if not bool(torch.isfinite(actual).all()):
        raise ValueError("nonfinite represented residual intervention")
    return audit


def relative_indices(rows, selected, device):
    import torch

    return torch.tensor([selected.index(row) for row in rows], dtype=torch.long, device=device)


def score_world(model, stack, projection, attention, attached, tokens, case, flash_reference, protected_reference):
    import torch

    from eval_kam_pretrained import next_logits

    if tokens.shape != (2, case["width"]):
        raise ValueError("the residual experiment requires the original unpadded mirror batch")
    selected = case["selected"]
    selectors = {layer: selected for layer in LAYERS}
    site_indices = {name: relative_indices(rows, selected, tokens.device) for name, rows in case["sites"].items()}
    vocab_contrast = projection[1].double() - projection[0].double()

    def forward():
        return next_logits(model, stack, tokens, torch.ones_like(tokens, dtype=torch.bool),
                           projection=projection)[0]

    margins, captured, stock = {"layers": {}}, {}, {}
    audits = {}
    with attention.installed():
        for mode, reference in (("flash", flash_reference), ("protected", protected_reference)):
            attention.mode = mode
            stock[mode] = forward()
            margins[mode] = raw_margins(stock[mode])
            if margins[mode] != reference:
                raise ValueError(f"the {mode} stock margins did not match the prior strict replay exactly")
            replay, captured[mode], _ = run_tapped(model, attached, selectors, forward)
            if not same_words(replay, stock[mode]):
                raise ValueError(f"instrumentation modified the {mode} terminal logit words")

        # The only operation permitting output changes is an explicit hook on one
        # protected post-layer boundary per invocation. Leave the suffix native.
        attention.mode = "protected"
        for layer in LAYERS:
            layer_id = str(layer)
            margins["layers"][layer_id], audits[layer_id] = {}, {}
            prior, donor = captured["protected"][layer], captured["flash"][layer]
            layer_selector = {layer: selected}
            self_stats = run_tapped(model, attached, layer_selector, forward, edit=(layer, selected, prior, prior))
            if not same_words(self_stats[0], stock["protected"]):
                raise ValueError("self residual replay did not preserve terminal logit words")
            audits[layer_id]["self"] = self_stats[2] | {"terminal_exact": True}
            for arm in ARMS:
                site = arm.removesuffix("_control")
                rows = case["sites"][site]
                recipient_words = prior.index_select(1, site_indices[site])
                donor_words = donor.index_select(1, site_indices[site])
                patch = control_patch(recipient_words, donor_words) if arm.endswith("_control") else donor_words
                out, _, physical = run_tapped(model, attached, layer_selector, forward,
                                               edit=(layer, rows, patch, prior))
                margins["layers"][layer_id][arm] = raw_margins(out)
                audits[layer_id][arm] = physical | patch_audit(
                    recipient_words, donor_words, patch, answer_feature=vocab_contrast if site == "answer" else None)
    return margins, audits, captured


def fact_geometry(banks, case):
    """Cross-world residual differences at the cell and answer, same mirrors."""
    selected = case["selected"]
    template = banks["factual"]["flash"][LAYERS[0]]
    captures = {}
    for site in ("cell", "answer"):
        rows = relative_indices(case["sites"][site], selected, template.device)

        def difference(mode, layer, role):
            left = banks[role][mode][layer].index_select(1, rows).double()
            right = banks["factual"][mode][layer].index_select(1, rows).double()
            return left - right

        for layer in LAYERS:
            flash = difference("flash", layer, "changed")
            protected = difference("protected", layer, "changed")
            captures.setdefault(str(layer), {})[site] = {
                "f_sq": float(flash.square().sum()),
                "p_sq": float(protected.square().sum()),
                "dot_fp": float((flash * protected).sum()),
                "flash_sham_sq": float(difference("flash", layer, "sham").square().sum()),
                "protected_sham_sq": float(difference("protected", layer, "sham").square().sum()),
            }
    return captures


def score_case(model, stack, projection, attention, attached, case, flash_margins, protected_margins):
    import torch

    results, all_banks, diagnostics = {}, {}, {}
    for index, world in enumerate(case["worlds"]):
        role = world["role"]
        tokens = torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
        results[role], diagnostics[role], all_banks[role] = score_world(
            model, stack, projection, attention, attached, tokens, case,
            flash_margins[index], protected_margins[role])
    return {
        "id": case["id"], "family": case["family"], "width": case["width"],
        "expected": {world["role"]: world["expected"] for world in case["worlds"]},
        "raw_margins": results, "diagnostics": diagnostics, "fact_geometry": fact_geometry(all_banks, case),
    }


def owner_directory(path):
    metadata = path.stat()
    if (path.is_symlink() or not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077):
        raise ValueError("a real owner-only directory is required")


def write_json(path, payload):
    owner_directory(path.parent)
    with path.open("x") as output:
        json.dump(payload, output, allow_nan=False, sort_keys=True, separators=(",", ":"))
        output.write("\n")


def run(args):
    stage = args.stage
    owner_directory(stage)
    out = stage / f"residual-patch-{args.seed}.private.json"
    if out.exists() or out.is_symlink():
        raise ValueError("a residual patch tape already exists")

    manifest, manifest_sha = read_json(stage / "short.safe.json")
    if manifest_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("the residual study requires the frozen strict-six-foil layout")
    gate, gate_sha = read_json(stage / "short_competence.safe.json")
    admit_gate(gate, manifest_sha)
    parent, parent_sha = read_json(args.parent_layout_manifest or stage / "layout.safe.json")
    wire, wire_sha = read_json(stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(stage / "short.key.private.json", private=True)
    cases = load_short_layout(manifest, wire, wire_sha, key, key_sha, parent, parent_sha)
    add_sites(cases, key)

    competence_path = args.competence_reference or stage / f"short_competence-{args.seed}.private.json"
    protected_path = args.protected_reference or stage / f"short-intervention-{args.seed}.private.json"
    competence, competence_sha = read_json(competence_path, private=True)
    protected, protected_sha = read_json(protected_path, private=True)
    flash_raw = admit_reference(competence, args.seed, manifest_sha, cases)
    protected_raw = admit_protected(protected, args.seed, manifest_sha, competence["adapter_sha256"], cases)

    import torch

    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    if not torch.cuda.is_available():
        raise ValueError("residual replay requires the native HPG CUDA path")
    with torch.inference_mode():
        _, identity, adapter_sha, model, stack, projection, attention = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        if adapter_sha != competence["adapter_sha256"]:
            raise ValueError("loaded endpoint adapter differs from both strict stock references")
        attached = adapter_map(model, stack)
        records = []
        for case in cases:
            case_id = case["id"]
            records.append(score_case(model, stack, projection, attention, attached, case,
                                      flash_raw[case_id], protected_raw[case_id]))
            if len(records) % 4 == 0:
                print(f"{len(records)} strict compact residual-patch cases completed", flush=True)
    write_json(out, {
        "protocol": PROTOCOL, "seed": args.seed, "job_id": os.environ.get("SLURM_JOB_ID"),
        "model": "meta-llama/Meta-Llama-3-8B-Instruct", "adapter_sha256": adapter_sha,
        "layout_manifest_sha256": manifest_sha, "parent_layout_sha256": parent_sha,
        "layout_wire_sha256": wire_sha, "layout_key_sha256": key_sha, "competence_gate_sha256": gate_sha,
        "competence_reference_sha256": competence_sha, "protected_reference_sha256": protected_sha,
        "layers": list(LAYERS), "arms": list(ARMS), "control_norm_relative_tolerance": CONTROL_NORM_RTOL,
        "stock_and_self_replay_exact": True, "planned": len(cases), "records": records,
    })
    if args.geometry_output is not None:
        from parameter_geometry import load_prior_adapter, summarize_stack

        prior, prior_sha = load_prior_adapter(args.source, args.seed, identity)
        geometry = summarize_stack(stack, seed=args.seed, adapter_sha256=adapter_sha,
                                   layer_indices=ADAPTER_LAYERS, prior_state=prior,
                                   prior_adapter_sha256=prior_sha)
        write_json(args.geometry_output, geometry)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("parent-layout-manifest", "competence-reference", "protected-reference", "geometry-output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
