"""Issue a parameter-matched coefficient grid on private natural examples."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from fit_loss_grid import (ARMS, GRID, ROLES, STOCK, TAPE_SCHEMA, selected_mask, selection_load,
                           tape_write)
from kam_adapter_preservation import load_registered_model, model_identity
from native_fisher import AttentionSite
from natural_trial import prompt
from score_geometry import common_dose, project_score_residual, target_gain, tilted_distribution


def arm_directions(p, keys):
    energy = -.5 * (keys**2) @ np.linspace(.5, 1.5, keys.shape[1])
    energy -= p @ energy
    residual = project_score_residual(p, keys, energy)
    table = np.column_stack([energy-residual, residual, energy])
    table -= (p @ table)[None, :]
    norms = np.sqrt(p @ table**2)
    if any(norms <= 1e-10):
        raise ValueError("one of the matched score arms has zero RMS")
    return table / norms


def position(site, context, target, cap, measured, check_reference):
    ids = torch.tensor([context], dtype=torch.long, device="cuda")
    base, bank = site.forward(ids, capture=True, final_logits_only=True)
    keys, values, anchor, query, scale, write_error = bank
    if write_error >= .05:
        raise ValueError("native write reconstruction exceeds BF16 canary")
    stock = base[0, -1].double().cpu().numpy()
    z = np.exp(stock-stock.max())
    output_p = z/z.sum()
    loss_stock = float(-np.log(output_p[target]))
    direction = arm_directions(anchor, keys)
    result = np.full((4, len(ARMS), len(GRID)), np.nan)
    result[0, :, STOCK], result[1:, :, STOCK] = loss_stock, 0.
    score_rms, max_score = np.zeros(len(GRID)), np.zeros(len(GRID))
    radial_probability, radial_terminal = 0., 0.
    if check_reference:
        zero, _ = site.forward(ids, delta=np.zeros(values.shape[1]), final_logits_only=True)
        if not torch.equal(zero, base):
            raise ValueError("native zero intervention changed the stock logits")
        metric = np.linspace(.5, 1.5, keys.shape[1])
        dot = scale * (keys @ query)
        radial = -.5 * scale * (((keys-query)**2) @ metric)
        expanded = scale * (keys @ (query*metric) - .5*((keys**2) @ metric))
        direct = tilted_distribution(anchor, radial-dot)
        lifted = tilted_distribution(anchor, expanded-dot)
        radial_probability = float(np.max(np.abs(direct-lifted)))
        native_direct, _ = site.forward(ids, delta=(direct-anchor) @ values, final_logits_only=True)
        native_lifted, _ = site.forward(ids, delta=(lifted-anchor) @ values, final_logits_only=True)
        radial_terminal = float((native_direct.float()-native_lifted.float()).abs().max().item())
        if radial_probability >= 1e-10 or radial_terminal > 0:
            raise ValueError("tied radial score and dot lift do not reproduce")
    for g, level in enumerate(GRID):
        if g == STOCK:
            continue
        dose = np.copysign(common_dose(anchor, direction, abs(level), cap), level)
        score_rms[g] = abs(dose)
        max_score[g] = abs(dose) * np.max(np.abs(direction))
        for a, h in enumerate(direction.T):
            if not measured[a, g]:
                continue
            p_edit = tilted_distribution(anchor, dose*h)
            logits, _ = site.forward(ids, delta=(p_edit-anchor) @ values, final_logits_only=True)
            edited = logits[0, -1].double().cpu().numpy()
            actual = edited-stock
            correction, cost, gain = target_gain(output_p, actual, target)
            native_loss = float(np.logaddexp.reduce(edited)-edited[target])
            if abs((loss_stock-native_loss)-gain) > 2e-8:
                raise ValueError("direct token loss failed the target and forward KL decomposition")
            result[:, a, g] = native_loss, correction, cost, float(not torch.equal(logits, base))
    return result, score_rms, max_score, (write_error, radial_probability, radial_terminal)


def run(args):
    content = args.source.read_bytes()
    if sha256(content).hexdigest() != args.pin:
        raise ValueError("locked role source commitment mismatch")
    data = json.loads(content)["rows"]
    if not 0 <= args.start < args.stop <= len(data) or args.layer < 0 or not np.isfinite(args.cap) or args.cap <= 0:
        raise ValueError("invalid native shard bounds, layer or score cap")
    if len({row["id"] for row in data}) != len(data):
        raise ValueError("source has duplicate evidence groups")
    group = data[args.start:args.stop]
    model_id, revision, _ = model_identity(args.root)
    config = dict(model=model_id, revision=revision, layer=args.layer, cap=args.cap)
    if args.role == "held":
        if not args.selection or not args.selection_pin:
            raise ValueError("held shard requires sealed coefficient choices before any model run")
        lock = selection_load(args.selection, args.selection_pin)
        if lock["held_source_pin"] != args.pin or lock["config"] != config:
            raise ValueError("this role and model were not sealed by coefficient fitting")
    else:
        if args.selection is not None or args.selection_pin is not None:
            raise ValueError("fit and development require the complete coefficient grid")
        lock = None
    measured = selected_mask(lock)
    meta = {"schema": TAPE_SCHEMA, "role": args.role, "source_pin": args.pin, "config": config,
            "start": args.start, "stop": args.stop, "total": len(data), "selection_pin": args.selection_pin}
    model, tokenizer = load_registered_model(args.root)
    site = AttentionSite(model, args.layer)
    identifiers, values, rms, heights, errors, positions = [], [], [], [], [], []
    with torch.inference_mode():
        for row in group:
            target = tokenizer.encode(" " + row["answer"], add_special_tokens=False)
            if not target or len(target) > 32:
                raise ValueError("held answer exceeds target token fence")
            contexts = [prompt(tokenizer, row, mirror, "answer")[0] for mirror in (False, True)]
            sequence = [position(site, tokens + target[:index], token, args.cap, measured,
                                 check_reference=index == 0)
                        for tokens in contexts for index, token in enumerate(target)]
            metrics, issued_rms, abs_max, ref = zip(*sequence, strict=True)
            means = np.full_like(metrics[0], np.nan)
            means[:, measured] = np.stack(metrics)[:, :, measured].mean(axis=0)
            values.append(means)
            rms.append(np.stack(issued_rms).mean(axis=0))
            heights.append(np.stack(abs_max).max(axis=0))
            errors.append(np.stack(ref).max(axis=0))
            positions.append(len(sequence))
            identifiers.append(row["id"])
    table = np.stack(values, axis=1)
    tape_write(args.out, meta, measured,
               dict(loss=table[0], correction=table[1], prediction_kl=table[2], changed=table[3],
                    source_ids=np.asarray(identifiers), score_rms=np.stack(rms),
                    score_abs_max=np.stack(heights), ref_error=np.stack(errors),
                    positions=np.asarray(positions)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("root", "source", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--role", choices=ROLES, required=True)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--selection-pin")
    cli.add_argument("--start", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    cli.add_argument("--layer", type=int, default=16)
    cli.add_argument("--cap", type=float, default=.5)
    options = cli.parse_args()
    os.umask(0o077)
    run(options)
