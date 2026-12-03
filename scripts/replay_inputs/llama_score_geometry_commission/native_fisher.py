"""Frozen Llama score-reachable Fisher study with native SDPA issue."""

from argparse import ArgumentParser
from hashlib import sha256
from inspect import signature
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from kam_adapter_preservation import load_registered_model, model_identity
from score_geometry import common_dose, leading_fisher_mode, score_spaces, tilted_distribution


class AttentionSite:
    def __init__(self, model, layer):
        self.model = model
        self.layer = layer
        self.operator = F.scaled_dot_product_attention
        self.projection = model.model.layers[layer].self_attn.o_proj
        parameters = signature(model.forward).parameters
        self.last_only = next((name for name in ("logits_to_keep", "num_logits_to_keep")
                               if name in parameters), None)

    def forward(self, ids, delta=None, capture=False, score_edit=None, final_logits_only=False):
        calls = 0
        bank = None

        def apply(q, k, v, *args, **kwargs):
            nonlocal calls, bank
            slot = calls
            calls += 1
            y = self.operator(q, k, v, *args, **kwargs)
            if slot != self.layer:
                return y
            if capture or score_edit is not None:
                final = q[0, 0, -1].double()
                keys, vals = k[0, 0].double(), v[0, 0].double()
                scale = kwargs.get("scale")
                if scale is None:
                    scale = final.numel()**-.5
                stock = (keys @ final * scale).softmax(0)
                assert keys.shape[0] == ids.shape[-1]
                mask = kwargs.get("attn_mask", args[0] if args else None)
                if mask is not None:
                    last = mask.reshape(-1, mask.shape[-2], mask.shape[-1])[0, -1]
                    assert bool(last.all()) if last.dtype == torch.bool else bool((last == 0).all())
                value = y[0, 0, -1].double()
                bank = (keys.cpu().numpy(), vals.cpu().numpy(), stock.cpu().numpy(),
                        final.cpu().numpy(), scale, (stock @ vals - value).abs().max().item())
            change = score_edit(bank) if score_edit is not None else delta
            if change is not None:
                y = y.clone()
                y[0, 0, -1] = (y[0, 0, -1].double()
                                + torch.as_tensor(change, device=y.device)).to(y.dtype)
            return y

        options = {self.last_only: 1} if final_logits_only and self.last_only else {}
        with patch.object(F, "scaled_dot_product_attention", apply):
            logits = self.model(ids, use_cache=False, **options).logits
        assert calls == len(self.model.model.layers)
        return logits, bank


def write_bases(p, k, v, projection, width):
    affine, complement = score_spaces(p, k)
    visible = v @ projection.T
    weighted = visible.T * p
    for basis in (affine, complement):
        _, singular, rotation = np.linalg.svd(weighted @ basis, full_matrices=False)
        kept = min(width, int(np.count_nonzero(singular > 1e-10)))
        if kept != width:
            raise ValueError("insufficient score-to-write rank in the chosen chart")
        yield basis @ rotation[:width].T


def compare(model, ids, layer, width):
    site = AttentionSite(model, layer)
    stock = model(ids, use_cache=False).logits
    captured, bank = site.forward(ids, capture=True)
    assert torch.equal(stock, captured)
    k, v, p, q, scale, reconstruct = bank
    assert reconstruct < .05, "native write reconstruction exceeds the BF16 canary"
    projection = site.projection.weight[:, :v.shape[1]].detach().double().cpu().numpy()
    output_p = stock[0, -1].double().softmax(0).cpu().numpy()
    original = stock[0, -1].double().cpu().numpy()
    metric = np.linspace(.5, 1.5, len(q))
    energy = -.5 * (k**2) @ metric
    radial = -.5 * ((q-k)**2) @ metric * scale
    expanded = (k @ (q * metric) + energy) * scale
    p_radial = tilted_distribution(p, radial - k @ q * scale)
    p_expanded = tilted_distribution(p, expanded - k @ q * scale)
    score_error = float(np.max(np.abs((radial - expanded) - np.mean(radial - expanded))))
    assert score_error < 1e-10

    def issue(row):
        logits, _ = site.forward(ids, (row-p) @ v)
        assert torch.equal(logits[:, :-1], stock[:, :-1])
        return logits[0, -1].double().cpu().numpy()

    def difference(h, dose):
        plus = issue(tilted_distribution(p, dose*h))
        minus = issue(tilted_distribution(p, -dose*h))
        return (plus-minus)/(2*dose)

    radial_match = float(np.max(np.abs(issue(p_radial) - issue(p_expanded))))
    charts = list(write_bases(p, k, v, projection, width))
    _, complement = score_spaces(p, k)
    energy_direction = complement @ (complement.T @ (p * energy))
    energy_size = np.sqrt(p @ energy_direction**2)
    if energy_size <= 1e-12:
        raise ValueError("key energy has no residual in the measured bank")
    energy_direction /= energy_size
    development_dose = common_dose(p, np.column_stack(charts), 1/32, .5)
    directions, estimated = [], []
    for chart in charts:
        responses = np.stack([difference(axis, development_dose) for axis in chart.T], axis=1)
        top, mode = leading_fisher_mode(output_p, responses)
        directions.append(chart @ mode)
        estimated.append(top)
    directions.append(energy_direction)
    issued_dose = common_dose(p, np.column_stack(directions), 1/16, .5)
    def physical_at(dose):
        result = []
        for direction in directions:
            odd = difference(direction, dose)
            result.append(float(np.linalg.norm(np.sqrt(output_p) * (odd-output_p @ odd))))
        return result

    physical = physical_at(issued_dose)
    check_dose = common_dose(p, np.column_stack(directions), 1/8, .5)
    check = physical_at(check_dose) if check_dose > issued_dose else physical
    assert torch.equal(site.forward(ids)[0], stock)
    return {"probability_score_linf": score_error, "radial_lift_terminal_linf": radial_match,
            "native_write_reconstruction_linf": reconstruct, "basis_width": width,
            "probe_dose": float(development_dose), "paired_issue_dose": float(issued_dose),
            "probe_fisher": list(map(float, estimated)), "physical_fisher": physical,
            "check_dose": float(check_dose), "physical_check": check,
            "stock_and_prefix_exact": True, "stock_output_vocab": len(original)}


def run(args):
    model, tokenizer = load_registered_model(args.root)
    model_id, revision, _ = model_identity(args.root)
    if args.texts or args.token_pack:
        source = (args.texts or args.token_pack).read_bytes()
        if sha256(source).hexdigest() != args.pin:
            raise ValueError("held input commitment does not match")
        pack = json.loads(source)
        records = pack["rows"]
        if args.token_pack:
            if pack.get("format") != "kam-mu-keyless-query-tail-v1" or set(pack) != {
                     "format", "parent_qualification_sha256", "parent_role_sha256", "rows"}:
                raise ValueError("unexpected keyless role ABI")
            if any(len(r) != 256 or any(type(t) is not int or t < 0 or t >= model.config.vocab_size
                                      for t in r) for r in records):
                raise ValueError("keyless token inventory failed the admission")
            rows = records
        else:
            rows = [tokenizer(row["text"], add_special_tokens=False)["input_ids"] for row in records]
        role = "fixed-keyless-text"
    else:
        rng = torch.Generator().manual_seed(781401)
        rows = torch.randint(128, 2048, (2, 256), generator=rng).tolist()
        role = "generated-assay"
    if not rows or any(len(x) < 256 for x in rows):
        raise ValueError("every input must contain the full 256-token bank")
    all_rows = []
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor([row[:256]], device="cuda", dtype=torch.long)
            all_rows.append(compare(model, ids, args.layer, args.width))
    receipt = {
        "model": model_id, "revision": revision, "job": os.environ.get("SLURM_JOB_ID"),
        "role": role, "layer": args.layer, "rows": len(all_rows), "source_commitment": args.pin,
        "scope": "two-sided finite estimates in equal-width post-OV-selected score subspaces",
        "physical_order": ["affine_fisher_mode", "non_affine_fisher_mode", "key_energy_residual"],
    }
    for key in ("native_write_reconstruction_linf", "probability_score_linf", "radial_lift_terminal_linf"):
        receipt[key] = max(row[key] for row in all_rows)
    for key in ("physical_fisher", "physical_check", "probe_fisher", "probe_dose", "paired_issue_dose", "check_dose"):
        receipt[key] = np.mean([row[key] for row in all_rows], axis=0).tolist()
    receipt["stock_and_prefix_exact"] = all(row["stock_and_prefix_exact"] for row in all_rows)
    receipt["dose_cap_binding"] = {
        "primary": sum(row["paired_issue_dose"] < 1/16 for row in all_rows),
        "sensitivity": sum(row["check_dose"] < 1/8 for row in all_rows),
    }
    if len(all_rows) >= 8:
        rng = np.random.default_rng(781902)
        sample = rng.integers(len(all_rows), size=(20_000, len(all_rows)))
        contrasts = {}
        for label, field in (("primary", "physical_fisher"), ("sensitivity", "physical_check")):
            values = np.array([rec[field] for rec in all_rows])
            contrasts[label] = {}
            for name, a, b in (("non_affine_minus_affine", 1, 0), ("non_affine_minus_energy", 1, 2)):
                diff = values[:, a] - values[:, b]
                intervals = np.quantile(diff[sample].mean(axis=1), [.025, .975])
                contrasts[label][name] = {"mean": float(diff.mean()), "paired_interval": intervals.tolist()}
        receipt["contrasts"] = contrasts
    return receipt


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--texts", type=Path)
    source.add_argument("--token-pack", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--layer", type=int, default=16)
    cli.add_argument("--width", type=int, default=3)
    opts = cli.parse_args()
    os.umask(0o077)
    receipt = run(opts)
    with opts.out.open("x") as output:
        json.dump(receipt, output, sort_keys=True, allow_nan=False)
        output.write("\n")
