"""Complementary held Llama Fisher study at paired relative cap doses."""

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

    def forward(self, ids, delta=None, capture=False, score_edit=None, final_logits_only=False,
                represented=None):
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
                original = y[0, 0, -1].double()
                y[0, 0, -1] = (original + torch.as_tensor(change, device=y.device)).to(y.dtype)
                if represented is not None:
                    written = y[0, 0, -1]
                    if written.dtype != torch.bfloat16:
                        raise ValueError("expected the commissioned BF16 SDPA write path")
                    represented.append((original.cpu().numpy(), written.double().cpu().numpy()))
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


PHYSICAL_ORDER = ("affine_fisher_mode", "non_affine_fisher_mode", "key_energy_residual")
MAX_SCORE_EDIT = .5
UPPER_RMS_CEILING = 1 / 8


def relative_doses(p, h):
    full = float(common_dose(p, h, UPPER_RMS_CEILING, MAX_SCORE_EDIT))
    half = full / 2
    if not 0 < half < full:
        raise ValueError("the common cap gives no two positive representable score doses")
    peak = np.max(np.abs(h), axis=0)
    maximum = (full * peak).max()
    if not 0 < maximum <= MAX_SCORE_EDIT + 2e-14:
        raise ValueError("centered score edits exceed the registered cap")
    return (half, full), peak


def issue_pair(p, direction, dose, issue):
    represented = []
    plus = issue(tilted_distribution(p, dose * direction), represented)
    minus = issue(tilted_distribution(p, -dose * direction), represented)
    if len(represented) != 2:
        raise ValueError("one represented write required for each sign")
    original, written = (np.stack(values) for values in zip(*represented, strict=True))
    return original, written, np.stack((plus, minus))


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

    def issue(row, represented=None):
        logits, _ = site.forward(ids, (row-p) @ v, represented=represented)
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
    directions, estimated, zero_probe_columns = [], [], []
    for chart in charts:
        responses = np.stack([difference(axis, development_dose) for axis in chart.T], axis=1)
        top, mode = leading_fisher_mode(output_p, responses)
        directions.append(chart @ mode)
        estimated.append(top)
        zero_probe_columns.append(int(np.all(responses == 0, axis=0).sum()))
    directions.append(energy_direction)
    (half, full), peak = relative_doses(p, np.column_stack(directions))
    by_dose = {"half": [], "full": []}
    physical_resolution = []
    for direction in directions:
        stock_half, heads_half, output_half = issue_pair(p, direction, half, issue)
        stock_full, heads_full, output_full = issue_pair(p, direction, full, issue)
        if not (np.array_equal(stock_half, stock_full)
                and np.array_equal(stock_half[0], stock_half[1])):
            raise ValueError("stock BF16 head writes must replay exactly across doses")
        physical_resolution.append({
            "head_same_across_doses": np.all(heads_half == heads_full, axis=1).tolist(),
            "terminal_same_across_doses": np.all(output_half == output_full, axis=1).tolist(),
        })
        for label, dose, heads, output in (("half", half, heads_half, output_half),
                                            ("full", full, heads_full, output_full)):
            odd = (output[0] - output[1]) / (2 * dose)
            by_dose[label].append({
                "fisher": float(np.linalg.norm(np.sqrt(output_p) * (odd - output_p @ odd))),
                "head_zero": np.all(heads == stock_half, axis=1).tolist(),
                "issued_head_linf": np.max(np.abs(heads - stock_half), axis=1).tolist(),
                "head_plus_minus_same": bool(np.array_equal(heads[0], heads[1])),
                "terminal_plus_minus_same": bool(np.array_equal(output[0], output[1])),
                "terminal_vs_stock_same": np.all(output == original, axis=1).tolist(),
            })
    assert torch.equal(site.forward(ids)[0], stock)
    return {"centered_score_linf": score_error, "radial_lift_terminal_linf": radial_match,
            "native_write_reconstruction_linf": reconstruct, "basis_width": width,
            "probe_dose": float(development_dose),
            "probe_fisher": list(map(float, estimated)),
            "zero_probe_columns": zero_probe_columns,
            "dose": {"half": half, "full": full},
            "per_arm_score_linf": {"half": (half * peak).tolist(), "full": (full * peak).tolist()},
            "cap_limited_full": bool(full < UPPER_RMS_CEILING),
            "physical": by_dose, "physical_resolution": physical_resolution,
            "stock_and_prefix_exact": True}


def summarize_relative(rows):
    if not rows:
        raise ValueError("cannot summarize an empty follow-up")
    rng = np.random.default_rng(781902)
    draws = rng.integers(len(rows), size=(20_000, len(rows)))
    physical = {label: np.asarray([[m["fisher"] for m in row["physical"][label]]
                                   for row in rows]) for label in ("half", "full")}

    odd_motion = {label: values * np.asarray([row["dose"][label] for row in rows])[:, None]
                  for label, values in physical.items()}

    def interval(values):
        return {"mean": float(values.mean()),
                "paired_interval": np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()}

    def dose_report(label):
        rms = np.asarray([row["dose"][label] for row in rows])
        peak = np.asarray([row["per_arm_score_linf"][label] for row in rows])
        return {"rms": {"min": float(rms.min()), "mean": float(rms.mean()), "max": float(rms.max())},
                "score_linf_per_arm": {"mean": peak.mean(axis=0).tolist(), "max": peak.max(axis=0).tolist()},
                "physical_fisher": dict(zip(PHYSICAL_ORDER, physical[label].mean(axis=0).tolist(), strict=True)),
                "odd_fisher_motion": dict(zip(PHYSICAL_ORDER, odd_motion[label].mean(axis=0).tolist(),
                                           strict=True)),
                "represented": {arm: {
                    field: (np.mean if field == "issued_head_linf" else np.sum)(
                        [row["physical"][label][i][field] for row in rows], axis=0).tolist()
                    for field in ("head_zero", "issued_head_linf", "head_plus_minus_same",
                                  "terminal_plus_minus_same", "terminal_vs_stock_same")
                } for i, arm in enumerate(PHYSICAL_ORDER)}}

    changes = physical["full"] - physical["half"]
    contrasts = {}
    for label, a, b in (("non_affine_minus_affine", 1, 0), ("non_affine_minus_energy", 1, 2)):
        contrasts[label] = {**{dose: interval(values[:, a] - values[:, b])
                              for dose, values in physical.items()},
                            "full_minus_half_interaction": interval(changes[:, a] - changes[:, b])}
    return {
        "score_cap": MAX_SCORE_EDIT, "full_rms_ceiling": UPPER_RMS_CEILING,
        "half_to_full_rms_ratio": .5, "distinct_score_dose_views": sum(
            row["dose"]["half"] < row["dose"]["full"] for row in rows),
        "cap_limited_full_views": sum(row["cap_limited_full"] for row in rows),
        "sign_order": ["plus", "minus"],
        "diagnostic_note": "represented booleans pooled as question counts by sign; head L-infinity pooled as means",
        "interval_note": "whole-question paired 95% pointwise bootstrap",
        "dose": {label: dose_report(label) for label in physical},
        "contrasts": contrasts,
        "full_minus_half_fisher": {arm: interval(changes[:, i]) for i, arm in enumerate(PHYSICAL_ORDER)},
        "full_minus_half_odd_fisher_motion": {
            arm: interval((odd_motion["full"] - odd_motion["half"])[:, i])
            for i, arm in enumerate(PHYSICAL_ORDER)},
        "cross_dose_equality": {arm: {
            field: np.sum([row["physical_resolution"][i][field] for row in rows], axis=0).tolist()
            for field in ("head_same_across_doses", "terminal_same_across_doses")
        } for i, arm in enumerate(PHYSICAL_ORDER)},
    }


def admit_complement(source, safe, source_pin, vocab_size):
    if sha256(source).hexdigest() != source_pin or safe.get("keyless_sha256") != source_pin:
        raise ValueError("complementary input commitment does not match")
    pack = json.loads(source)
    provenance = ("parent_qualification_sha256", "parent_role_sha256")
    if pack.get("format") != "kam-mu-keyless-query-tail-v1" or set(pack) != {"format", "rows", *provenance}:
        raise ValueError("unexpected keyless role ABI")
    if (safe.get("study") != "kam-mu-fisher-relative-cap-v1"
            or safe.get("hash_range") != {"start": 48, "stop_exclusive": 96, "source_size": 96}
            or safe.get("width") != 256 or safe.get("rows") != 48
            or safe.get("uses_outcome_labels") is not False
            or any(pack.get(name) != safe.get(name) for name in provenance)):
        raise ValueError("source does not match the complementary seal")
    rows = pack["rows"]
    if len(rows) != 48 or any(len(row) != 256 or any(
            type(token) is not int or not 0 <= token < vocab_size for token in row) for row in rows):
        raise ValueError("keyless token inventory failed the admission")
    return rows


def run(args):
    model, _ = load_registered_model(args.root)
    model_id, revision, _ = model_identity(args.root)
    if args.token_pack:
        safe = json.loads(args.complement_receipt.read_bytes())
        rows = admit_complement(args.token_pack.read_bytes(), safe, args.pin, model.config.vocab_size)
        role = "complementary-fixed-keyless-text"
        complementary_seal = {key: safe[key] for key in (
            "hash_range", "parent_role_sha256", "parent_qualification_sha256", "verified_original_keyless_sha256")}
    else:
        rng = torch.Generator().manual_seed(781401)
        rows = torch.randint(128, 2048, (2, 256), generator=rng).tolist()
        role = "generated-assay"
        complementary_seal = None
    all_rows = []
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor([row[:256]], device="cuda", dtype=torch.long)
            all_rows.append(compare(model, ids, args.layer, args.width))
    receipt = {
        "model": model_id, "revision": revision, "job": os.environ.get("SLURM_JOB_ID"),
        "role": role, "layer": args.layer, "rows": len(all_rows), "source_commitment": args.pin,
        "complementary_seal": complementary_seal,
        "scope": "two-sided finite estimates in equal-width post-OV-selected score subspaces",
        "study": "kam-mu-fisher-relative-cap-v1",
        "physical_order": list(PHYSICAL_ORDER),
    }
    for key in ("native_write_reconstruction_linf", "centered_score_linf", "radial_lift_terminal_linf"):
        receipt[key] = max(row[key] for row in all_rows)
    receipt["probe_fisher"] = np.mean([row["probe_fisher"] for row in all_rows], axis=0).tolist()
    receipt["zero_probe_columns_summed"] = np.sum(
        [row["zero_probe_columns"] for row in all_rows], axis=0).tolist()
    receipt["probe_dose"] = float(np.mean([row["probe_dose"] for row in all_rows]))
    receipt["stock_and_prefix_exact"] = all(row["stock_and_prefix_exact"] for row in all_rows)
    receipt.update(summarize_relative(all_rows))
    return receipt


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--token-pack", type=Path)
    cli.add_argument("--complement-receipt", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--layer", type=int, default=16)
    cli.add_argument("--width", type=int, default=3)
    opts = cli.parse_args()
    if len([item for item in (opts.token_pack, opts.complement_receipt, opts.pin) if item]) not in (0, 3):
        cli.error("--token-pack, --complement-receipt, and --pin must be supplied together")
    os.umask(0o077)
    receipt = run(opts)
    with opts.out.open("x") as output:
        json.dump(receipt, output, sort_keys=True, allow_nan=False)
        output.write("\n")
