"""Owner-local physical score-to-write audit on the frozen keyless WikiText role."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re

import numpy as np
import torch

from archive_e713 import MODELS, archive_plan, restore
from canary_e713 import configure
from native_e716 import (GRID, QUERY, _native_banks, _probability, capture_native_e716,
                         component_scores, issue_native_e716)
from operator_e753 import ARMS, need, principal_roles
from run_e739 import get_selection
from source_e743 import load_worker
from wire_e697 import room, write_wire
from write_geometry_e729 import affine_chart

STUDY = "kam-e753-native-score-operator-v1"
PROTOCOL = "4bf8f98772d76e1fd7baec1299f995843accea517cb4dd0482bf43dcc94a067a"
SOURCE_STAGE = "23bb6f9ff900fb72afcf7a66dedb5fb67ce5b7a8c097aaaa03b7f9790bbf8590"
DOSES = ("fixed_small", "trained_absolute")
FIELDS = ("odd_write", "odd_terminal", "even_write", "even_terminal", "route_changed")
BATCH, WIDTH, GROUPS = 16, 128, 128


def native_packet(model, tokens, fitted):
    capture = capture_native_e716(model, tokens)
    base = capture.stock
    projection = capture.head_projection.detach().cpu().numpy()
    direction_and_bank = []
    for bank, mass in _native_banks(capture):
        raw = component_scores(bank)
        need(raw.components[1] is not None and raw.key_affine_rank is not None, "energy-and-rank")
        chart = affine_chart(bank.keys, bank.p, raw.key_affine_rank)
        directions, singulars = principal_roles(bank.keys, bank.p, bank.values, projection, mass,
                                                chart, raw.components[1])
        direction_and_bank.append((directions, singulars, bank, mass))
    tangent = np.stack([item[1] for item in direction_and_bank], axis=1)
    packed = np.zeros((len(DOSES), len(ARMS), len(FIELDS), BATCH), dtype=np.float64)
    for scale_index, dose in enumerate((1/16, fitted)):
        need(dose > 0, "nonzero-fitted-amplitude")
        for arm in range(len(ARMS)):
            effects = []
            for sign in (-1, 1):
                deltas = np.stack([mass * ((_probability(bank.score + sign*dose*dirs[arm]) - bank.p)
                                           @ bank.values)
                                   for dirs, _, bank, mass in direction_and_bank])
                request = (base.issued_head.double() + torch.from_numpy(deltas).to(tokens.device)).float()
                actual = issue_native_e716(capture, request)
                physical_write = (actual.attention_output[:, QUERY].double()
                                  - base.attention_output[:, QUERY].double())
                physical_logits = actual.logits[:, QUERY].double() - base.logits[:, QUERY].double()
                centered_logits = physical_logits - physical_logits.mean(dim=-1, keepdim=True)
                changed = torch.zeros(BATCH, device=tokens.device, dtype=torch.bool)
                for current, stock in zip(actual.routes, base.routes, strict=True):
                    changed |= (current[:, QUERY] != stock[:, QUERY]).reshape(BATCH, -1).any(dim=1)
                effects.append((physical_write, centered_logits, changed))
            (minus_w, minus_l, minus_r), (plus_w, plus_l, plus_r) = effects
            measures = (
                (plus_w-minus_w).norm(dim=-1)/(2*dose),
                (plus_l-minus_l).norm(dim=-1)/(2*dose),
                (plus_w+minus_w).norm(dim=-1)/(2*dose),
                (plus_l+minus_l).norm(dim=-1)/(2*dose),
                (plus_r | minus_r).double(),
            )
            packed[scale_index, arm] = torch.stack(measures).cpu().numpy()
    need(np.isfinite(packed).all() and np.isfinite(tangent).all(), "finite-physical-and-tangent")
    return tangent, packed


def describe(tangent, measured):
    comparisons = {"non_affine_over_affine_tangent": (tangent[1], tangent[0]),
                   "energy_share_of_non_affine_tangent": (tangent[2], tangent[1])}
    for dose, array in zip(DOSES, measured, strict=True):
        for i, stage in enumerate(FIELDS[:2]):
            comparisons[dose + "_non_affine_over_energy_" + stage] = (array[1, i], array[2, i])
            comparisons[dose + "_non_affine_over_affine_" + stage] = (array[1, i], array[0, i])
    sample = np.random.Generator(np.random.PCG64(753821)).integers(0, GROUPS, size=(20_000, GROUPS))
    summaries = {}
    for label, (x, y) in comparisons.items():
        a, b = x.mean(axis=0), y.mean(axis=0)
        need(b.mean() > 1e-12 and (b[sample].mean(axis=1) > 1e-12).all(), "defined-ratio")
        draws = a[sample].mean(axis=1) / b[sample].mean(axis=1)
        summaries[label] = {"estimate":float(a.mean()/b.mean()),
                            "interval":np.quantile(draws,[.025,.975],method="inverted_cdf").tolist()}
    return summaries


def run(args):
    configure()
    need(torch.cuda.is_available(), "native-cuda")
    device = torch.device("cuda")
    picks = get_selection()
    card, data = load_worker(args.worker, args.worker_sha256,
                             qualification_sha256=args.qualification_sha256,
                             source_stage_sha256=SOURCE_STAGE)
    need(card["role"] == "project-held-geometry-replication" and len(data) == GROUPS * WIDTH,
         "exact-sealed-keyless-role")
    raw = np.frombuffer(data, dtype=np.uint8).copy().reshape(GROUPS, WIDTH)
    tangent = np.empty((len(ARMS), 6, GROUPS))
    measured = np.empty((len(DOSES), len(ARMS), len(FIELDS), 6, GROUPS))
    specs = archive_plan(args.archive)
    for model_index, spec in enumerate(specs):
        model = restore(args.archive, spec, device)
        beta = abs(float(GRID[picks[model_index][1]]))
        for first in range(0, GROUPS, BATCH):
            region = slice(first, first + BATCH)
            tokens = torch.from_numpy(raw[region]).to(device=device, dtype=torch.int64).contiguous()
            tangent[:, model_index, region], measured[:, :, :, model_index, region] = native_packet(
                model, tokens, beta)
        del model
    return {
        "study":STUDY, "status":"complete-pooled-native-score-operator", "pooled_only":True,
        "role":"E743 independently reserved WikiText role, reused keyless inputs",
        "protocol_sha256":PROTOCOL, "stage_sha256":args.stage_sha256,
        "qualification_sha256":args.qualification_sha256, "worker_sha256":args.worker_sha256,
        "parent_source_stage_sha256":SOURCE_STAGE, "stock_native_route_and_prefix_controls_exact":True,
        "direction_selection_used_labels_or_terminal_outputs":False,
        "post_ov_tangent_arithmetic":"represented-fp64",
        "groups":GROUPS, "views":GROUPS * 6, "models":[list(row[:2]) for row in MODELS],
        "arms":list(ARMS), "doses":list(DOSES), "fields":list(FIELDS),
        "tangent_norm_mean":tangent.mean(axis=(1,2)).tolist(),
        "physical_mean":measured.mean(axis=(3,4)).tolist(),
        "tangent_by_checkpoint":tangent.mean(axis=2).tolist(),
        "physical_by_checkpoint":measured.mean(axis=4).tolist(),
        "paired_whole_article_ratio_intervals":describe(tangent,measured),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
    }


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("archive","worker","output"):
        cli.add_argument("--" + name,type=Path,required=True)
    for name in ("stage","worker","qualification"):
        cli.add_argument("--"+name+"-sha256",required=True)
    args = cli.parse_args()
    os.umask(0o077)
    room(args.output.parent)
    need(not args.output.exists(),"immutable-owner-output")
    try:
        result = run(args)
    except (KeyError,AttributeError,ValueError,TypeError,RuntimeError,OSError,ArithmeticError) as error:
        reason = str(error)
        if re.fullmatch(r"e\d{3}-[a-z0-9-]{1,128}",reason) is None:
            reason = "e753-private-" + type(error).__name__.lower()
        print(write_wire(args.output.with_name("stop.safe.json"),{"study":STUDY,"status":"typed-stop",
              "reason":reason,"slurm_job_id":os.environ.get("SLURM_JOB_ID")}))
        return 2
    print(write_wire(args.output,result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
