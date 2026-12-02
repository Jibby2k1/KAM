"""E176: one native trajectory per paired adapter, then sealed held evaluation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

import acquisition as acq
from e160_core import Pace, layers_for, load_parent, read, schedule, score, sha, state_pins, step, verified_model
from gauge import GaugeAdamW
from kam_pretrained_adapters import AdapterStack


HERE = Path(__file__).resolve().parent
SEEDS = (731201, 731211, 731221)
NAMES = {"new": "new-dev", "wiki": "old-dev-wiki", "code": "old-dev-code"}
FIT_NAMES = {"fit": 256, "new-dev": 32, "old-dev-wiki": 12, "old-dev-code": 12}
HELD_NAMES = {"new-held": 96, "old-held-wiki": 24, "old-held-code": 32}
SOURCE_GROUPS = {**FIT_NAMES, **HELD_NAMES, "fit": 128}
LIMIT = 80 * 2**30
CLOSEOUT = 120
SLACK = 1.2


def write(path, value):
    payload = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    return sha256(payload).hexdigest()


def config():
    spec = {**read(HERE / "e160-protocol.json"), "experiment": "E176", "ages": list(acq.AGES),
            "panels": {**FIT_NAMES, **HELD_NAMES}}
    assert __debug__ and tuple(spec["seeds"]) == SEEDS and tuple(spec["architectures"]) == acq.ARMS
    return spec


def admitted(root, phase, source_sha, *, open_panels=False):
    actual = root / "data-seal.json"
    assert sha(actual) == source_sha
    seal = read(actual)
    assert seal["source_phase"] == "admitted-after-exact-anchor-audit"
    assert seal["source_protocol_sha256"] == sha(HERE / "PROTOCOL.md")
    assert all(seal[field] is True for field in ("anchor_tape_audit_passed", "old_anchor_document_family_audit_passed",
               "exact_no_local_prior_window_collisions", "exact_no_cross_panel_token_window_collisions",
               "fit_and_held_physically_separate", "independent_source_groups_only", "no_shared_known_author_ids"))
    assert seal["held_model_outcomes_opened"] is False
    assert set(seal["panels"]) == set(FIT_NAMES) | set(HELD_NAMES)
    for name, panel in seal["panels"].items():
        count = (FIT_NAMES | HELD_NAMES)[name]
        assert panel["rows"] == count and panel["groups"] == SOURCE_GROUPS[name] and panel["targets"] == count * 512
    items = FIT_NAMES if phase == "fit" else HELD_NAMES
    assert {p.stem for p in root.glob("*.npy")} == set(items), "Fit and held tensors must be physically separated"
    if not open_panels:
        return None
    out = {}
    for name, count in items.items():
        p = root / f"{name}.npy"
        assert sha(p) == seal["panels"][name]["sha256"]
        a = np.load(p, allow_pickle=False)
        assert a.shape == (count, 513) and a.dtype == np.dtype("<u4") and a.max() < 128256
        out[name] = torch.from_numpy(a.astype(np.int64)).cuda()
    return out


def peak():
    loc = {"allocated_b": int(torch.cuda.max_memory_allocated()),
           "reserved_b": int(torch.cuda.max_memory_reserved())}
    assert max(loc.values()) <= LIMIT
    return loc


def make_path(model, seed, arm, anchor, spec):
    stack = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(anchor["adapter"], strict=True)
    assert sum(p.numel() for p in stack.modules.parameters()) == spec["trainable_per_adapter_stack"]
    updater = GaugeAdamW(stack.modules, anchor["optimizer"], "reference",
                         native_fused=True, expected_step=spec["parent_snapshot_step"])
    assert all(v == 1 for v in updater.scales.values())
    assert set(stack.modules.state_dict()) == set(anchor["adapter"]) and all(
        torch.equal(x.detach().cpu(), anchor["adapter"][k]) for k, x in stack.modules.state_dict().items()
    )
    return stack, updater


def sync_step(model, stack, updater, tokens, spec, i):
    torch.cuda.synchronize()
    start = monotonic()
    details = step(model, stack, updater, tokens, spec, i)
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    values = dict(zip(("ce", "kl", "grad_norm", "clip_factor"), map(float, details), strict=True))
    assert elapsed > 0 and all(np.isfinite(x) for x in values.values())
    return elapsed, values


def audit_path(model, seed, arm, anchor, spec, inputs, dev, output):
    stack, updater = make_path(model, seed, arm, anchor, spec)
    try:
        start, _, _, _ = score(model, stack, inputs, spec, audit=True, full_raw_probe=True)
        pins0 = state_pins(updater)
        updates, _ = sync_step(model, stack, updater, inputs, spec, 1)
        end, _, _, _ = score(model, stack, inputs, spec, audit=True, full_raw_probe=True)
        pins1 = state_pins(updater)
        t0 = monotonic()
        dev_metrics = {name: score(model, stack, dev[panel], spec)[0] for name, panel in NAMES.items()}
        torch.cuda.synchronize()
        score_s = monotonic() - t0
        with TemporaryDirectory(prefix="generated-checkpoint-", dir=output) as temp:
            start_pin = monotonic()
            checkpoint_age(Path(temp), seed, arm, 1, stack, updater, spec)
            pin_s = monotonic() - start_pin
        return {"state0": pins0, "state1": pins1, "generated_logits0": start, "generated_logits1": end,
                "development": dev_metrics}, updates, score_s, pin_s
    finally:
        stack.close()


def checkpoint_age(output, seed, arm, age, stack, updater, spec):
    p = output / f"{arm}-{age}.pt"
    assert not p.exists()
    for value, _, _ in updater.unscaled_moments():
        assert float(value) == spec["parent_snapshot_step"] + age
    torch.save({"age": age, "seed": seed, "arm": arm,
                "weights": {k: v.detach().cpu().clone() for k, v in stack.modules.state_dict().items()}}, p)
    return sha(p)


def fit_one(args, model, spec, arm, anchor, order, panels, output, pace, probe):
    stack, updater = make_path(model, args.seed, arm, anchor, spec)
    table = {f"{k}_nll": {} for k in NAMES}
    details, pins, dt = {}, {}, {"0": 0.}
    fit_s = score_s = checkpoint_s = 0.
    try:
        assert state_pins(updater) == probe["state0"]
        startup = monotonic()
        for age in range(acq.AGES[-1] + 1):
            pace.guard()
            if age:
                # Gather the identical minibatch before starting the synchronized model timer.
                tokens = panels["fit"][order[age - 1]]
                dur, details[str(age)] = sync_step(model, stack, updater, tokens, spec, age)
                fit_s += dur
            if age not in acq.AGES:
                continue
            tag = str(age)
            start = monotonic()
            table_at_age = {name: score(model, stack, panels[key], spec)[0] for name, key in NAMES.items()}
            for name, v in table_at_age.items():
                table[f"{name}_nll"][tag] = v["nll"]
            score_s += monotonic() - start
            start = monotonic()
            pins[tag] = checkpoint_age(output, args.seed, arm, age, stack, updater, spec)
            checkpoint_s += monotonic() - start
            dt[tag] = fit_s
            peak()
        return {**table, "fit_s": dt, "sha256_by_age": pins,
                "update_statistics": details, "development_scoring_s": score_s,
                "checkpoint_s": checkpoint_s, "path_total_s": monotonic() - startup, "device_peak": peak()}
    finally:
        stack.close()


def fit(args):
    spec = config()
    assert args.seed in SEEDS
    pace = Pace(1500 - CLOSEOUT)
    admitted(args.data, "fit", args.data_sha)
    output = args.work / f"seed-{args.seed}"
    output.mkdir(mode=0o700)
    model = verified_model(args, spec)
    panels = admitted(args.data, "fit", args.data_sha, open_panels=True)
    joints, order_sha = schedule(spec, args.seed)
    order = torch.from_numpy(joints).cuda()
    rng = torch.Generator(device="cpu").manual_seed(578163)
    fixture = torch.randint(128000, (spec["batch"], 513), generator=rng, device="cpu").cuda()
    arms = acq.ARMS if SEEDS.index(args.seed) % 2 == 0 else acq.ARMS[::-1]
    anchors = {arm: load_parent(args.parent, spec, args.seed, arm) for arm in arms}
    commissioning, dur, dev_dur, checkpoint_dur = {}, [], [], []
    torch.cuda.reset_peak_memory_stats()
    for arm in arms:
        tested = [audit_path(model, args.seed, arm, anchors[arm][0], spec, fixture, panels, output) for _ in range(2)]
        assert tested[0][0] == tested[1][0], "Native generated starting path is not repeatable"
        commissioning[arm] = tested[0][0]
        dur.extend(rec[1] for rec in tested)
        dev_dur.extend(rec[2] for rec in tested)
        checkpoint_dur.extend(rec[3] for rec in tested)
        peak()
    projection = monotonic() - pace.start + SLACK * len(arms) * (
        64 * max(dur) + len(acq.AGES) * (max(dev_dur) + max(checkpoint_dur))) + CLOSEOUT
    assert projection <= 1500, "Generated, matched-shape development commissioning exceeds the wall bound"
    if args.commission_only:
        write(output / "commission-receipt.json", {"seed": args.seed, "mode": "generated-and-development-only",
              "projection_s": projection, "commissioning": commissioning, "held_opened": False})
        return
    paths = {}
    for arm in arms:
        paths[arm] = fit_one(args, model, spec, arm, anchors[arm][0], order, panels, output, pace, commissioning[arm])
        paths[arm]["parent_sha256"] = anchors[arm][1]
    write(output / "fit-receipt.json", {"seed": args.seed, "job": args.job_id, "data_sha256": args.data_sha,
          "study_protocol_sha256": sha(HERE / "PROTOCOL.md"), "code_manifest_sha256": sha(HERE / "SHA256SUMS"),
          "held_opened": False, "fit_order": arms, "paths": paths, "commissioning": commissioning,
          "schedule_sha256": order_sha, "wall_projection_s": projection, "wall_actual_s": monotonic() - pace.start})


def fit_records(args):
    data, pins = {}, {}
    for seed in SEEDS:
        folder = args.work / f"seed-{seed}"
        receipt = folder / "fit-receipt.json"
        r = read(receipt)
        assert (r["seed"], r["data_sha256"], r["held_opened"]) == (seed, args.data_sha, False)
        assert r["study_protocol_sha256"] == sha(HERE / "PROTOCOL.md")
        assert r["code_manifest_sha256"] == sha(HERE / "SHA256SUMS")
        assert set(r["paths"]) == set(acq.ARMS)
        for arm, path in r["paths"].items():
            assert set(path["sha256_by_age"]) == {str(a) for a in acq.AGES}
            assert all(sha(folder / f"{arm}-{age}.pt") == pin for age, pin in path["sha256_by_age"].items())
        data[str(seed)] = r["paths"]
        pins[str(seed)] = sha(receipt)
    return data, pins


def seal(args):
    admitted(args.data, "fit", args.data_sha)
    data, pins = fit_records(args)
    selected = acq.select(data)
    record = {"data_sha256": args.data_sha, "fit_receipt_pins": pins,
              "phase": "locked-before-held", "held_opened": False, "selection": selected}
    print(write(args.work / "selection-before-held.json", record))


def load_checkpoint(args, origin, seed, arm, age):
    p = args.work / f"seed-{seed}" / f"{arm}-{age}.pt"
    assert sha(p) == origin["sha256_by_age"][str(age)]
    raw = torch.load(p, weights_only=True, map_location="cpu")
    assert (raw["seed"], raw["arm"], raw["age"]) == (seed, arm, age)
    return raw["weights"]


def held_ages(selection):
    choices = {"fixed_age64": selection["age64"]}
    if selection["matched_acquisition_available"]:
        choices["matched_acquisition"] = selection["matched_acquisition"]
    if selection["matched_fit_time_available"]:
        choices["matched_fit_time"] = {s: {a: v["age"] for a, v in pair.items()} for s, pair in
                                       selection["matched_fit_time"].items()}
    return choices


def held(args):
    spec = config()
    pace = Pace(1500 - CLOSEOUT)
    admitted(args.data, "held", args.data_sha)
    fit_data, pins = fit_records(args)
    selection_sha = args.work / "selection-before-held.json"
    assert sha(selection_sha) == args.selection_sha
    record = read(selection_sha)
    assert record == {"data_sha256": args.data_sha, "fit_receipt_pins": pins,
                      "phase": "locked-before-held", "held_opened": False, "selection": acq.select(fit_data)}
    selected = record["selection"]
    assert selected["age64_dev_competence"], "The new-domain fit did not qualify for held scoring"
    choices = held_ages(selected)
    use = {(seed, arm): sorted({0, *(lane[str(seed)][arm] for lane in choices.values())}) for seed in SEEDS for arm in acq.ARMS}
    output = args.work / f"held-{args.job_id}.json"
    assert not output.exists()
    model = verified_model(args, spec)
    gen = torch.Generator(device="cpu").manual_seed(855210)
    generated = torch.randint(128000, (4, 513), generator=gen).cuda()
    torch.cuda.reset_peak_memory_stats()
    worst = reload_worst = 0.
    groups = 1 + sum(map(len, use.values()))
    for arm in ("pretrained", *acq.ARMS):
        st = AdapterStack(model, arm, seed=SEEDS[0], layers=layers_for(model))
        try:
            if arm != "pretrained":
                reload_start = monotonic()
                st.modules.load_state_dict(load_checkpoint(args, fit_data[str(SEEDS[0])][arm], SEEDS[0], arm, 0))
                torch.cuda.synchronize()
                reload_worst = max(reload_worst, monotonic() - reload_start)
            score(model, st, generated, spec)
            torch.cuda.synchronize()
            start = monotonic()
            q, _, _, _ = score(model, st, generated, spec)
            torch.cuda.synchronize()
            assert np.isfinite(q["nll"])
            worst = max(worst, monotonic() - start)
            peak()
        finally:
            st.close()
    projection = monotonic() - pace.start + SLACK * groups * (reload_worst + sum(HELD_NAMES.values()) / 4 * worst) + CLOSEOUT
    assert projection <= 1500, "Generated held commissioning exceeds the wall bound"
    panels = admitted(args.data, "held", args.data_sha, open_panels=True)

    def eval_domains(st):
        pace.guard()
        values = {name: score(model, st, panel, spec)[:2] for name, panel in panels.items()}
        assert all(np.isfinite(loss).all() for _, loss in values.values())
        peak()
        return values

    base = {name: x[0] for name, x in eval_domains(None).items()}
    evaluated = {}
    for (seed, arm), ages in use.items():
        st = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
        try:
            for age in ages:
                st.modules.load_state_dict(load_checkpoint(args, fit_data[str(seed)][arm], seed, arm, age))
                evaluated[(seed, arm, age)] = eval_domains(st)
        finally:
            st.close()

    calibration = [selected["directional_calibration"][arm] for arm in acq.ARMS]
    lane_scores = {}
    for label, lane in choices.items():
        names = ("new-held", "old-held-wiki", "old-held-code")
        changes = [np.array([[(1 if name == "new-held" else -1) * (
            evaluated[(seed, arm, 0)][name][1] - evaluated[(seed, arm, lane[str(seed)][arm])][name][1])
            for arm in acq.ARMS] for seed in SEEDS]) for name in names]
        exposure = {seed: {arm: {"age": a, "fit_s": fit_data[seed][arm]["fit_s"][str(a)],
                                 "supervised_labels": a * spec["width"] * spec["batch"]}
                           for arm, a in pair.items()} for seed, pair in lane.items()}
        lane_scores[label] = {"attained_budget": exposure, "differences": acq.held_stats(
            *changes, calibration if label == "matched_acquisition" else None, bootstrap_seed=834170)}
    scores = {f"{s}-{a}-{i}": {k: x[0] for k, x in v.items()} for (s, a, i), v in evaluated.items()}
    receipt = {"phase": "held-complete-aggregate", "job": args.job_id, "selection_sha256": args.selection_sha,
               "data_sha256": args.data_sha, "untouched_absolute": base, "fitted_absolute": scores,
               "lanes": lane_scores, "seeds": SEEDS, "arms": acq.ARMS, "device_peak": peak(),
               "wall_projection_s": projection, "wall_actual_s": monotonic() - pace.start,
               "private_row_scores_exported": False}
    print(write(output, receipt))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "seal", "held"))
    for name in ("model", "parent", "data", "work"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--data-sha", required=True)
    p.add_argument("--selection-sha")
    p.add_argument("--seed", type=int)
    p.add_argument("--job-id")
    p.add_argument("--commission-only", action="store_true")
    args = p.parse_args()
    {"fit": fit, "seal": seal, "held": held}[args.phase](args)
