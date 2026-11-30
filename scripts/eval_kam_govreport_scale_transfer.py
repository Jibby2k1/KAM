#!/usr/bin/env python3
"""Compare the locked before-and-after PG-19 snapshots on complete GovReport."""

import argparse
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import cross_entropy

from audit_kam_natural_data import digest
from eval_kam_govreport_perplexity import MEMBER_SHA, STRIDE, target_windows
from kam_live_selector_scale import RUNS, STEPS, checkpoint, fingerprint, load_initial
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-pg19-continuation-govreport-transfer-v1"
WIDTH = 8192
SNAPSHOTS = (0, STEPS)
PILOT_REPORTS = 12


def freeze(work, data, training):
    corpus = data / "govreport-ppl-manifest.json"
    reports = read(corpus)
    assert reports["publisher_member_sha256"] == MEMBER_SHA and WIDTH in reports["contexts"]
    assert reports["stride"] == STRIDE and reports["targets"] == 2_047_873
    lock = training / "scale-input-lock.json"
    original = read(lock)
    selection = training / "scale-validation-selection.json"
    chosen = read(selection)
    assert chosen["manifest_sha256"] == digest(lock) and chosen["selected_common_step"] == STEPS
    assert reports["tokenizer_sha256"] == original["tokenizer_sha256"]
    entries = {}
    for seed, arm in RUNS:
        name = f"{seed}-{arm}"
        fit = training / f"scale-fit-{name}.json"
        tested = training / f"scale-test-{name}.json"
        receipt = read(tested)
        assert receipt["manifest_sha256"] == digest(lock) and receipt["fit_sha256"] == digest(fit)
        assert receipt["selection_sha256"] == digest(selection)
        specs = {str(step): {"checkpoint_sha256": receipt["results"][str(step)]["checkpoint_sha256"],
                             "state_sha256": receipt["results"][str(step)]["state_sha256"]} for step in SNAPSHOTS}
        assert specs["0"]["checkpoint_sha256"] == original["checkpoint_pins"][name]["adapter_sha256"]
        assert specs[str(STEPS)]["checkpoint_sha256"] == read(fit)["history"][-1]["checkpoint_sha256"]
        entries[name] = {"fit_sha256": digest(fit), "test_sha256": digest(tested), "snapshots": specs}
    pilot = set(sorted(range(len(reports["reports"])), key=lambda i: reports["reports"][i]["tokens"])[-6:])
    pilot.update(sorted(range(len(reports["reports"])), key=lambda i: reports["reports"][i]["tokens"])[:6])
    assert len(pilot) == PILOT_REPORTS
    write_json(work / "govreport-transfer-manifest.json",
               {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "corpus_sha256": digest(corpus),
                "training_manifest_sha256": digest(lock), "selection_sha256": digest(selection), "checkpoints": entries,
                "pilot_indices": sorted(pilot), "width": WIDTH, "stride": STRIDE, "reports": reports["reports"]})


def report_loss(model, ids):
    count = 0
    losses = []
    for left, begin, last in target_windows(len(ids), WIDTH, STRIDE):
        assert begin == count + 1 and left <= begin - 1 and last - left - 1 <= WIDTH
        targets = ids[begin:last]
        state = model.model(input_ids=ids[left:last-1][None, :], use_cache=False).last_hidden_state[0, -len(targets):]
        losses.extend(cross_entropy(model.lm_head(part).float(), target, reduction="sum").double()
                      for part, target in zip(state.split(256), targets.split(256), strict=True))
        count += len(targets)
    assert count == len(ids) - 1
    return float(torch.stack(losses).sum())


def run(work, data, training, model_root, original_live, index, pilot):
    manifest = work / "govreport-transfer-manifest.json"
    plan = read(manifest)
    assert plan["protocol"] == PROTOCOL and plan["source_sha256"] == digest(Path(__file__))
    old = data / "govreport-ppl-manifest.json"
    corpus = read(old)
    assert digest(old) == plan["corpus_sha256"] and corpus["reports"] == plan["reports"]
    tokens = data / "govreport-tokens.u32"
    assert digest(tokens) == corpus["inputs_sha256"]
    all_ids = torch.from_numpy(np.fromfile(tokens, dtype="<u4").astype(np.int64)).cuda()
    lock, _, model, stack, name, seed, arm, _, _ = load_initial(training, model_root, original_live, index)
    assert digest(lock) == plan["training_manifest_sha256"]
    expected = plan["checkpoints"][name]["snapshots"]
    device = torch.cuda.get_device_name()
    identity = {"protocol": PROTOCOL, "source_sha256": plan["source_sha256"], "manifest_sha256": digest(manifest),
                "gpu": device, "torch": str(torch.__version__)}
    pilot_path = work / "govreport-transfer-pilot.json"
    if not pilot:
        ready = read(pilot_path)
        assert ready["identity"] == identity and ready["gate"] is True
    cohort = corpus["reports"]
    if pilot:
        cohort = [cohort[i] for i in plan["pilot_indices"]]
        steps = (*SNAPSHOTS, SNAPSHOTS[0])
    else:
        steps = SNAPSHOTS if index // 2 % 2 == 0 else SNAPSHOTS[::-1]
    by_step = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for step in steps:
            info = expected[str(step)]
            artifact = checkpoint(training, original_live, name, step)
            assert digest(artifact) == info["checkpoint_sha256"]
            loaded = torch.load(artifact, map_location="cpu", weights_only=True)
            assert loaded["step"] == (step or 64)
            stack.modules.load_state_dict(loaded["adapter"])
            stack.modules.eval()
            assert fingerprint(stack.modules.state_dict()) == info["state_sha256"]
            losses, seconds = [], []
            torch.cuda.reset_peak_memory_stats()
            with mixed_precision():
                for row in cohort:
                    token_ids = all_ids[row["start"]:row["start"] + row["tokens"]]
                    torch.cuda.synchronize()
                    started = perf_counter()
                    losses.append(report_loss(model, token_ids))
                    seconds.append(perf_counter()-started)
            assert np.isfinite(losses).all()
            if str(step) in by_step:
                assert pilot and losses == by_step[str(step)]["nll_by_report"]
                continue
            by_step[str(step)] = {**info, "nll_by_report": losses, "seconds_by_report": seconds,
                                 "peak_bytes": torch.cuda.max_memory_allocated()}
            print(name, step, f"{len(cohort)} reports", flush=True)
    assert by_step["0"]["nll_by_report"] != by_step[str(STEPS)]["nll_by_report"]
    receipt = {"identity": identity, "seed": seed, "arm": arm, "orders": steps,
               "reports": [row["id"] for row in cohort]}
    if pilot:
        write_json(pilot_path, {**receipt, "gate": True, "exact_initial_replay": True,
                                "checked_reports": len(cohort)})
        return
    write_json(work / f"govreport-transfer-{name}.json",
               {**receipt, "pilot_sha256": digest(pilot_path), "results": by_step})


def summary(work, output):
    from eval_kam_live_policy_swap import estimate

    manifest = work / "govreport-transfer-manifest.json"
    plan = read(manifest)
    pilot = work / "govreport-transfer-pilot.json"
    ready = read(pilot)
    assert ready["identity"]["manifest_sha256"] == digest(manifest) and ready["gate"]
    assert plan["source_sha256"] == digest(Path(__file__))
    rows = plan["reports"]
    counts = np.array([x["tokens"]-1 for x in rows])
    total = int(counts.sum())
    assert total == 2_047_873
    lengths = np.array([r["tokens"] for r in rows])
    signed = {path.stem: digest(path) for path in (manifest, pilot)}
    by_arm, gpu = {}, {}
    for seed, arm in RUNS:
        name = f"{seed}-{arm}"
        path = work / f"govreport-transfer-{name}.json"
        receipt = read(path)
        assert receipt["identity"] == ready["identity"] and receipt["pilot_sha256"] == digest(pilot)
        assert receipt["reports"] == [r["id"] for r in rows]
        assert (receipt["seed"], receipt["arm"]) == (seed, arm)
        for step in map(str, SNAPSHOTS):
            data = receipt["results"][step]
            for key, expected in plan["checkpoints"][name]["snapshots"][step].items():
                assert data[key] == expected
            nll = np.asarray(data["nll_by_report"])
            assert nll.shape == counts.shape and np.isfinite(nll).all()
            by_arm.setdefault((arm, step), []).append(nll)
            gpu.setdefault((arm, step), []).append({"tokens_per_s": total/sum(data["seconds_by_report"]),
                                                    "peak_bytes": data["peak_bytes"]})
        signed[path.stem] = digest(path)
    by_arm = {key: np.stack(values) for key, values in by_arm.items()}
    first, last = map(str, SNAPSHOTS)
    soft, hard = "soft-linear", "top4-linear"
    comparisons = {"soft_transfer": by_arm[soft, last]-by_arm[soft, first],
                   "top4_transfer": by_arm[hard, last]-by_arm[hard, first],
                   "final_top4_vs_soft": by_arm[hard, last]-by_arm[soft, last],
                   "initial_top4_vs_soft": by_arm[hard, first]-by_arm[soft, first]}
    comparisons["change_in_hard_advantage"] = comparisons["final_top4_vs_soft"]-comparisons["initial_top4_vs_soft"]
    effects = {key: estimate(value, counts, exp_transform=True) for key, value in comparisons.items()}
    bands = {}
    for name, condition in (("up-to-8K", lengths <= WIDTH), ("8K-to-16K", (lengths > WIDTH) & (lengths <= 2*WIDTH)),
                            ("above-16K", lengths > 2*WIDTH)):
        bands[name] = {"reports": int(condition.sum()), "targets": int(counts[condition].sum()),
                       "comparison": {key: estimate(value[:,condition], counts[condition], exp_transform=True)
                                      for key,value in comparisons.items()}}
    limits = {"soft_transfer": -.01, "top4_transfer": -.01, "final_top4_vs_soft": -.01,
              "change_in_hard_advantage": -.005}
    gates = {}
    for key, bound in limits.items():
        x = effects[key]
        gates[key] = x["mean"] <= bound and x["paired95"][1] < 0 and sum(v < 0 for v in x["seeds"]) >= 2
    cells = {f"{arm}:{step}": {"perplexity": exp(float(matrix.mean(axis=0).sum()/total)), "hardware": gpu[arm,step]}
             for (arm,step),matrix in by_arm.items()}
    write_json(output, {"protocol": PROTOCOL, "reports": len(rows), "targets": total,
                         "raw_sha256": signed, "perplexity": cells, "comparisons": effects, "gates": gates, "bands": bands})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage, fields in (("freeze", ("work", "data", "training")),
                          ("run", ("work", "data", "training", "model", "original_live")),
                          ("summary", ("work", "output"))):
        cmd = sub.add_parser(stage)
        for field in fields:
            cmd.add_argument(field, type=Path)
        if stage == "run":
            cmd.add_argument("index", type=int, choices=range(len(RUNS)))
            cmd.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.work, args.data, args.training)
    elif args.stage == "run":
        run(args.work, args.data, args.training, args.model, args.original_live, args.index, args.pilot)
    else:
        summary(args.work, args.output)
