"""Predict and verify frozen signed-pooling boundaries on a closed generated grid."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

LOCK = "e45a9ab54a355524636c65bc9a947a75d4e06b753dc7ff591a81e12ae23d648c"
GRAMMARS, ROLES, ALIGNMENTS = ("active", "passive"), ("actor", "other"), ("same", "reversed")
COUNTS = (0, 48, 64, 128, 256)
TAU = math.log(9)
ERROR = 2e-5


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def read(path, digest):
    payload = path.read_bytes()
    if sha(payload) != digest:
        raise ValueError("sealed byte commitment changed")
    return payload


def conf():
    return json.loads(read(Path(__file__).with_name("protocol.json"), LOCK))


def module(path, digest, name):
    read(path, digest)
    py = importlib.util.spec_from_file_location(name, path)
    handle = importlib.util.module_from_spec(py)
    sys.modules[name] = handle
    py.loader.exec_module(handle)
    return handle


def thresholds(match, contribution):
    m, c = Fraction.from_float(match), Fraction.from_float(contribution)
    if m <= 0:
        raise ValueError("intended valid atomic coefficient has nonpositive signed support")
    ideal = math.ceil(m / (-c)) if c < 0 else None
    conf_loss = 0 if match < TAU else math.floor((match - TAU) / (TAU - contribution)) + 1 if contribution < TAU else None
    return ideal, conf_loss


def plan(aggregate):
    spec = conf()["inputs"]
    ref = json.loads(read(aggregate, spec["balanced_readout_sha256"]))
    atomic = ref["signed_atomic_own_role_margins"]["balanced"]
    rows = []
    for v, f, r, alignment in itertools.product(GRAMMARS, GRAMMARS, ROLES, ALIGNMENTS):
        mi = atomic[f"match/{v}/{r}"]["per_seed"]
        fi = atomic[f"nonmatch/{f}/{r}"]["per_seed"]
        evaluated_counts = set(COUNTS)
        seeds = []
        for seed, m, u in zip(spec["frozen_balanced_seeds"], mi, fi, strict=True):
            c = u if alignment == "same" else -u
            fail, low_conf = thresholds(m, c)
            if fail is not None and fail <= 256:
                evaluated_counts.update((fail - 1, fail))
            seeds.append({"seed": seed, "matched_support": m, "published_nonmatch_own_role": u, "signed_filler_contribution": c,
                "ideal_first_nonpositive_n": fail, "nominal_first_below_log9_n": low_conf})
        rows.append({"target_voice": v, "filler_voice": f, "role": r, "alignment": alignment,
            "filler_counts_to_score": sorted(evaluated_counts), "seed_predictions": seeds})
    return {"protocol_sha256": LOCK, "source_atomic_sha256": spec["balanced_readout_sha256"],
            "created_before_long_forwards": True, "strata": rows}


def make_reader(n, target_voice, filler_voice, role, alignment, layout, aliases=False):
    first, second = "Bervalen", "Tavrielle"
    anchor = "EACDEFEDCBBAC"
    if aliases and alignment != "same":
        raise ValueError("scope duplicates must have the same actual roles")

    def render(voice, actor, other):
        core = f"{actor} admired {other}" if voice == "active" else f"{other} was admired by {actor}"
        return f"Late that morning, {core} beside the alcove."

    roles = (first, second) if alignment == "same" else (second, first)
    lines = [f"Entry {anchor if aliases else f'E{i:012X}'} | {render(filler_voice, *roles)}" for i in range(n)]
    lines.insert(n // 2, f"Entry {anchor} | {render(target_voice, first, second)}")
    q = (f"Which person performed the action in entry {anchor}?" if role == "actor" else
         f"Which person was the action directed toward in entry {anchor}?")
    choices = [first, second] if layout == 0 else [second, first]
    reader = {"id": "0" * 64, "context": "\n".join(lines), "question": q, "choices": choices}
    relevant = (first if role == "actor" else second)
    yes = 1 if choices.index(relevant) == 0 else -1
    return reader, yes, anchor


def reuse_features(stress, reader, n, anchor, duplicate):
    lines = reader["context"].splitlines()
    q, k, inc, top = [], [], [], []
    for i in range(0, len(lines), 33):
        chunk = dict(reader, context="\n".join(lines[i:i+33]))
        aq, ak, im, tm, _, _ = stress.visible(chunk)
        q.extend(aq)
        k.extend(ak)
        inc.extend(im)
        top.extend(tm)
    ids = [line.partition(" | ")[0].split()[-1] for line in lines]
    global_ok = ids.count(anchor) == sum(top) == 1 and len(set(ids)) == len(ids)
    if len(q) != n + 1 or not all(inc) or global_ok == duplicate:
        raise ValueError("chunked feature assembly, duplicate scope, or counts drifted")
    return (torch.tensor([q], dtype=torch.float32), torch.tensor([k], dtype=torch.float32),
            torch.tensor([inc], dtype=torch.bool), torch.tensor([top if global_ok else inc], dtype=torch.bool)), global_ok


def load_models(a, cfg):
    original = module(a.pilot / "pilot.py", cfg["original_head_code_sha256"], "sealed_voice_architecture")
    sys.path.insert(0, str(a.stress.resolve()))
    stress = module(a.stress / "score.py", cfg["stress_feature_code_sha256"], "sealed_voice_chunk_source")
    original.prepare_cpu()
    selection = json.loads(read(a.fit / "manifest.json", cfg["balanced_fit_sha256"]))
    heads = {}
    for receipt in selection["result_rows"]:
        if receipt["arm"] != "balanced":
            continue
        path = a.fit / receipt["checkpoint"]
        read(path, receipt["checkpoint_sha256"])
        head = original.Head("silu_q_silu_k")
        with np.load(path, allow_pickle=False) as values:
            head.load_state_dict({name: torch.from_numpy(values[name]) for name in values.files})
        heads[receipt["seed"]] = head
    if set(heads) != set(cfg["frozen_balanced_seeds"]):
        raise ValueError("fixed model roster changed")
    return stress, heads


@torch.no_grad()
def run(a):
    cfg = conf()["inputs"]
    future = json.loads(read(a.plan, a.plan_sha256))
    if future != plan(a.atomic):
        raise ValueError("forecast slate drifted before numerical comparison")
    stress, heads = load_models(a, cfg)
    outcomes_by_n = defaultdict(list)
    matched_records = []
    certain, near_zeros, signed_disagreements = 0, 0, 0
    confidence_compared, confidence_flag_disagreements, exact_product_checks = 0, 0, 0
    errors, mirror, masked_errors = [], [], []
    decision_boundary = []
    for block in future["strata"]:
        gathered = defaultdict(dict)
        v, f, r, role_align = [block[key] for key in ("target_voice", "filler_voice", "role", "alignment")]
        for n in block["filler_counts_to_score"]:
            source = [make_reader(n, v, f, r, role_align, ell) for ell in (0, 1)]
            packs = [(reuse_features(stress, text, n, anchor, False)[0], sign) for text, sign, anchor in source]
            for data, sign in packs:
                q_p, k_p, _, mark_p = data
                ticks = q_p[:, :, 0] * k_p[:, :, 0, 0] * (1-2*k_p[:, :, 0, 1])
                if float((ticks * mark_p).sum().item()) != sign:
                    raise ArithmeticError("type-preserving exact product gives wrong addressed role")
                exact_product_checks += 1
            for row in block["seed_predictions"]:
                seed, m, c = [row[key] for key in ("seed", "matched_support", "signed_filler_contribution")]
                predicted = (m + n * c) / (n + 1)
                outputs = []
                masked = []
                for data, sign in packs:
                    q, k, include, marked = data
                    outputs.append(float(heads[seed](q, k, include).item()) * sign)
                    masked.append(float(heads[seed](q, k, marked).item()) * sign)
                errors.extend(abs(x - predicted) for x in outputs)
                mirror.append(abs(outputs[0] - outputs[1]))
                masked_errors.extend(abs(x - m) for x in masked)
                if any(abs(x - predicted) > ERROR for x in outputs) or any(abs(x - m) > ERROR for x in masked):
                    raise ArithmeticError("frozen numeric margin exceeds prior analytic tolerance")
                if abs(predicted) <= ERROR:
                    near_zeros += len(outputs)
                else:
                    certain += len(outputs)
                    signed_disagreements += sum((o > 0) != (predicted > 0) for o in outputs)
                if abs(predicted - TAU) > ERROR:
                    confidence_compared += len(outputs)
                    confidence_flag_disagreements += sum((o >= TAU) != (predicted >= TAU) for o in outputs)
                if predicted > ERROR and any(x <= 0 for x in outputs):
                    raise ArithmeticError("certified positive margin predicted the wrong sign")
                if n in COUNTS:
                    outcomes_by_n[n].extend(outputs)
                gathered[seed][n] = outputs
        for item in block["seed_predictions"]:
            n = item["ideal_first_nonpositive_n"]
            if n is not None and n <= 256:
                before, after = (gathered[item["seed"]][x] for x in (n-1, n))
                decision_boundary.append({"seed": item["seed"], "target_voice": v, "filler_voice": f, "role": r,
                    "alignment": role_align, "verified_n": n, "both_layouts_positive_at_n_minus_one": min(before) > 0,
                    "both_layouts_nonpositive_at_n": max(after) <= 0, "signed_margin_before": float(min(before)),
                    "signed_margin_after": float(max(after))})
        matched_records.append({key: block[key] for key in ("target_voice", "filler_voice", "role", "alignment", "seed_predictions")})
    invalid = []
    for n, v, f, r, ell in itertools.product((1, 2), GRAMMARS, GRAMMARS, ROLES, (0, 1)):
        text, sign, anchor = make_reader(n, v, f, r, "same", ell, aliases=True)
        data, accepted = reuse_features(stress, text, n, anchor, True)
        q, k, include, _ = data
        for seed, head in heads.items():
            signed_value = float(head(q, k, include).item()) * sign
            invalid.append((n + 1, signed_value, accepted))
    if signed_disagreements or confidence_flag_disagreements or any(ok for _, _, ok in invalid) or max(mirror) > ERROR:
        raise ArithmeticError("sign, A/B mirror or guarded duplicate scope check failed")
    counts = {}
    for n, values in outcomes_by_n.items():
        counts[n] = {"score_rows_across_seeds_and_layouts": len(values), "negative_or_tied": sum(x <= 0 for x in values),
                     "positive_below_nominal_log9": sum(0 < x < TAU for x in values), "positive_at_or_above_nominal_log9": sum(x >= TAU for x in values),
                     "min_signed_score": min(values), "max_signed_score": max(values)}
    unsafe = {}
    for duplicates in (2, 3):
        sample = [m for n, m, _ in invalid if n == duplicates]
        unsafe[duplicates] = {"raw_semantically_agreeing_rows": len(sample), "raw_positive_above_nominal_log9": sum(x >= TAU for x in sample),
                              "unique_key_guard_abstains": len(sample), "raw_signed_margin_min": min(sample), "raw_signed_margin_max": max(sample)}
    return {"protocol_sha256": LOCK, "analytic_predictions_committed_before_scoring_sha256": a.plan_sha256,
            "exact_frozen_balanced_fit_sha256": cfg["balanced_fit_sha256"], "new_optimizer_updates": 0,
            "record_atomic_onsets": matched_records, "tested_both_layouts_onset_neighbors": decision_boundary,
            "sign_disagreements_outside_roundoff_band": signed_disagreements, "signed_outputs_outside_roundoff_band": certain,
            "outputs_close_to_zero_roundoff_band": near_zeros, "nominal_confidence_state_comparisons": confidence_compared,
            "nominal_confidence_state_disagreements": confidence_flag_disagreements,
            "exact_key_masked_typed_product_correct_on_distinct_valid_presentations": exact_product_checks,
            "full_score_vs_atomic_max_abs_error": max(errors),
            "masked_score_vs_atomic_target_max_abs_error": max(masked_errors), "mirror_antisymmetry_max_abs_error": max(mirror),
            "both_layouts_frozen_sign_crossing_matches": sum(item["both_layouts_positive_at_n_minus_one"] and item["both_layouts_nonpositive_at_n"] for item in decision_boundary),
            "nominal_confidence_dilution_and_failures_by_count": counts,
            "exact_key_agreement_on_ambiguous_duplicate_inputs": unsafe,
            "unique_matched_mask_retained_correct_positive_all_tested": bool(max(masked_errors) < min(row['matched_support'] for block in future['strata'] for row in block['seed_predictions']))}


def fixture():
    assert thresholds(12.0, -0.5)[0] == 24
    assert thresholds(12.1, -0.5)[0] == 25
    assert thresholds(12.0, 0.5)[0] is None
    y, sign, key = make_reader(48, "active", "passive", "actor", "reversed", 0)
    assert sign == 1 and y["context"].count(key) == 1 and len(y["context"].splitlines()) == 49
    y, sign, key = make_reader(2, "active", "passive", "other", "same", 1, aliases=True)
    assert sign == 1 and y["context"].count(key) == 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fixture", "plan", "run"))
    for name in ("atomic", "plan", "pilot", "stress", "fit", "out"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--plan-sha256")
    a = parser.parse_args()
    if a.phase == "fixture":
        fixture()
        print("Generated exact threshold arithmetic and unique/equal-key source controls passed")
    else:
        result = plan(a.atomic) if a.phase == "plan" else run(a)
        cp = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
        with a.out.open("xb") as out:
            out.write(cp)
        print(a.phase + " SHA-256", sha(cp))
