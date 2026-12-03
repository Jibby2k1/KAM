"""Freeze a trained KAM head, issue scoped probability writes, and seal local logits."""
from argparse import ArgumentParser
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

import cohort_e697 as source
from attention_e697 import audit_lifted_scores, capture, continue_head, same_bits
from probability_e697 import continue_probabilities
from project_e697 import ProjectionError, fit_fixed_keys
from wire_e697 import file_digest, need, read_array, read_wire, room, save_array, write_wire

SEEDS = (791513, 791543, 791553)
CHECKPOINTS = (
    "488b29b41d79f79feb3bc7a6388a9060816962699aa9cc95c79309ecc1c6a4aa",
    "559b06e2633f55e86d7bdfec0eacf32161ed0cccf59faa17a62d08bf03413f4a",
    "19cf8438d98f03daebaa4f3588724e7e81f0042ba73b0b4b1a6a8f903942a899",
)
ARMS = ("native", "no_energy", "refit", "sham", "lifted")
ANCHORED_SCORE_ERROR = 2e-5
PROBABILITY_HALF_L1 = 5e-6
WRITE_RELATIVE_TOL = 2e-5
LOGIT_ERROR = 2e-4
ISSUED_PROBABILITY_MASS_ERROR = 3e-7
ISSUED_KEY_MOMENT_ERROR = 2e-6
DOSE_RELATIVE_TOL = .01
DIRECTION_COSINE_TOL = .01
MINIMUM_KL = .001
KL_CERTIFICATION_SLACK = 1e-10
MINIMUM_RMS_FRACTION = .01


def maximum(rows):
    return float(rows.abs().max().item())


def rms(rows):
    return rows.square().mean(-1).sqrt()


def row_view(rows, state):
    identities = torch.arange(rows.shape[0], device=rows.device)
    return rows[identities, state.query_positions]


def row_values(tensor, mask):
    return tensor[mask].detach().double().cpu().numpy()


def assign(template, mask, normalized):
    value = torch.from_numpy(np.ascontiguousarray(normalized)).to(template.device)
    template[mask] = value.to(template.dtype)


def verify_effect_array(name, value, bound, summary):
    error = maximum(value)
    need(error <= bound, f"e697-{name}")
    summary.peak(name, error)


@dataclass
class Diagnostics:
    maxima: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    sums: dict = field(default_factory=dict)

    def peak(self, key, value):
        need(math.isfinite(float(value)), "e697-nonfinite-aggregate")
        self.maxima[key] = max(self.maxima.get(key, 0.), float(value))

    def count(self, key, value):
        self.counts[key] = self.counts.get(key, 0) + int(value)

    def add(self, key, value):
        need(math.isfinite(float(value)), "e697-nonfinite-aggregate")
        self.sums[key] = self.sums.get(key, 0.) + float(value)

    def safe(self):
        return {"maxima": self.maxima, "counts": self.counts, "sums": self.sums}


def load_pair(root, index, constructor, device):
    path = (root / f"weights-{index}.pt").resolve(strict=True)
    need(path.parent == root and path.is_file() and 0 < path.stat().st_size < (100 << 20)
         and file_digest(path) == CHECKPOINTS[index], "e697-checkpoint-byte-custody")
    pair = torch.load(path, weights_only=True, map_location="cpu")
    need(set(pair) == {"seed", "models", "reference_sha256"} and pair["seed"] == SEEDS[index]
         and set(pair["models"]) == {"radial", "dot"}
         and isinstance(pair["reference_sha256"], str) and len(pair["reference_sha256"]) == 64
         and all(char in "0123456789abcdef" for char in pair["reference_sha256"]),
         "e697-checkpoint-envelope")
    models = {}
    for geometry, state in pair["models"].items():
        model = constructor(f"{geometry}_without_position", SEEDS[index], device).eval()
        model.load_state_dict(state, strict=True)
        context = model.blocks[1].context
        need(len(model.blocks) == 2 and context.num_heads == 4 and context.head_dim == 16
             and context.relative_bias is None and context.window is None, "e697-checkpoint-head-geometry")
        models[geometry] = model
    return models, pair["reference_sha256"]


def score_rows(state, summary):
    audit = audit_lifted_scores(state)
    verify_effect_array("lift-anchored-score-error", audit.max_anchored_error, ANCHORED_SCORE_ERROR, summary)
    verify_effect_array("lift-probability-half-l1", audit.max_probability_l1_half,
                        PROBABILITY_HALF_L1, summary)
    native_clone = continue_probabilities(state, state.probabilities.clone())
    need(native_clone.native_clone and same_bits(native_clone.logits, state.stock_logits)
         and same_bits(native_clone.issued_head, state.head_write), "e697-native-reissued-exact")
    normalized_mass = state.probabilities.double().sum(-1, keepdim=True)
    need(bool((normalized_mass > 0).all()), "e697-native-positive-mass")
    positive = state.probabilities.masked_select(state.allowed)
    need(bool((positive > 0).all()), "e697-native-positive-full-visible-support")
    lift_rows = torch.where(state.allowed, (audit.probabilities * normalized_mass).float(), state.probabilities)
    fitted_rows = state.probabilities.clone()
    affine_values = state.values.clone()
    kls = []
    for row in range(len(state.probabilities)):
        mask = state.allowed[row]
        p = row_values(state.probabilities[row], mask)
        mass = float(p.sum())
        p = p / mass
        k = row_values(state.prepared_keys[row], mask)
        values = row_values(state.contracted_values[row], mask)
        fit = fit_fixed_keys(k, p, values)
        assign(fitted_rows[row], mask, fit.r * mass)
        assign(affine_values[row], mask, values - fit.value_residual)
        kl = fit.native_kl
        kls.append(kl)
        summary.add("native-forward-kl", kl)
        summary.peak("fit-f64-key-residual", np.max(np.abs(fit.moment_residual)))
        summary.peak("fit-f64-affine-read-residual", np.max(np.abs(fit.affine_value_difference)))
        summary.add("value-visible-norm", np.linalg.norm(fit.value_difference))
    return audit, normalized_mass, lift_rows, fitted_rows, affine_values, kls


def probability_arms(state, geometry, summary):
    audit, mass, lift_rows, fitted_rows, affine, kls = score_rows(state, summary)
    selected_scale = state.values.double().abs().amax(dim=(1,2)).clamp_min(1.0)
    lift = continue_probabilities(state, lift_rows.contiguous())
    verify_effect_array("lift-issued-head-relerr",
                        (lift.issued_head.double() - state.head_write.double()).abs().amax(-1) / selected_scale,
                        WRITE_RELATIVE_TOL, summary)
    verify_effect_array("lift-original-logit-error", lift.logits.double()-state.stock_logits.double(),
                        LOGIT_ERROR, summary)
    summary.count("lift-bit-exact-view-count", sum(same_bits(a,b) for a,b in zip(lift.logits,state.stock_logits)))
    refit = continue_probabilities(state, fitted_rows.contiguous())
    verify_effect_array("refit-issued-mass-error",
                        refit.issued_probability_mass.double().reshape(-1)-mass.reshape(-1),
                        ISSUED_PROBABILITY_MASS_ERROR, summary)
    source_keys = state.prepared_keys.double()
    p = state.probabilities.double() / mass
    q = refit.issued_probabilities.double() / refit.issued_probability_mass.double().reshape(-1,1)
    check = ((p - q)[:,:,None] * source_keys).sum(1)
    verify_effect_array("refit-issued-key-moment-error",
                        check / source_keys.abs().amax(1).clamp_min(1.0),
                        ISSUED_KEY_MOMENT_ERROR, summary)
    keep = state.allowed
    energy_removed = (audit.scores-audit.key_energy).masked_fill(~keep,-torch.inf).softmax(-1)
    no_energy_rows = torch.where(keep,(energy_removed*mass).float(),state.probabilities)
    if geometry == "dot":
        no_energy_rows = state.probabilities
    no_energy = continue_probabilities(state, no_energy_rows.contiguous())
    null_p = continue_probabilities(state, state.probabilities.clone(), values_override=affine.contiguous())
    null_q = continue_probabilities(state, fitted_rows.contiguous(), values_override=affine.contiguous())
    verify_effect_array("affine-issued-local-write-relerr",
                        (null_p.issued_head.double()-null_q.issued_head.double()).abs().amax(-1)/selected_scale,
                        WRITE_RELATIVE_TOL, summary)
    verify_effect_array("affine-issued-logit-error", null_p.logits.double()-null_q.logits.double(),
                        LOGIT_ERROR, summary)
    return no_energy, refit, lift, torch.tensor(kls,dtype=torch.float64,device=mass.device)


def matched_sham(state, refit, weight, summary):
    base = row_view(state.post_attention_residual, state).double()
    substituted = row_view(refit.post_attention_residual, state).double()
    observed_restore = base - substituted
    restore_norm = observed_restore.norm(dim=-1)
    stock_head = state.head_write.double()
    fit_head = refit.issued_head.double()
    restoration_head = stock_head - fit_head
    proposed = fit_head.clone()
    candidate_found = torch.zeros(len(base),dtype=torch.bool,device=base.device)
    for i in range(len(base)):
        norm = restore_norm[i]
        if norm.item() == 0:
            continue
        basis_col = restoration_head[i]
        signed = observed_restore[i] @ (weight @ basis_col)
        if abs(signed.item()) <= 1e-20:
            continue
        # Fixed canonical-axis search, orthogonal in the actual signed post-OV readout.
        for j in range(weight.shape[1]):
            coupling = float(observed_restore[i] @ weight[:,j])
            candidate = -basis_col * (coupling / signed)
            candidate[j] += 1
            norm_candidate = (weight @ candidate).norm()
            if norm_candidate.item() <= 1e-10:
                continue
            proposed[i] = fit_head[i] + candidate * (norm / norm_candidate)
            candidate_found[i] = True
            break
    sham = continue_head(state, proposed - stock_head)
    sham_post = row_view(sham.post_attention_residual, state).double()
    observed_sham = sham_post - substituted
    sham_norm = observed_sham.norm(dim=-1)
    scale = restore_norm.clamp_min(1e-30)
    err = abs(sham_norm - restore_norm) / scale
    cos = ((observed_sham * observed_restore).sum(-1) /
           (sham_norm * restore_norm).clamp_min(1e-30)).abs()
    approved = (candidate_found & (restore_norm > 0) & (sham_norm > 0)
                & (err <= DOSE_RELATIVE_TOL) & (cos <= DIRECTION_COSINE_TOL))
    # A missing matched intervention returns the predeclared unchanged refit recipient.
    summary.count("dose-matched-view-count", approved.sum().item())
    summary.count("no-matched-sham-view-count", (~approved).sum().item())
    if approved.any():
        summary.peak("qualified-sham-relative-norm-error", err[approved].max().item())
        summary.peak("qualified-sham-absolute-cosine", cos[approved].max().item())
    logits = torch.where(approved[:,None], sham.logits, refit.logits)
    return logits, approved, rms(observed_restore)


def physical(args):
    device = torch.device(args.device)
    need(device.type == "cuda" or args.generated_development_cpu,
         "e697-confirmatory-device-must-be-hpg-cuda")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lock = source.read_lock()
    _, decoder, _ = source.source_modules(args.repo, lock)
    worker = read_wire(args.worker / "worker.safe.json",args.worker_sha256)
    need(worker["role"] == args.role and worker["labels_emitted"] is False
         and worker["program_sha256"] == args.program_sha256, "e697-keyless-worker-scope")
    families = 32 if args.role == "commissioning" else 128
    need(worker["families"] == families, "e697-fixed-family-denominator")
    raw = read_array(args.worker / "raw.local.npy", worker["raw_sha256"],(families,2,257,237),"<f4")
    queries = read_array(args.worker / "query.local.npy",worker["query_sha256"],(families,2),"<i8")
    if args.generated_development_cpu:
        need(args.role == "commissioning", "e697-development-role-only")
    previous = None
    if args.role == "assessment":
        previous = read_wire(args.commissioning_physical,args.commissioning_physical_sha256)
        need(previous["status"] == "engineering-qualified" and previous["role"] == "commissioning"
             and previous["program_sha256"] == args.program_sha256
             and worker["commissioning_source_sha256"] == previous["source_card_sha256"]
             and worker["commissioning_physical_sha256"] == args.commissioning_physical_sha256
             and previous["held_model_calls"] == 0 and previous["task_labels_accessed"] is False,
             "e697-certified-held-admission")
    out = np.empty((3,2,len(ARMS),families,2,192),dtype="<f4") if previous else None
    eligible = np.empty((3,families,2),dtype="bool") if previous else None
    technical = []
    refs = []
    calibrations = {}
    for index in range(3):
        if args.generated_development_cpu:
            pairs = {name:decoder.make_decoder(f"{name}_without_position",SEEDS[index],device).eval()
                     for name in ("radial","dot")}
            references = "constructor-generated"
        else:
            pairs,references = load_pair(args.checkpoints,index,decoder.make_decoder,device)
        refs.append(references)
        for kind,geometry in enumerate(("radial","dot")):
            model = pairs[geometry]
            weight = model.blocks[1].context.output.weight.detach().double()[:,:16].contiguous()
            stats = Diagnostics()
            stock_outputs = []
            for first in range(0,families,8):
                end = first + 8
                physical_raw = torch.from_numpy(np.array(raw[first:end])).reshape(16,257,237).to(device)
                query = torch.from_numpy(np.array(queries[first:end])).reshape(16).to(device)
                prepared, observed = source.prepare(args.repo,physical_raw,query)
                state = capture(model,prepared.contiguous(),observed)
                need(state.geometry == geometry and bool((state.allowed.sum(1) >= 32).all()),
                     "e697-fixed-head-and-guarded-visibility")
                no_energy, refit, lift, kls = probability_arms(state,geometry,stats)
                sham, sham_valid, restore_rms = matched_sham(state,refit,weight,stats)
                stock_outputs.append((state.head_write.double() @ weight.T).square().mean(-1).cpu())
                if previous is not None:
                    key = f"{SEEDS[index]}-{geometry}"
                    stock_rms = previous["post_ov_stock_rms"][key]
                    need(type(stock_rms) is float and 0.0 < stock_rms < 1e6,
                         "e697-commissioning-calibration-rms")
                    passed = (kls-KL_CERTIFICATION_SLACK >= MINIMUM_KL) & sham_valid & (
                        restore_rms >= MINIMUM_RMS_FRACTION*stock_rms)
                    if geometry == "radial":
                        eligible[index,first:end]=passed.cpu().numpy().reshape(8,2)
                    arms = (state.stock_logits,no_energy.logits,refit.logits,sham,lift.logits)
                    for j, logits in enumerate(arms):
                        out[index,kind,j,first:end] = logits.detach().cpu().numpy().reshape(8,2,192)
            rms_stock = float(torch.cat(stock_outputs).mean().sqrt())
            need(math.isfinite(rms_stock) and rms_stock > 0,"e697-nonzero-frozen-head-rms")
            calibrations[f"{SEEDS[index]}-{geometry}"] = rms_stock
            technical.append({"seed":SEEDS[index],"geometry":geometry,**stats.safe()})
    result = {
        "study":source.STUDY,"role":args.role,"status":"engineering-qualified" if previous is None else "assessment-sealed",
        "program_sha256":args.program_sha256,"worker_sha256":args.worker_sha256,
        "source_card_sha256":worker["source_card_sha256"],"task_labels_accessed":False,
        "families":families,"checkpoint_reference_sha256":refs,"parameters_trained":False,
        "model_device":device.type,"generated_development_cpu":args.generated_development_cpu,
        "post_ov_stock_rms":calibrations,"technical":technical,
        "held_model_calls":0 if previous is None else len(technical),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
    }
    if previous is not None:
        result.update(
            commissioning_physical_sha256=args.commissioning_physical_sha256,
            local_logits_sha256=save_array(args.output / "scores.local.npy",out),
            local_admission_sha256=save_array(args.output / "geometry.local.npy",eligible),
        )
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("commissioning","assessment"),required=True)
    for key in ("repo","worker","checkpoints","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--program-sha256",required=True)
    p.add_argument("--worker-sha256",required=True)
    p.add_argument("--commissioning-physical",type=Path)
    p.add_argument("--commissioning-physical-sha256")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--generated-development-cpu",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    room(args.output)
    need(not any(args.output.iterdir()),"e697-fresh-physical-output")
    try:
        result=physical(args)
    except (ValueError,ProjectionError) as error:
        tag=(str(error) if str(error).startswith("e697-") else "e697-typed-physical-validation-stop")
        write_wire(args.output/"pregrade-stop.safe.json",{
            "study":source.STUDY,"role":args.role,"status":"technical-stop","reason":tag[:140],
            "task_labels_accessed":False,
        })
        print(tag[:140],file=sys.stderr)
        raise SystemExit(2)
    name="engineering.safe.json" if args.role=="commissioning" else "assessment-seal.safe.json"
    print(write_wire(args.output/name,result))


if __name__ == "__main__":
    main()
