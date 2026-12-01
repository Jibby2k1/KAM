"""Generate deterministic CPU geometry and actual AdamW checks for E167."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kam_pretrained_adapters import ResidualAdapter
from rotation import Options, commit, flatten, measured, rotate

ROOT = Path(__file__).resolve().parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def config():
    return json.loads((ROOT / "protocol.json").read_bytes())


def state(parameters, optimizer):
    return tuple(tuple(optimizer.state[p][name].detach().clone() for name in ("step","exp_avg","exp_avg_sq"))
                 for p in parameters)


def bits(x, y):
    a = x.detach().reshape(-1).contiguous().view(torch.uint8)
    b = y.detach().reshape(-1).contiguous().view(torch.uint8)
    return a.shape == b.shape and torch.equal(a,b)


def compare_states(a, b):
    return all(bits(x,y) for r,s in zip(a,b,strict=True) for x,y in zip(r,s,strict=True))


def step_count(current):
    counters = {int(row[0]) for row in current}
    assert len(counters) == 1
    return counters.pop()


def architecture(seed, arm, v, dtype):
    return nn.Sequential(*(ResidualAdapter(v["hidden"], arm, seed+i).to(dtype=dtype) for i in range(v["sites"])))


def optimizer(module, spec):
    box = spec["adamw"]
    return torch.optim.AdamW(module.parameters(), lr=box["lr"], betas=tuple(box["betas"]), eps=box["eps"],
                            weight_decay=box["weight_decay"], foreach=box["foreach"], fused=box["fused"])


def advance(model, optim, x, target, cap):
    optim.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(x), target)
    loss.backward()
    raw = torch.nn.utils.clip_grad_norm_(model.parameters(), cap, error_if_nonfinite=True)
    optim.step()
    return float(loss.detach()), float(raw)


def sample(generator, dims, dtype, magnitude, direction):
    x = torch.randn(dims, generator=generator, dtype=dtype)
    weighted = x.roll(shifts=1, dims=-1) * 0.65 + direction
    return x, x + magnitude * weighted


def proposal(model, optim, adapt_batch, guard_batch, spec, noise, settings, policy):
    parameters = tuple(model.parameters())
    original = tuple(p.detach().clone() for p in parameters)
    xo, yo = guard_batch
    guard_loss = F.mse_loss(model(xo), yo)
    g = flatten(torch.autograd.grad(guard_loss, parameters))
    fit_loss, clipped_norm = advance(model, optim, *adapt_batch, spec["max_fit_grad_norm"])
    plain = flatten(tuple(p.detach().double() - before.double()
                          for p,before in zip(parameters,original,strict=True)))
    momentum_before_edit = state(parameters, optim)
    candidate = rotate(plain, g, noise, settings)
    actual = commit(parameters, original, candidate, policy)
    momentum_after_edit = state(parameters, optim)
    state_preserved = compare_states(momentum_before_edit, momentum_after_edit)
    assert state_preserved
    geom = measured(plain, actual, g)
    if candidate.reason == "edited" and policy != "native":
        assert geom["relative_norm_error"] <= settings.postcast_relative_norm_tol
        assert abs(geom["angle_cosine"] - candidate.prospective_cosine) <= settings.postcast_angle_cosine_tol
        if policy == "target":
            assert abs(geom["normalized_guard_dot"]) <= settings.postcast_guard_dot_normalized_tol
    else:
        assert bits(plain, actual)
    with torch.inference_mode():
        exact_guard_change = float(F.mse_loss(model(xo), yo) - guard_loss)
    return {"decision": candidate.reason, "geometry": geom, "unclipped_fit_grad_norm": clipped_norm,
            "actual_guard_loss_change": exact_guard_change, "fit_loss_before": fit_loss,
            "adamw_step": step_count(momentum_after_edit),
            "moments_bitwise_preserved": state_preserved}, momentum_after_edit


def fixture_points(settings):
    d = torch.tensor([1., 1.], dtype=torch.float64)
    z = torch.zeros_like(d)
    ad = torch.tensor([1., 0.], dtype=d.dtype)
    noise = torch.tensor([-1., 1.], dtype=d.dtype)
    cases = [(z,d,noise,"zero-step"),(d,z,noise,"zero-guard"),(d,-d,noise,"no-positive-conflict"),
             (d,d,noise,"near-collinear"),(d,torch.tensor([1.,-1.]),noise,"no-positive-conflict"),
             (d,ad,noise,"edited"),(d,ad,d,"edited")]
    for delta, g, n, expected in cases:
        out = rotate(delta,g,n,settings)
        assert out.reason == expected
        if expected == "edited":
            a = measured(delta,out.target,g)
            b = measured(delta,out.placebo,g)
            assert a["relative_norm_error"] < 5e-15 and b["relative_norm_error"] < 5e-15
            assert abs(a["angle_cosine"]-b["angle_cosine"]) < 5e-15
            assert abs(a["normalized_guard_dot"]) < 5e-15
            assert out.tangent_fallback == bits(n,d)
        else:
            assert bits(out.target,delta) and bits(out.placebo,delta)
    assert rotate(d, d + 1e-7*noise, noise, settings).reason == "near-collinear"
    try:
        rotate(d, torch.full_like(d, float("nan")), noise, settings)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite guard did not fail")
    one = torch.ones(1,dtype=torch.float64)
    assert rotate(one,one,one,settings).reason == "near-collinear"
    # Exact finite effect counterexample for L(w)=||w||²/2 at w=(1,0).
    out = rotate(d,ad,noise,settings)
    finite = ((ad + out.target).square().sum() - ad.square().sum()) / 2
    assert torch.isclose(finite,torch.ones_like(finite),atol=1e-14,rtol=0)
    return {"specific_cases":len(cases)+3,"finite_guard_increase_with_zero_linearized_change":float(finite),
            "zero_and_collinear_steps_replay_native_exactly":True,"nonfinite_abort":True,
            "least_aligned_axis_fallback_checked":True}


def trial(arm, seed, dtype, spec, settings):
    shape = spec["shape"]
    dims = tuple(shape[name] for name in ("batch","width","hidden"))
    rng = torch.Generator().manual_seed(seed + 102713)
    direction = torch.randn((1,1,shape["hidden"]),generator=rng,dtype=dtype) * .25
    old_batches = [sample(rng,dims,dtype,-.05,direction) for _ in range(spec["anchor_warm_steps"])]
    new_batches = [sample(rng,dims,dtype,+.22,direction) for _ in range(spec["trajectory_steps"])]
    guard_batches = [sample(rng,dims,dtype,-.17,direction) for _ in range(spec["trajectory_steps"])]
    model = architecture(seed,arm,shape,dtype)
    warm = optimizer(model,spec)
    for row in old_batches:
        advance(model,warm,*row,spec["max_fit_grad_norm"])
    warm_state = warm.state_dict()
    reference_state = state(tuple(model.parameters()),warm)
    assert step_count(reference_state)==spec["anchor_warm_steps"]
    assert any(float(m.norm()) > 0 and float(v.norm()) > 0 for _,m,v in reference_state)
    params = sum(p.numel() for p in model.parameters())
    noise_rng = torch.Generator().manual_seed(seed + 441211)
    noise = [torch.randn(params,generator=noise_rng,dtype=torch.float64)
             for _ in range(spec["trajectory_steps"])]
    policies = spec["policies"]
    independent = {name:deepcopy(model) for name in policies}
    opts = {name:optimizer(independent[name],spec) for name in policies}
    for name in policies:
        opts[name].load_state_dict(deepcopy(warm_state))
        assert compare_states(reference_state,state(tuple(independent[name].parameters()),opts[name]))
    traces = {name:[] for name in policies}
    for i,(x,old,z) in enumerate(zip(new_batches,guard_batches,noise,strict=True),1):
        first_states = {}
        for name in policies:
            out, s = proposal(independent[name], opts[name], x,old,spec,z,settings,name)
            assert out["adamw_step"] == spec["anchor_warm_steps"]+i
            traces[name].append(out)
            if i == 1:
                first_states[name] = s
        if i == 1:
            assert all(compare_states(first_states["native"],v) for v in first_states.values())
    same_first = [traces[name][0] for name in policies]
    assert len({x["decision"] for x in same_first})==1
    got_shared_origin_contrast = same_first[0]["decision"]=="edited"
    if got_shared_origin_contrast:
        x,y=(cell["geometry"] for cell in same_first[1:])
        assert abs(x["angle_cosine"]-y["angle_cosine"]) <= 2*settings.postcast_angle_cosine_tol
    active = [r["geometry"] for name in policies[1:] for r in traces[name] if r["decision"]=="edited"]
    assert active
    final_outcomes = {}
    probe_a = sample(rng,dims,dtype,+.22,direction)
    probe_g = sample(rng,dims,dtype,-.17,direction)
    with torch.inference_mode():
        for name,net in independent.items():
            final_outcomes[name] = {"fit_mse":float(F.mse_loss(net(probe_a[0]),probe_a[1])),
                                    "guard_mse":float(F.mse_loss(net(probe_g[0]),probe_g[1]))}
    return {"architecture":arm,"dtype":str(dtype),"seed":seed,"trainable_parameters":params,
            "first_projected_and_placebo_effects":{name:traces[name][0] for name in policies},
            "shared_start_edit":got_shared_origin_contrast,"all_same_origin_moment_bits_match":True,
            "counts_by_arm":{name:dict(Counter(t["decision"] for t in path)) for name,path in traces.items()},
            "worst_postcast_relative_norm_error":max(t["relative_norm_error"] for t in active),
            "worst_target_normalized_guard_linear_change":
                max(abs(t["geometry"]["normalized_guard_dot"]) for t in traces["target"] if t["decision"]=="edited"),
            "all_step_counters_match_observation_count":True,"finite_mse_descriptive_only":final_outcomes,
            "all_post_commit_adam_state_bits_match_pre_commit":
                all(t["moments_bitwise_preserved"] for path in traces.values() for t in path)}


def run(spec):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Options(**spec["geometry"])
    shape = fixture_points(cfg)
    traces = [trial(arm,seed,getattr(torch,dtype),spec,cfg) for seed in spec["seeds"]
              for dtype in spec["cpu_dtypes"] for arm in spec["architectures"]]
    assert all(t["shared_start_edit"] for t in traces)
    for k in range(0,len(traces),2):
        a,b=traces[k:k+2]
        assert a["trainable_parameters"]==b["trainable_parameters"]
    assert all(t["all_post_commit_adam_state_bits_match_pre_commit"] for t in traces)
    return {"experiment":"E167","generated_only":True,"torch":str(torch.__version__),"torch_threads":1,
            "protocol_sha256":sha(ROOT/"protocol.json"),"rotation_source_sha256":sha(ROOT/"rotation.py"),
            "fixture_code_sha256":sha(Path(__file__)),"geometry_fixtures":shape,"trials":traces,
            "generated_branches":len(traces)*len(spec["policies"]),"native_language_samples_opened":0,
            "held_outcomes_opened":0,"hpg_gpu_calls":0,
            "learned_parameters_matched_in_every_paired_fixture":True}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    receipt=run(config())
    with args.out.open("x") as out:
        json.dump(receipt,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")
