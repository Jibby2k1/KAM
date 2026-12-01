"""Prospective fixed-tap geometry diagnosis on matched frozen additive/rotary copy readers."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
PROTOCOL_SHA256 = "641f2c1c2ca98a3770b3050d7ebfc6d12e53aaacd33702d003d42c489221e3ad"
CODES = ("known", "novel")
SEEDS = (1846511, 1846517, 1846531)
BATCH = 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as output:
        json.dump(value, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def array_pin(*arrays):
    data = sha256()
    for array in arrays:
        data.update(str(array.shape).encode())
        data.update(array.dtype.str.encode())
        data.update(np.ascontiguousarray(array).tobytes())
    return data.hexdigest()


def panel(plan, stage):
    setup = plan["panels"]
    if stage == "fixture":
        seed, n = 1, 1
    else:
        seed, n = setup[f"{stage}_seed"], setup[f"{stage}_per_delay"]
    rng = np.random.default_rng(np.random.SeedSequence([setup["entropy_prefix"], seed]))
    width = setup["width"]
    mapped = np.asarray(setup["novel_to_known_lag"], dtype=int)
    offsets = mapped[:, ::-1].repeat(n, axis=0)
    lag_group = np.arange(len(mapped)).repeat(n)
    event = width - 1 - offsets
    first = np.arange(len(event))
    fill = rng.integers(0, 8, (len(event), width), dtype=np.uint8)
    fill[:, 0] = 65
    fill[:, -2] = 40 + (offsets[:, 0] - 4) // 8
    require(np.array_equal((offsets[:, 0] - 4) // 8, (offsets[:, 1] - 4) // 8),
            "Matched codes do not share a high digit")
    before = fill[first[:, None], event]
    command = rng.integers(1, 8, before.shape, dtype=np.uint8)
    after = (before + command) % 8
    base = np.repeat(fill[:, None], 2, axis=1)
    base[:, :, -1] = 48 + (offsets - 4) % 8
    x = np.repeat(base[:, :, None], 3, axis=2)
    for code in range(2):
        for site in range(2):
            x[first, code, site+1, event[:, site]] = after[:, site]
    require(np.array_equal(x[:, 0, :, :-1], x[:, 1, :, :-1]), "Non-code tokens differ over code pair")
    require(np.all(before != after) and np.all(event > 0) and np.all(event < width - 2),
            "Invalid intervention target site")
    for site in range(2):
        expected = np.arange(width)[None, :] == event[:, site, None]
        require(np.array_equal(x[:, 0, 0] != x[:, 0, site+1], expected)
                and np.array_equal(x[:, 1, 0] != x[:, 1, site+1], expected),
                "Input edit varies by code context")
    require(len({row.tobytes() for row in x.reshape(-1, width)}) == len(event)*6,
            "Repeated generated case")
    delta = mapped[:, 1] - mapped[:, 0]
    require(sorted(delta) == [-2,-2,-1,-1,1,1,2,2], "Matched distances lose balance")
    return x, before, after, event, lag_group


def split_fidelity(probe, confirm, plan, upstream, source_protocol):
    width = plan["panels"]["width"]
    p, c = [{row.tobytes() for row in rows[0].reshape(-1, width)} for rows in (probe, confirm)]
    require(p.isdisjoint(c), "Probe and confirmation inputs overlap")
    # Regenerate only IDs through the already pinned original generator. No original archive is opened.
    known, novel = upstream.combinations()
    earlier80 = []
    for name, grid in (("known", known), ("novel", novel)):
        settings = source_protocol["data"][name]
        earlier80.append(upstream.generate(grid, len(grid)*settings["examples_per_delay"],
                                          width, settings["seed"], settings["split"])[0])
    earlier48 = [upstream.cropped((rows, None, None))[0] for rows in earlier80]
    settings = source_protocol["data"]["dev"]
    earlier48.append(upstream.generate(known, len(known)*settings["examples_per_delay"],
                                      48, settings["seed"], settings["split"])[0])
    train = source_protocol["training"]
    for seed in source_protocol["seeds"]:
        earlier48.append(upstream.generate(known, train["steps"]*train["batch"], 48, seed, train["split"])[0])
    against80 = {row.tobytes() for block in earlier80 for row in block}
    against48 = {row.tobytes() for block in earlier48 for row in block}
    require((p | c).isdisjoint(against80), "New wide input repeats an earlier row")
    tails = np.concatenate([probe[0].reshape(-1, width), confirm[0].reshape(-1, width)])[:, -48:].copy()
    tails[:,0] = 65
    require(against48.isdisjoint(row.tobytes() for row in tails), "A new cropped input repeats an earlier row")
    return {"probe_inputs": len(p), "confirm_inputs": len(c), "prior_wide_rows": len(against80),
            "prior_short_rows": len(against48), "exact_nonoverlap": True, "previous_archives_opened": False}


def load_sources(args, plan):
    path = args.original / "rotary_copy.py"
    require(sha(args.original/"execution-lock.json") == plan["fits"]["parent_execution_sha256"]
            and sha(path) == read(args.original/"execution-lock.json")["code_sha256"], "Parent runner pin differs")
    spec = importlib.util.spec_from_file_location("frozen_copy_source", path)
    rotate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rotate)
    source_cfg, module, source = rotate.sources(args.geometry)
    torch = module.torch
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "One worker required")
    require(np.__version__ == plan["fits"]["runtime"]["numpy"]
            and str(torch.__version__) == plan["fits"]["runtime"]["torch"], "FP32 CPU runtime differs")
    return rotate, source_cfg, module, source


def make_model(sources, arm, seed):
    upstream, _, module, original = sources
    net = upstream.make_model(module, original, seed, arm).eval().requires_grad_(False)
    require(len(net.blocks) == 2 and not net.memory_layers and net.config.d_model == 48,
            "Bank-free matched T4 geometry differs")
    upstream.set_offset(net, arm, 0)
    return net


def admission(root, plan):
    require(sha(root/"manifest.json") == plan["fits"]["parent_manifest_sha256"],
            "Original input manifest differs")
    table = plan["fits"]["fit_receipts"]
    sealed_table = (json.dumps(table, indent=2, sort_keys=True) + "\n").encode()
    require(sha256(sealed_table).hexdigest() == plan["fits"]["fit_admission_sha256"],
            "Pinned fit receipt table differs")
    paths = {}
    for name, pin in table.items():
        fit = root/"fits"/name
        receipt_file = fit/"receipt.json"
        require(sha(receipt_file) == pin, "A fit receipt differs")
        receipt = read(receipt_file)
        age = str(plan["fits"]["age"])
        weight_file = fit/f"{age}.pt"
        require(receipt["manifest_sha256"] == plan["fits"]["parent_manifest_sha256"]
                and not receipt["test_opened"] and str(receipt["seed"]) in name
                and receipt["arm"] == name.split("-")[0]
                and sha(weight_file) == receipt["trace"][age]["checkpoint_sha256"], "A final checkpoint differs")
        paths[name] = weight_file
    return paths


def state(net, x, visible):
    return net.blocks[0](net._add_position(net.token_embedding(x)), visible)


def readout(net, h, visible):
    post = net.blocks[1](h, visible)
    return net.lm_head(net.final_norm(post))[:, -1, :8]


def output(net, states, visible, torch):
    with torch.inference_mode():
        return torch.cat([readout(net, batch, visible) for batch in states.split(BATCH)]).double().numpy()


def capture(net, inputs, visible, torch):
    shape = inputs.shape
    ids = torch.from_numpy(inputs.reshape(-1, shape[-1])).long()
    with torch.inference_mode():
        features = torch.cat([state(net, batch, visible) for batch in ids.split(BATCH)])
    scores = output(net, features, visible, torch)
    return features.reshape(*shape[:-1], shape[-1], -1), scores.reshape(*shape[:-1], 8)


def native_fidelity(net, states, values, rows, visible, torch):
    with torch.inference_mode():
        full = net(torch.from_numpy(np.ascontiguousarray(rows)).long())[:, -1, :8].double().numpy()
    return float(max(np.max(np.abs(full-values)), np.max(np.abs(output(net, states, visible, torch)-values))))


def unit(raw, floor):
    norm = np.linalg.norm(raw, axis=-1)
    active = norm >= floor
    return np.divide(raw, norm[..., None], out=np.zeros_like(raw), where=active[..., None]), norm, active


def margin(logits, starts, ends):
    return logits[np.arange(len(logits)), ends]-logits[np.arange(len(logits)), starts]


def finite(net, baseline, movement, radius, visible, torch):
    shifts = torch.as_tensor(radius*movement, dtype=baseline.dtype)
    together = []
    with torch.inference_mode():
        for sign in (1, -1):
            updated = baseline.clone()
            updated[:, -1] += sign * shifts
            together.append(output(net, updated, visible, torch))
    return together


def jacobian(net, features, visible, torch):
    scores, jacobians = [], []
    for states in features.split(BATCH):
        states = states.detach().clone().requires_grad_(True)
        logits = readout(net, states, visible)
        gradients = [torch.autograd.grad(logits[:, i].sum(), states, retain_graph=i<7)[0][:,-1] for i in range(8)]
        scores.append(logits.detach().double().numpy())
        jacobians.append(torch.stack(gradients, dim=1).detach().double().numpy())
    return np.concatenate(scores), np.concatenate(jacobians)


def probability(z):
    exp = np.exp(z-z.max(axis=-1, keepdims=True))
    return exp/exp.sum(axis=-1, keepdims=True)


def fit_fisher(z, j, rng, cfg):
    p = probability(z)
    mean_grad = np.einsum("nc,ncw->nw", p, j)
    centered = j-mean_grad[:,None,:]
    factor = (np.sqrt(p)[...,None]*centered).reshape(-1,j.shape[-1]) / np.sqrt(len(j))
    fisher = (np.einsum("nc,ncw,ncv->wv", p,j,j) - mean_grad.T @ mean_grad) / len(j)
    probe = rng.standard_normal((j.shape[-1], 8))
    exact = fisher @ probe
    relative = float(np.linalg.norm(factor.T @ (factor @ probe)-exact) / max(np.linalg.norm(exact), 1e-15))
    require(relative <= cfg["factor_relative_error"], "Centered-factor products differ from covariance")
    values, vectors = np.linalg.eigh((fisher+fisher.T)/2)
    eig = values[::-1]
    basis = vectors[:, -4:][:,::-1].copy()
    signs = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(4)])
    basis *= signs
    random, _ = np.linalg.qr(rng.standard_normal(basis.shape))
    gap = float(eig[3]-eig[4])
    return {"factor_relative_error": relative, "first_five_eigenvalues": eig[:5].tolist(),
            "rank4_gap": gap, "rank4_identified": bool(eig[0] > 0 and gap > cfg["fisher_rank4_gap_fraction_of_top"]*eig[0])}, basis, random


def seeded(plan, *values):
    return np.random.default_rng(np.random.SeedSequence([plan["interventions"]["direction_seed"], *values]))


def preflight(sources, plan, torch, visible):
    rows, _, _, _, _ = panel(plan, "fixture")
    cell = {}
    for arm in plan["fits"]["arm_order"]:
        net = make_model(sources, arm, SEEDS[0])
        h, z = capture(net, rows, visible, torch)
        flat = rows.reshape(-1,rows.shape[-1])
        observed = native_fidelity(net, h.reshape(-1,rows.shape[-1],48)[:BATCH],
                                   z.reshape(-1,8)[:BATCH], flat[:BATCH], visible, torch)
        require(observed <= plan["fidelity"]["whole_model_and_patch_max_error"], "Synthetic native-decode replay differs")
        raw, j = jacobian(net, h[:4,0,0], visible, torch)
        direction = unit(seeded(plan, 88).standard_normal((len(raw),48)), 1e-7)[0]
        radius = plan["fidelity"]["derivative_direction_radius"]
        more, less = finite(net, h[:4,0,0], direction, radius, visible, torch)
        derivative = np.einsum("ncw,nw->nc", j, direction)
        error = float(np.max(np.abs((more-less)/(2*radius)-derivative)))
        require(error <= plan["fidelity"]["frozen_small_direction_max_abs_error"], "Synthetic finite difference differs")
        fit, f, random = fit_fisher(raw,j,seeded(plan, 89),plan["fidelity"])
        require(np.allclose(f.T @ f, np.eye(4), atol=1e-12)
                and np.allclose(random.T @ random, np.eye(4), atol=1e-12), "Synthetic bases are not orthonormal")
        cell[arm] = {"whole_model_max_error": observed, "directional_derivative_max_error": error,
                     "factor_relative_error": fit["factor_relative_error"]}
    return {"passes": True, "checkpoint_bytes_opened": False, "checks": cell}


def check_time(deadline):
    require(process_time() <= deadline, "Registered 180 process-second budget exhausted")


def load_checkpoint(sources, arm, seed, path):
    torch = sources[2].torch
    net = make_model(sources, arm, seed)
    pinned = torch.load(path, map_location="cpu", weights_only=True)
    require(pinned["step"] == 1024, "Checkpoint age differs")
    net.load_state_dict(pinned["model"], strict=True)
    return net


def edit_units(h, plan):
    original = h[:, :, 0, -1].double().numpy()
    amended = h[:, :, 1:, -1].double().numpy()
    return unit(amended-original[:,:,None,:], plan["fidelity"]["active_query_edit_norm_floor"])


def run_probes(sources, phase, plan, paths, visible, torch, deadline):
    rows, _, _, _, lags = phase
    family = lags // 2
    cells = {}
    directions = {}
    for ai, arm in enumerate(plan["fits"]["arm_order"]):
        for seed in plan["fits"]["seeds"]:
            check_time(deadline)
            name = f"{arm}-{seed}"
            net = load_checkpoint(sources, arm, seed, paths[name])
            h, z = capture(net, rows, visible, torch)
            require(np.isfinite(z).all(), "Probe contains invalid logits")
            flat = rows.reshape(-1,rows.shape[-1])
            error = native_fidelity(net,h.reshape(-1,rows.shape[-1],48)[:BATCH],
                                    z.reshape(-1,8)[:BATCH],flat[:BATCH],visible,torch)
            require(error <= plan["fidelity"]["whole_model_and_patch_max_error"], "Frozen native replay differs")
            _, _, availability = edit_units(h, plan)
            by_family = np.asarray([availability[family==group].mean(axis=0) for group in range(4)])
            require(np.all(by_family >= plan["fidelity"]["min_active_fraction_per_family"]),
                    "A probe family lacks a stable active query direction")
            fits = []
            for code in range(2):
                raw, j = jacobian(net, h[:,code,0], visible, torch)
                eps = plan["fidelity"]["derivative_direction_radius"]
                rng = seeded(plan, seed, ai, code, 20)
                perturb = unit(rng.standard_normal((8,48)),1e-7)[0]
                positive, negative = finite(net,h[:8,code,0],perturb,eps,visible,torch)
                quantitative = float(np.max(np.abs((positive-negative)/(2*eps)
                                                  -np.einsum("ncw,nw->nc",j[:8],perturb))))
                require(quantitative <= plan["fidelity"]["frozen_small_direction_max_abs_error"],
                        "Frozen model directional finite difference differs")
                summary, basis, control = fit_fisher(raw,j,rng,plan["fidelity"])
                fits.append(summary | {"finite_difference_max_error": quantitative})
                directions[f"{name}-{CODES[code]}"] = np.stack((basis,control))
            cells[name] = {"fisher": dict(zip(CODES,fits,strict=True)),
                           "native_replay_max_error": error, "active_fraction_by_family_code_site": by_family.tolist()}
            del h, net
    return cells, directions


def graph_diagnostics(net, h, z, before, after, subset, visible, torch, tolerance):
    report = {}
    for code, name in enumerate(CODES):
        base = h[subset,code,0]
        edited = h[subset,code,code+1]
        with torch.inference_mode():
            query = base.clone()
            query[:,-1] = edited[:,-1]
            prefix = edited.clone()
            prefix[:,-1] = base[:,-1]
        read = {key: output(net,value,visible,torch) for key,value in
                (("baseline",base),("query",query),("prefix",prefix),("full",edited))}
        expected_base, expected_edit = z[subset,code,0], z[subset,code,code+1]
        error = float(max(np.max(abs(read["baseline"]-expected_base)),np.max(abs(read["full"]-expected_edit))))
        require(error <= tolerance, "Exact native or edited-state replay differs")
        a,b = before[subset,code],after[subset,code]
        scores = {key: margin(value,a,b)-margin(expected_base,a,b) for key,value in read.items() if key!="baseline"}
        scores["interaction"] = scores["full"] - scores["query"] - scores["prefix"]
        report[name] = {**scores, "replay_max_error": error}
    return report


def cross(net, h, edits, before, after, radius, cfg, visible, torch):
    result = np.zeros((len(h),2,2,2), dtype=float)
    for recipient in range(2):
        for donor in range(2):
            for site in range(2):
                u = edits[:,donor,site]
                norm = np.linalg.norm(radius*u, axis=1)
                require(np.all(np.minimum(np.abs(norm), np.abs(norm-radius)) <= cfg["norm_radius_absolute_tolerance"]),
                        "Normalized donor displacements differ in radius")
                plus,minus = finite(net,h[:,recipient,0],u,radius,visible,torch)
                result[:,recipient,donor,site] = margin((plus-minus)/2,before[:,site],after[:,site])
    return result


def selectivity(values):
    # Last axis is the physically edited site. The donor's code designates its true site.
    return np.stack((values[:,:,0,0]-values[:,:,0,1],
                     values[:,:,1,1]-values[:,:,1,0]),axis=-1)


def fisher_endpoint(net, h, base_scores, y, bases, subset, radius, visible, torch):
    p = probability(base_scores[subset])
    log_p = np.log(p)
    anchors = np.arange(len(subset))
    out = []
    for basis in bases:
        kl, nll = [], []
        for vector in basis.T:
            shifted = finite(net,h[subset],np.broadcast_to(vector,(len(subset),48)).copy(),radius,visible,torch)
            for z in shifted:
                changed = np.log(probability(z))
                kl.append(np.sum(p*(log_p-changed),axis=1))
                nll.append(log_p[anchors,y[subset]] - changed[anchors,y[subset]])
        out.append({"predictive_kl":np.mean(kl,axis=0),"gold_nll":np.mean(nll,axis=0)})
    return out


def endpoints(net, confirm, plan, seed, directions, visible, torch):
    rows,before,after,_,lags = confirm
    h,z = capture(net,rows,visible,torch)
    require(np.isfinite(z).all(), "Confirmation contains invalid logits")
    edits,norm,active = edit_units(h,plan)
    cfg=plan["fidelity"]
    inter=plan["interventions"]
    radius=inter["radius"]
    subset=np.concatenate([np.flatnonzero(lags==i)[:inter["patch_subset_per_delay"]] for i in range(8)])
    pair = selectivity(cross(net,h,edits,before,after,radius,cfg,visible,torch))
    half = selectivity(cross(net,h[subset],edits[subset],before[subset],after[subset],
                             inter["diagnostic_radius"],cfg,visible,torch))
    rand,_,_ = unit(seeded(plan,seed,91).standard_normal((len(rows),48)),1e-7)
    require(np.max(abs(np.linalg.norm(radius*rand,axis=1)-radius)) <= cfg["norm_radius_absolute_tolerance"],
            "Random control norm differs")
    base=z[:,:,0]
    row=np.arange(len(rows))
    actual = np.zeros((len(rows),2,2))
    clean = np.argmax(base,axis=-1)==before
    double = np.zeros_like(clean)
    sham = np.zeros_like(clean)
    random = np.zeros((len(rows),2))
    for code in range(2):
        for site in range(2):
            a,b = before[:,site],after[:,site]
            actual[:,code,site] = margin(z[:,code,site+1]-base[:,code],a,b)
        double[:,code] = clean[:,code] & (z[:,code,code+1].argmax(-1)==after[:,code])
        sham[:,code] = clean[:,code] & (z[:,code,2-code].argmax(-1)==before[:,code])
        plus,minus=finite(net,h[:,code,0],rand,radius,visible,torch)
        diff=(plus-minus)/2
        random[:,code]=margin(diff,before[:,code],after[:,code])-margin(diff,before[:,1-code],after[:,1-code])
    true_sham=np.stack((actual[:,0,0]-actual[:,0,1],actual[:,1,1]-actual[:,1,0]),axis=1)
    flat = rows.reshape(-1,rows.shape[-1])
    baseline_error = native_fidelity(net,h.reshape(-1,rows.shape[-1],48)[:BATCH],
                                     z.reshape(-1,8)[:BATCH],flat[:BATCH],visible,torch)
    require(baseline_error<=cfg["whole_model_and_patch_max_error"], "Confirmation inherited baseline differs")
    patch=graph_diagnostics(net,h,z,before,after,subset,visible,torch,cfg["whole_model_and_patch_max_error"])
    fisher=dict(zip(CODES,(fisher_endpoint(net,h[:,code,0],base[:,code],before[:,code],directions[code],
                                          subset,radius,visible,torch) for code in range(2)),strict=True))
    return {"clean":clean,"mirrored":double,"sham_preservation":sham,"true_sham":true_sham,
            "cross":pair,"half":half,"random":random,"active":active,"norm":norm,
            "patch":patch,"fisher":fisher,"half_radius_indices":subset,"baseline_error":baseline_error}


def bootstrap(plan, size_per_lag, discriminator=0):
    setup = plan["statistics"]
    rng = np.random.default_rng(np.random.SeedSequence([setup["bootstrap_seed"],discriminator]))
    draws = setup["draws"]
    episode = np.concatenate([rng.multinomial(size_per_lag, np.full(size_per_lag,1/size_per_lag),size=draws)
                              for _ in range(8)],axis=1)/(8*size_per_lag)
    fit = rng.multinomial(len(SEEDS), np.full(len(SEEDS),1/len(SEEDS)),size=draws)/len(SEEDS)
    return episode,fit


def interval(values, boot, adjusted=False):
    episode, fit = boot
    values = np.asarray(values,dtype=float)
    require(values.shape == (len(SEEDS),episode.shape[1]) and np.isfinite(values).all(),
            "Paired estimand has incomplete seed or canvas coverage")
    draws = (episode @ values.T * fit).sum(axis=1)
    bound = np.quantile(draws, (0.025,0.975)).tolist()
    row = {"mean":float(values.mean()),"paired95":bound,"per_seed":values.mean(axis=1).tolist()}
    if adjusted:
        row["paired97_5"] = np.quantile(draws, (0.0125,0.9875)).tolist()
    return row


def controls(rows, n_probe):
    return np.asarray([row[n_probe] for row in rows], dtype=np.float64)


def interpret(metrics, plan):
    stats = plan["statistics"]
    minimum = stats["localization_min_logits"]
    eq = stats["equivalence_halfwidth_logits"]
    native = metrics["clean_known"]["mean"] >= stats["rotary_native_min"]
    pair = metrics["clean_known_minus_novel"]
    evidence = metrics["natural_selectivity_known_minus_novel"]
    random = metrics["diagonal_structured_minus_random"]
    gap = pair["mean"] >= stats["known_minus_novel_native_min"] and pair["paired95"][0] > 0
    edit = evidence["mean"] >= stats["known_minus_novel_natural_target_selectivity_min_logits"] and evidence["paired95"][0] > 0
    structured = random["mean"] > 0 and random["paired95"][0] > 0
    donor, reader = (metrics[name] for name in ("donor_main_known_minus_novel","recipient_main_known_minus_novel"))

    def positive(effect):
        return (effect["mean"] >= minimum and effect["paired97_5"][0] > 0
                and sum(value > 0 for value in effect["per_seed"]) >= stats["minimum_positive_fit_seeds"])

    def equivalent(effect):
        low,high=effect["paired97_5"]
        return low>=-eq and high<=eq

    admitted = native and gap and edit and structured
    interaction = abs(metrics["donor_recipient_interaction"]["mean"]) > stats["interaction_max_logits"]
    if not admitted:
        status="not-admitted"
    elif positive(donor) and positive(reader):
        status="mixed-main-effects"
    elif interaction:
        status="nonadditive-donor-recipient-compatibility"
    elif positive(donor) and equivalent(reader):
        status="donor-selective"
    elif positive(reader) and equivalent(donor):
        status="recipient-selective"
    else:
        status="indeterminate"
    return {"classification":status,"localization_admitted":bool(admitted),
            "known_accuracy_floor":bool(native),"fresh_clean_gap_gate":bool(gap),
            "fresh_causal_edit_gap_gate":bool(edit),"matched_structured_random_gate":bool(structured),
            "donor_effect_pass":bool(positive(donor)),"recipient_effect_pass":bool(positive(reader)),
            "donor_effect_equivalent":bool(equivalent(donor)),"recipient_effect_equivalent":bool(equivalent(reader)),
            "material_interaction":bool(interaction)}


def summaries(plan, cells, probes):
    entire=bootstrap(plan,plan["panels"]["confirm_per_delay"])
    short=bootstrap(plan,plan["interventions"]["patch_subset_per_delay"],1)
    aggregate={}
    for arm, rows in cells.items():
        main = {}
        for name in ("clean","mirrored","sham_preservation","true_sham","random"):
            values=controls(rows,name)
            label="natural_selectivity" if name=="true_sham" else name
            for code,desc in enumerate(CODES):
                main[f"{label}_{desc}"]=interval(values[:,:,code],entire)
            main[f"{label}_known_minus_novel"]=interval(values[:,:,0]-values[:,:,1],entire)
        crossed=controls(rows,"cross")
        for ri,rc in enumerate(CODES):
            for di,dc in enumerate(CODES):
                main[f"recipient_{rc}_donor_{dc}"]=interval(crossed[:,:,ri,di],entire)
        donor=crossed[:,:,:,0].mean(axis=-1)-crossed[:,:,:,1].mean(axis=-1)
        recipient=crossed[:,:,0,:].mean(axis=-1)-crossed[:,:,1,:].mean(axis=-1)
        interaction=crossed[:,:,0,0]-crossed[:,:,0,1]-crossed[:,:,1,0]+crossed[:,:,1,1]
        main["donor_main_known_minus_novel"]=interval(donor,entire,True)
        main["recipient_main_known_minus_novel"]=interval(recipient,entire,True)
        main["donor_recipient_interaction"]=interval(interaction,entire)
        diagonal=np.stack((crossed[:,:,0,0],crossed[:,:,1,1]),axis=-1)
        main["diagonal_structured_minus_random"]=interval((diagonal-controls(rows,"random")).mean(axis=-1),entire)
        patch={}
        val={}
        for code in CODES:
            patch[code]={name:interval(np.asarray([row["patch"][code][name] for row in rows]),short)
                         for name in ("query","prefix","full","interaction")}
            patch[code]["max_replay_error"]=max(row["patch"][code]["replay_max_error"] for row in rows)
            val[code]={"probe_rank4_identified_by_seed":[probes[f"{arm}-{seed}"]["fisher"][code]["rank4_identified"]
                                                         for seed in SEEDS]}
            val[code]["all_probe_boundaries_resolved"]=all(val[code]["probe_rank4_identified_by_seed"])
            for endpoint in ("predictive_kl","gold_nll"):
                f,r = [np.asarray([row["fisher"][code][j][endpoint] for row in rows]) for j in range(2)]
                val[code][endpoint]={"fisher":interval(f,short),"matched_random":interval(r,short),
                                      "fisher_minus_random":interval(f-r,short)}
        subset=rows[0]["half_radius_indices"]
        half=controls(rows,"half")
        radius_error = np.linalg.norm(2*half-crossed[:,subset],axis=(-1,-2))
        norm=controls(rows,"norm")
        amp={"observations_per_code_site":int(norm.shape[0]*norm.shape[1]),
             "mean_by_donor_code_site":norm.mean(axis=(0,1)).tolist(),
             "available_fraction_by_donor_code_site":controls(rows,"active").mean(axis=(0,1)).tolist()}
        aggregate[arm]={"main":main,"decision":interpret(main,plan),"actual_state_patches":patch,
                        "fisher_endpoint":val,"raw_query_edit_amplitude":amp,
                        "radius_check":{"mean_pointwise_2x_half_minus_full_matrix_l2":float(radius_error.mean()),
                                        "max_pointwise_2x_half_minus_full_matrix_l2":float(radius_error.max())},
                        "max_native_replay_error":max(row["baseline_error"] for row in rows)}
    return aggregate


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for field in ("original","geometry","work"):
        parser.add_argument(f"--{field}",type=Path,required=True)
    args=parser.parse_args()
    begin,cpu=perf_counter(),process_time()
    require(sha(PROTOCOL)==PROTOCOL_SHA256,"Prospective protocol differs")
    plan=read(PROTOCOL)
    require(tuple(plan["fits"]["seeds"])==SEEDS,"Paired seed roster differs")
    args.work.mkdir(mode=0o700)
    sources=load_sources(args,plan)
    torch=sources[2].torch
    width=plan["panels"]["width"]
    visible=torch.ones((width,width),dtype=torch.bool).triu(1)
    fidelity=preflight(sources,plan,torch,visible)
    save(args.work/"preflight.json",fidelity | {"protocol_sha256":sha(PROTOCOL),
         "code_sha256":sha(Path(__file__)),"checked_before_any_checkpoint_bytes":True})
    print("Synthetic causal edit, native replay, finite-difference, and operator gates passed",flush=True)

    deadline=cpu+plan["cost"]["max_process_seconds"]
    paths=admission(args.original/"locked-v1",plan)
    probe=panel(plan,"probe")
    probe_summary,directions=run_probes(sources,probe,plan,paths,visible,torch,deadline)
    pin=args.work/"private-probe-directions.npz"
    with pin.open("xb") as output:
        np.savez(output,**directions)
    dump=args.work/"probe-seal.json"
    save(dump,{"probe_array_sha256":array_pin(*probe),"direction_archive_sha256":sha(pin),
               "probe_family_grid":[2,2,2,2],"all_probe_family_gates_passed":True,
               "probe_diagnostics":probe_summary,"confirmation_generated":False,
               "preflight_sha256":sha(args.work/"preflight.json")})
    require(read(dump)["direction_archive_sha256"]==sha(pin),"Probe direction seal differs")
    print("All four probe families and 12 Fisher/random direction pairs sealed before confirmation",flush=True)

    confirm=panel(plan,"confirm")
    verify=split_fidelity(probe,confirm,plan,sources[0],sources[1])
    save(args.work/"confirm-seal.json",verify | {"confirmation_array_sha256":array_pin(*confirm),
                                                "probe_seal_sha256":sha(dump)})
    values={}
    for arm in plan["fits"]["arm_order"]:
        values[arm]=[]
        for seed in plan["fits"]["seeds"]:
            check_time(deadline)
            key=f"{arm}-{seed}"
            model=load_checkpoint(sources,arm,seed,paths[key])
            result=endpoints(model,confirm,plan,seed,[directions[f"{key}-{code}"] for code in CODES],visible,torch)
            values[arm].append(result)
            print("Scored",key,flush=True)
    check_time(deadline)
    report=summaries(plan,values,probe_summary)
    committed={"classification_scope":"Frozen block-one final-query tap, eight fixed width-80 code mappings.",
               "protocol_sha256":sha(PROTOCOL),"code_sha256":sha(Path(__file__)),
               "probe_seal_sha256":sha(dump),"confirm_seal_sha256":sha(args.work/"confirm-seal.json"),
               "confirm_canvases":len(confirm[0]),"probe_canvases":len(probe[0]),
               "fits":report,"elapsed_seconds":perf_counter()-begin,"process_seconds":process_time()-cpu}
    save(args.work/"aggregate.json",committed)
    print({key:item["decision"] for key,item in report.items()},flush=True)


if __name__=="__main__":
    main()
