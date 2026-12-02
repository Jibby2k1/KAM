"""Localize factor-gradient alignment without altering the training trajectory."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
STUDY = "kam-e391-factor-gradient-alignment-v1"
PARENT = "aa6fd3feef558923be2f567cd02a1ecc39470fa3beead4b6c23a7e5ab966cecb"
FRESH = (391031, 391047, 391059, 391063, 391087)
GEOMETRY = ("raw-output", "encoder", "radial-encoder", "tangential-encoder")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_geometry(one, two):
    norms = (float(one.norm()), float(two.norm()))
    dot = float(one.dot(two))
    require(all(isfinite(value) for value in (*norms, dot)), "nonfinite vector geometry")
    cosine = dot/(norms[0]*norms[1]) if min(norms) > 1e-12 else None
    require(cosine is None or abs(cosine) <= 1 + 1e-9, "cosine overflow")
    return norms, dot, None if cosine is None else min(1., max(-1., cosine))


def radial_split(torch, raw, output):
    squares = raw.square().sum(-1, keepdim=True)
    denominator = torch.where(squares > 0, squares, 1.)
    radial = raw*((raw*output).sum(-1, keepdim=True)/denominator)
    return radial, output - radial


def lift(torch, anchor, batch, stock, context, operations, oracle, prior):
    x, y, teacher = batch
    params = tuple(p for p in anchor.encoder.parameters() if p.requires_grad)
    exact_direct = prior.offpath_gradients(torch, oracle, stock, anchor, batch, context, params)
    raw, feature, _prediction = oracle.feature_triplet(anchor, x, y, context.adaptive)
    _, _, _, outputs = operations.raw_vjps(raw, feature, teacher)
    decomposed = [radial_split(torch, raw.detach().double(), value.double()) for value in outputs]
    radial = tuple(operations.vector(raw, params, part[0].to(raw.dtype)) for part in decomposed)
    tangent = tuple(operations.vector(raw, params, part[1].to(raw.dtype)) for part in decomposed)
    actual = tuple(operations.vector(raw, params, value) for value in outputs)
    for reference, computed, radius, tangent_part in zip(exact_direct, actual, radial, tangent, strict=True):
        scale = 1e-10 + 2e-4 * float(reference.norm())
        require(float((computed-reference).norm()) <= scale and
                float((radius+tangent_part-reference).norm()) <= scale, "factor VJP or radial pullback mismatch")
    metrics = {saved: pair_geometry(*values) for saved, values in zip(GEOMETRY, (
        tuple(value.double().flatten() for value in outputs), exact_direct, radial, tangent), strict=True)}
    aa, bb, ab, ba = (float(left.dot(right)) for left, right in (
        (radial[0], radial[1]), (tangent[0], tangent[1]),
        (radial[0], tangent[1]), (tangent[0], radial[1])))
    exact_inner = metrics["encoder"][1]
    tolerance = 1e-10 + 4e-4 * (metrics["encoder"][0][0]*metrics["encoder"][0][1] + abs(aa)+abs(bb)+abs(ab)+abs(ba))
    require(abs(exact_inner - (aa+bb+ab+ba)) <= tolerance, "lifted inner product decomposition mismatch")
    normalization = max(metrics["encoder"][0][0]*metrics["encoder"][0][1], 1e-24)
    metrics["lifted_cosine_terms"] = [term/normalization for term in (aa,bb,ab,ba)]
    return exact_direct, metrics, raw.detach(), tuple(value.double().flatten() for value in outputs)


def aggregate(rows):
    details = {}
    for name in GEOMETRY:
        geometries = [row[name] for row in rows]
        values = [item[2] for item in geometries if item[2] is not None]
        details[name] = {
            "cosine_min_mean_max": [min(values), mean(values), max(values)] if values else None,
            "positive_at_least_095": sum(v >= .95 for v in values),
            "negative_at_most_minus_095": sum(v <= -.95 for v in values),
            "strict_interior": sum(abs(v) < .95 for v in values),
            "vanishing": len(rows)-len(values),
            "mean_gradient_norms": [mean(item[0][index] for item in geometries) for index in range(2)],
            "mean_gradient_squared_norms": [mean(item[0][index]**2 for item in geometries) for index in range(2)],
        }
    is_high = lambda value: value is not None and abs(value) >= .95
    is_low = lambda value: value is not None and abs(value) < .95
    return {"states": len(rows), "geometry": details,
            "raw_interior_and_encoder_excluded": sum(is_low(r["raw-output"][2]) and is_high(r["encoder"][2]) for r in rows),
            "tangent_encoder_interior_and_encoder_excluded": sum(
                is_low(r["tangential-encoder"][2]) and is_high(r["encoder"][2]) for r in rows),
            "stock_alignment_mean_in_encoder_by_factor": [mean(r["stock_align"][i] for r in rows) for i in range(2)],
            "stock_alignment_mean_in_raw_by_factor": [mean(r["raw_stock_align"][i] for r in rows) for i in range(2)],
            "mean_lifted_cosine_terms_radial_radial_tangent_tangent_radial_tangent_tangent_radial": [
                mean(r["lifted_cosine_terms"][i] for r in rows) for i in range(4)]}


def run(args, torch, prior):
    start = perf_counter()
    oracle, parent, stock, context, runtime, operations, exact_opt = prior.inherit(args)
    from source_e340 import all_seed_values

    role_seeds = tuple(FRESH) + tuple(seed+1000 for seed in FRESH)
    require(len(set(role_seeds)) == 10 and set(role_seeds).isdisjoint(
        set(prior.SEEDS) | {seed+1000 for seed in prior.SEEDS} | {prior.FRESH_SEED} |
        all_seed_values([context.lock, context.inherited, context.model_plan])), "replication seed role overlaps")
    seen_inputs = set()
    reports = {}
    torch.cuda.reset_peak_memory_stats()
    for cohort, seeds, domain in (("original", prior.SEEDS, "kam-e386-current-update-tape-v1"),
                                  ("replication", FRESH, "kam-e391-new-current-update-tape-v1")):
        rows = []
        exclusions = Counter()
        for seed in seeds:
            tape, _receipt, identities = oracle.make_batches(context, seed+1000, domain, prior.WARM, prior.SAMPLES)
            require(len(identities) == 12*(prior.WARM+prior.SAMPLES) and
                    seen_inputs.isdisjoint(identities), "generated overlap")
            seen_inputs.update(identities)
            model = context.prior.model(context.model_plan, seed, args.arch, "cuda").train()
            optimizer = context.prior.optimize(context.model_plan, model, "cuda")
            for batch in tape[:prior.WARM]:
                oracle.same_step(model, optimizer, context, "native", batch, operations)
            for index, batch in enumerate(tape[prior.WARM:]):
                prior.check_envelope(context, start)
                gradients, metrics, raw, outputs = lift(torch, model, batch, stock, context, operations, oracle, prior)
                params = tuple(p for p in model.encoder.parameters() if p.requires_grad)
                pre = prior.flat(torch, params)
                clone, clone_opt = oracle.cloned(model, context, args.arch, optimizer)
                oracle.same_step(model, optimizer, context, "native", batch, operations)
                oracle.same_step(clone, clone_opt, context, "native", batch, operations)
                exact_opt(model, optimizer, clone, clone_opt, context.prior)
                displacement = prior.flat(torch, params)-pre
                metrics["stock_align"] = tuple(pair_geometry(v, displacement)[2] for v in gradients)
                with torch.no_grad():
                    post_raw, _, _ = oracle.feature_triplet(model, batch[0], batch[1], context.adaptive)
                raw_displacement = (post_raw.double()-raw.double()).flatten()
                metrics["raw_stock_align"] = tuple(pair_geometry(value, raw_displacement)[2] for value in outputs)
                require(all(v is not None for v in (*metrics["stock_align"], *metrics["raw_stock_align"])),
                        "stock alignment undefined")
                branch, _ = prior.finite_pairs(torch, gradients, displacement, (seed+3000)*20+index)
                exclusions[branch] += 1
                rows.append(metrics)
        require(len(rows) == len(seeds)*prior.SAMPLES, "missing registered state")
        if cohort == "original":
            require(exclusions == {"cosine-outside-range": 40}, "E386 absolute cosine exclusions failed exact replay")
        reports[cohort] = aggregate(rows) | {"e386_geometry_gate_counts": dict(exclusions)}
    prior.check_envelope(context, start)
    return parent.write(args.output, {"study": STUDY, "source_stage_sha256": args.stage_sha256,
                        "protocol_sha256": prior.sha(HERE/"PROSPECTIVE_E391.md"), "parent_stage_sha256": PARENT,
                        "architecture": args.arch, "runtime": runtime, "roles_identical_across_architectures": True,
                        "generated_source_episodes_distinct": True, "stock_clones_exact": 80,
                        "cohorts": reports, "application_s": perf_counter()-start,
                        "allocator": context.prior.memory("cuda"), "native_or_held_data_opened": False})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("e386-stage", "e374-stage", "e374-canary", "e376-safe", "e360-stage", "e349-stage",
                "e340-stage", "e337-stage", "e337-safe", "canary", "prepared", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--arch", choices=("K4-adaptive","T1-adaptive"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.e386_stage.resolve()))
    parent = import_module("run_e386")
    require(Path(parent.__file__).resolve() == args.e386_stage.resolve()/"run_e386.py", "E386 module shadowed")
    parent.pins(args.e386_stage, "E386_STAGE.sha256", PARENT)
    parent.pins(HERE, "E391_STAGE.sha256", args.stage_sha256)
    import torch

    print(run(args, torch, parent))
