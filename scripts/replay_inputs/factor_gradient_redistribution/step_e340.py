"""Prospective differentiable E340 step adapter for the exact E320 engine."""
from dataclasses import dataclass

from balance_e340 import ARMS, Gram, agree, choose
from source_e340 import need


@dataclass(frozen=True)
class PreparedStep:
    loss: object
    scalar_loss: object
    native_auxiliary_loss: object
    selected_auxiliary_loss: object
    block_losses: tuple
    decision: object
    realized_auxiliary_norm: float
    offpath_vjp_count: int
    audited_prior_unused: object


def _vector(torch, objective, params):
    # autograd.grad is an observational VJP. It does not write .grad.
    values = torch.autograd.grad(objective, params, retain_graph=True, create_graph=False,
                                 allow_unused=True, materialize_grads=False)
    return torch.cat([torch.zeros_like(p, dtype=torch.float64).reshape(-1) if g is None
                      else g.detach().double().reshape(-1) for p, g in zip(params, values)])


def _assert_offpath(torch, params, before):
    for p, (old_version, old_grad) in zip(params, before):
        need(p._version == old_version and
             (p.grad is None if old_grad is None else p.grad is not None and torch.equal(p.grad, old_grad)),
             "measurement_changed_a_parameter_or_persistent_grad")


def prepare(model, inherited_predictor, x, y, teacher, module, arm, plan, *, audit_offpath=False):
    """Build a one-forward ordinary autograd objective and detached diagnostics."""
    import torch

    need(arm in ARMS and plan["training_law"]["teacher_weight"] == .25, "E340_arm_or_weight_changed")
    spec = plan["instrument"]
    pred, feature, cholesky_info = inherited_predictor(model, x, y, module)
    need(pred.dtype == torch.float32 and feature.dtype == teacher.dtype == torch.float32
         and feature.shape == teacher.shape and feature.shape[-1] == 4
         and not bool(cholesky_info.ne(0).any()), "inherited_prefix_predictor_invalid")
    scalar = (pred - y).square().mean()
    diff = (feature - teacher).square()
    native = diff.sum(-1).mean()
    factors = (diff[..., :2].sum(-1).mean(), diff[..., 2:].sum(-1).mean())
    params = tuple(parameter for parameter in model.encoder.parameters() if parameter.requires_grad)
    need(params and model.prior.requires_grad and all(parameter is not model.prior for parameter in params),
         "shared_encoder_or_prior_parameters_changed")
    recorded = params + (model.prior,)
    before = tuple((p._version, p.grad.detach().clone() if p.grad is not None else None)
                   for p in recorded) if audit_offpath else None
    g0, g1 = (_vector(torch, loss, params) for loss in factors)
    reference = _vector(torch, native, params)
    values = torch.stack((g0.dot(g0), g0.dot(g1), g1.dot(g1), reference.norm())).tolist()
    gram = Gram(*values)
    decision = choose(gram, spec)
    weights = decision.for_arm(arm)
    applied, realized, count = native, gram.reference_norm, 3
    if weights is not None:
        # Python scalar weights are deliberately detached. Verify the norm of
        # the actual FP32 reduction/backprop before using this exact expression.
        applied = weights[0] * factors[0] + weights[1] * factors[1]
        realized = _vector(torch, applied, params).norm().item()
        count += 1
        need(agree(realized, gram.reference_norm, spec), "actual_weighted_aux_gradient_norm_changed")
    prior_unused = None
    if audit_offpath:
        (prior_grad,) = torch.autograd.grad(applied, (model.prior,), retain_graph=True,
                                           allow_unused=True, materialize_grads=False)
        count += 1
        prior_unused = prior_grad is None
        need(prior_unused, "auxiliary_path_updated_prior")
        _assert_offpath(torch, recorded, before)
    objective = scalar + plan["training_law"]["teacher_weight"] * applied
    need(bool(torch.isfinite(objective).item()), "nonfinite_registered_objective")
    return PreparedStep(objective, scalar, native, applied, factors, decision, realized, count, prior_unused)


def train_step(model, inherited_predictor, optimizer, batch, module, arm, plan, counters, *,
               audit_offpath=False):
    """Use inherited optimizer semantics; record a decision only after a real update."""
    optimizer.zero_grad(set_to_none=True)
    prepared = prepare(model, inherited_predictor, *batch, module, arm, plan, audit_offpath=audit_offpath)
    prepared.loss.backward()
    optimizer.step()
    counters.add(prepared.decision, arm)
    return prepared


def build_generated_tapes(archived_source, module, archived_cfg, geometry, plan, scope, seed):
    """Calls E320's exact laws with E340-only support/domain, no held entry point."""
    import torch

    config = {**archived_cfg, "stream_domain": plan["source_domain"]}
    shape = (plan["batch_episodes"], plan["episode_length"])
    need(shape == (archived_cfg["batch_episodes"], archived_cfg["episode_length"]) == (12, 24),
         "inherited_tape_geometry_changed")
    fit_law = {key: plan["training_law"][key] for key in ("coefficient_sd", "noise_sd")}
    if scope == "fit":
        need(seed in plan["seeds"], "unregistered_fit_seed")
        support, episodes, parent_role = "fit_levels", plan["fit_updates"] * shape[0], "fit"
    elif scope == "generated_canary":
        need(seed == plan["generated_canary_seed"], "unregistered_generated_seed")
        adm = plan["admission"]
        support = "fit_levels"
        episodes = (adm["canary_warm_updates"] + adm["canary_timed_updates"]) * shape[0]
        parent_role = "fit"
    elif scope == "causal_development":
        need(seed == plan["causal_development_seed"], "unregistered_development_seed")
        support = "causal_development_levels"
        episodes, parent_role = plan["causal_development_episodes"], "development"
    else:
        raise ValueError("no_held_or_unregistered_tape_role")
    return archived_source._new_tape(config, module, torch.tensor(geometry[support], dtype=torch.long),
                                    scope, seed, episodes, **fit_law, role=parent_role)
