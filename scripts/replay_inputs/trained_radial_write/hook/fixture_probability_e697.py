"""Independent guarded-stock, energy-drop, same-key refit and affine-null replay."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from attention_e697 import audit_lifted_scores, capture, continue_head, same_bits
from probability_e697 import continue_probabilities


def rejected(function, reason):
    try:
        function()
    except ValueError as error:
        assert reason in str(error)
    else:
        raise AssertionError("bad input reached continuing model")


def physical_check(state, fresh, p, effective_values):
    assert same_bits(fresh.issued_probabilities, p)
    assert same_bits(fresh.issued_values, effective_values)
    direct = torch.bmm(p.double()[:, None], effective_values.double())[:, 0]
    independent_error = (direct - fresh.issued_head.double()).abs().amax(dim=1)
    # Scalar FP32 products with at most sequence-length-many additions have
    # a conservative relative-to-absolute sum envelope on this fixture.
    terms = p.shape[1] * 2 + 1
    scaled_roundoff = terms * 2.0 ** -24
    absolute_dot = torch.bmm(p.double().abs()[:, None], effective_values.double().abs())[:, 0]
    envelope = (scaled_roundoff / (1.0 - scaled_roundoff)) * absolute_dot.amax(dim=1)
    assert bool((independent_error <= envelope).all())
    scale64 = terms * 2.0 ** -53
    envelope64 = 2.0 * (scale64 / (1.0 - scale64)) * absolute_dot.amax(dim=1)
    assert bool(((independent_error - fresh.max_lifted_write_error).abs() <= envelope64).all())
    assert same_bits(fresh.issued_probability_mass, p.double().sum(dim=-1))
    assert same_bits(fresh.original_probability_mass, state.probabilities.double().sum(dim=-1))
    assert fresh.traced_fp32_contraction and fresh.exact_offband_context and fresh.exact_offrow_residual
    # Reissue only the observed head words through the separate sealed Delta path.
    resumed = continue_head(state, fresh.issued_head.double() - state.head_write.double())
    assert same_bits(resumed.logits, fresh.logits)
    assert same_bits(resumed.pre_output_context, fresh.pre_output_context)
    assert same_bits(resumed.post_attention_residual, fresh.post_attention_residual)
    return float(independent_error.max())


def prepared_arms(state, fit_fixed_keys):
    score = audit_lifted_scores(state)
    mask = state.allowed
    mass = state.probabilities.double().sum(dim=1)
    no_energy = ((score.scores - score.key_energy).masked_fill(~mask, -torch.inf).softmax(-1)
                 * mass[:, None]).float()
    refit = torch.zeros_like(state.probabilities)
    override = state.values.clone()
    kl = []
    for i in range(len(refit)):
        visible = mask[i]
        keys = state.prepared_keys[i, visible].double().numpy()
        v = state.values[i, visible].double().numpy()
        teacher = state.probabilities[i, visible].double().numpy() / float(mass[i])
        outcome = fit_fixed_keys(keys, teacher, v)
        refit[i, visible] = torch.from_numpy(outcome.r * float(mass[i])).float()
        affine = np.column_stack((np.ones(len(keys), dtype=np.float64), keys))
        # Independent least-squares witness for the affine-channel projection.
        projected = affine @ np.linalg.lstsq(affine, v, rcond=None)[0]
        assert np.max(np.abs(projected - (v - outcome.value_residual))) < 2e-13
        override[i, visible] = torch.from_numpy(projected).float()
        kl.append(outcome.native_kl)
    return no_energy, refit, override, kl


def stock_logits(model, raw, guard):
    return guard.GuardDecoder(model, "hard_clock_and_rank").eval()(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--numeric", type=Path, default=Path(__file__).resolve().parents[1] / "numeric")
    args = parser.parse_args()
    sys.path[:0] = [str(args.repo), str(args.repo / "scripts"), str(args.numeric)]
    import run_kam_bitemporal_decoder as decoder
    from run_kam_bitemporal_noise import generate
    import run_kam_typed_clock_guard as guard
    from project_e697 import fit_fixed_keys

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    scene = generate(697341, 16, 128, "mixed", "cpu")
    order = decoder.record_order(16, 128, 697489, "cpu")
    raw, _, _ = decoder.encode(scene, order, hide_query_clock=True)
    tokens, positions = guard.guarded_tokens(raw, ranked=True)
    assert int(positions.min()) >= 32 and torch.unique(positions).numel() > 1
    with torch.inference_mode():
        radial = decoder.make_decoder("radial_without_position", 697597, "cpu").eval()
        radial.blocks[-1].context.score.raw_metric[0].copy_(torch.linspace(-1.25, 1.5, 16))
        state = capture(radial, tokens, positions)
        assert same_bits(state.stock_logits, stock_logits(radial, raw, guard))
        no_energy, refit, affine_values, kl = prepared_arms(state, fit_fixed_keys)
        native = continue_probabilities(state, state.probabilities.clone())
        dropped = continue_probabilities(state, no_energy)
        fitted = continue_probabilities(state, refit)
        affine_native = continue_probabilities(state, state.probabilities, values_override=affine_values)
        affine_fit = continue_probabilities(state, refit, values_override=affine_values)
        affine_identity = continue_probabilities(state, state.probabilities, values_override=state.values)
        arms = {
            "native": (native, state.probabilities, state.values),
            "no_energy": (dropped, no_energy, state.values),
            "refit": (fitted, refit, state.values),
            "affine_native": (affine_native, state.probabilities, affine_values),
            "affine_refit": (affine_fit, refit, affine_values),
            "affine_identity": (affine_identity, state.probabilities, state.values),
        }
        errors = {name: physical_check(state, *data) for name, data in arms.items()}
        assert native.native_clone and affine_identity.native_clone
        assert same_bits(native.logits, state.stock_logits) and same_bits(affine_identity.logits, native.logits)
        assert same_bits(affine_native.native_value_head, native.issued_head)
        assert same_bits(affine_fit.native_value_head, fitted.issued_head)
        assert not same_bits(affine_native.issued_head, native.issued_head)
        residual = float((native.issued_head - fitted.issued_head).abs().max())
        affine_error = float((affine_native.issued_head - affine_fit.issued_head).abs().max())
        assert residual > 1e-4 and affine_error < 0.01 * residual, (residual, affine_error)
        assert not same_bits(dropped.logits, fitted.logits)
        assert not same_bits(native.logits, fitted.logits)
        assert same_bits(state.stock_logits, stock_logits(radial, raw, guard))
        lifted = audit_lifted_scores(state).probabilities * native.original_probability_mass[:, None]
        lifted_rescue = continue_probabilities(state, lifted.float())

        # Mixed cloned/edited rows use the same B16 operator and retain bit-exact zero requests.
        mixed_rows = refit.clone()
        mixed_rows[::2] = state.probabilities[::2]
        mixed = continue_probabilities(state, mixed_rows)
        assert int(mixed.exact_clone_rows.sum()) == 8
        assert same_bits(mixed.logits[::2], state.stock_logits[::2])
        assert same_bits(mixed.logits[1::2], fitted.logits[1::2])

        bad_mask = refit.clone()
        bad_mask[0, positions[0] + 1] = 1e-5
        bad_allowed = refit.clone()
        bad_allowed[0, 0] = 0.0
        rejected(lambda: continue_probabilities(state, bad_mask), "masked probability")
        rejected(lambda: continue_probabilities(state, bad_allowed), "nonpositive unmasked")
        rejected(lambda: continue_probabilities(state, refit.double()), "FP32")
        rejected(lambda: continue_probabilities(state, refit, values_override=affine_values[:, :-1]), "values_override")
        bf16 = capture(radial, tokens, positions, autocast_bf16=True)
        rejected(lambda: continue_probabilities(bf16, refit), "eager FP32")
        dot = decoder.make_decoder("dot_without_position", 697597, "cpu").eval()
        dot_state = capture(dot, tokens, positions)
        dot_native = continue_probabilities(dot_state, dot_state.probabilities)
        dot_rows = dot_state.probabilities.clone()
        transfer = dot_rows[:, 0] / 2
        dot_rows[:, 0] -= transfer
        dot_rows[:, 1] += transfer
        dot_edit = continue_probabilities(dot_state, dot_rows)
        assert dot_native.native_clone and not same_bits(dot_native.logits, dot_edit.logits)
        errors["dot_edit"] = physical_check(dot_state, dot_edit, dot_rows, dot_state.values)

    print(json.dumps({
        "scope": "generated constructor weights and generated carriers",
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "rows": 16, "physical_width": 257, "strict_clone_bits_frozen": True,
        "verified_per_arm_max_lifted_contraction_error": errors,
        "radial_native_refit_max_component": residual,
        "affine_native_refit_max_component": affine_error,
        "positive_radial_KL_rows": sum(x > 0 for x in kl),
        "lifted_rescue_identical_probability_rows": int(lifted_rescue.exact_clone_rows.sum()),
        "lifted_rescue_identical_head_rows": int(lifted_rescue.exact_unchanged_head_rows.sum()),
        "lifted_rescue_identical_logit_rows": sum(same_bits(a, b) for a, b in zip(lifted_rescue.logits, state.stock_logits, strict=True)),
        "lifted_rescue_max_absolute_logit_error": float((lifted_rescue.logits - state.stock_logits).abs().max()),
        "mixed_native_clone_rows": 8, "bad_invocations_rejected": 5,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
