"""Public generated tiny Llama RMSNorm and exact score-release fixtures."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from causal_e225 import ACTIVE, MODES
from common import require, write
from crossover import Decoder
from distal_geometry import build
from generated_fixture import TinyCpuStack
from normalizer_e232 import ARMS, exact, forward, gain, normalized, setup, suite
from probe import timing_rows
from score_e232 import historical_rows_exact, score_numpy
from rms_source_pin import STABLE_KEYS, source_audit, stable_source_fingerprints
from symmetric_edit import GRID, SIGNS, plan_edits


def generated(lock, limits):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(lock["b8_cohort_generated_seed"])
    config = LlamaConfig(vocab_size=160, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=64, num_hidden_layers=2, pad_token_id=0)
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).eval().to(torch.bfloat16)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(.51, 1.71, config.hidden_size).to(torch.bfloat16))
    model.requires_grad_(False)
    stack = TinyCpuStack(model, "pretrained")
    dec = Decoder(torch, model, stack, lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    shapes = ((64, 1), (96, 2), (128, 2), (192, 1))
    reports = {}
    low_amplitude_miss = False
    try:
        with torch.inference_mode():
            for i, (width, t) in enumerate(shapes):
                rows = timing_rows([(width+1-t, t)] * 8, lock["b8_cohort_generated_seed"] + i)
                b = build(torch, rows, width, 0, "cpu")
                outputs, metrics = suite(dec, b, limits)
                require(metrics["full_shape"] == [8, width] and metrics["target_steps"] == 8*t and
                        outputs["no_op"][MODES[0]] == dec.evaluate(b, MODES[0]),
                        "Original generated scalar and teacher-forced shape replay failed")
                low_amplitude_miss |= not metrics["all_numeric_gates"]
                reports[str(width)] = {"target_steps": metrics["target_steps"], "parity": metrics["parity_counts"]}
            _, trace = forward(dec, b, MODES[0])
            w = model.model.norm.weight
            legit = normalized(torch, trace.inputs, w, gain(torch, trace.inputs, model.model.norm.variance_epsilon))
            bad_gamma_order = (trace.inputs.float()*trace.old_gain*w.float()).to(torch.bfloat16)
            require(exact(torch, legit, trace.stock) and not exact(torch, legit, bad_gamma_order),
                    "Generated varied-gamma cast-order negative control failed")

            def corrupt_padding_or_other_nontarget(_mod, _ins, values):
                changed = values.clone()
                changed[0, 0, 0] += 1.
                return changed
            hook = model.model.norm.register_forward_hook(corrupt_padding_or_other_nontarget)
            try:
                try:
                    forward(dec, b, MODES[0])
                except ValueError as error:
                    require("Whole-tensor RMSNorm reconstruction" in str(error) and 0 not in b.target_positions.tolist(),
                            "Whole-tensor parity did not find the seeded non-target mutation")
                else:
                    raise AssertionError("Unexpected whole-tensor parity pass")
            finally:
                hook.remove()
    finally:
        stack.close()
    require(low_amplitude_miss, "Tiny random model did not exercise the realized BF16 numerical stop")
    anchor = torch.tensor([[2, 1, 3, 0], [1, -1, 2, 3]], dtype=torch.bfloat16)
    delta = torch.tensor([[.5, -.25, -.5, .25], [.25, .5, -.25, -.5]], dtype=torch.bfloat16)
    for scale in (1, 2):
        dyadic_grid = {g: (anchor + sign * delta) * scale for g, sign in zip(GRID, SIGNS, strict=True)}
        witness = plan_edits(torch, dyadic_grid, limits)
        require(witness.telemetry["live_numerical_gate_passed"] and
                witness.telemetry["projected_interaction_coefficient_rms"] == 0.,
                "Exact nonzero dyadic projected/sham geometry fixture failed")
    return {"shape_reports": reports, "pre_gamma_cast_negative": True, "non_target_full_tensor_negative": True,
            "tiny_random_late_numeric_stop_witnessed": True, "dyadic_pre_post_numeric_pass": True}


def score_fixture(lock):
    words = 8
    fitted = {center: {a: np.tile([[[8., 1.]]], (words, 4, 1)) for a in ARMS}
              for center in ("true_center", "sham_center")}
    true = fitted["true_center"]
    true["post_projected"][:, 3, :] = (8.375, 0)
    true["post_rotated"][:, 3, :] = (8.125, 1)
    true["pre_recomputed_projected"][:, 3, 0] = 8.5
    true["pre_frozen_gain_projected"][:, 3, 0] = 8.25
    scored = score_numpy(fitted, lock, word_count=words)
    require(scored["primary_passed"] and scored["primary"] == {"point": .25, "conditional_paired_95": [.25, .25]} and
            scored["all"]["true_center"]["gain_diagnostics"]["recomputed_minus_frozen_pair_contrast_joint_nll"]["point"] == .25 and
            scored["all"]["true_center"]["contrasts"]["post"]["rotated_minus_projected_greedy"]["point"] == 1.,
            "Synthetic primary effect direction or separate gain diagnostic failed")
    true["post_projected"][:, 3, 0] = 8.1875
    require(not score_numpy(fitted, lock, word_count=words)["primary_passed"],
            "A separate pre/frozen effect incorrectly rescued a missed primary practical floor")
    rows = lambda: [{"id": i, "word_nll": 0., "target_tokens": 1, "context_tokens": 45,
                     "greedy_word": 1, "greedy_tokens": 1} for i in range(words)]
    base = {m: rows() for m in MODES}
    arms = {a: {m: rows() for m in ACTIVE} for a in ("projected", "rotated")}
    new = {"no_op": {m: rows() for m in MODES},
           **{"pre_recomputed_" + a: {m: rows() for m in ACTIVE} for a in arms}}
    require(historical_rows_exact(base, arms, new, words)["passed"], "Exact replay example should pass")
    new["pre_recomputed_rotated"][ACTIVE[-1]][-1]["word_nll"] = -0.
    missed = historical_rows_exact(base, arms, new, words)
    require(not missed["passed"] and missed["mismatch_counts"] == [0, 0, 1],
            "Raw signed-zero mismatch was insufficient to stop score release")
    return {"fixed_paired_primary_and_practical_negative": True,
            "separate_gain_and_greedy_diagnostics": True, "historical_signed_zero_stops": True}


def source_fixture(pin, expected):
    from transformers.models.llama import modeling_llama

    location = Path(modeling_llama.__file__).resolve()
    with patch("rms_source_pin.ast.dump", return_value="another interpreter display"):
        rendered = source_audit(location, pin)
    require(all(rendered[k] == expected[k] for k in STABLE_KEYS) and
            rendered["legacy_ast_dump_sha256"] != expected["legacy_ast_dump_sha256"],
            "Display-only Python AST drift blocked the exact source")
    raw = location.read_bytes()
    changed = raw.replace(b"return self.weight * hidden_states.to(input_dtype)",
                          b"return self.weight * hidden_states.to(torch.float32)", 1)
    require(changed != raw and stable_source_fingerprints(changed)["forward_explicit_fields_sha256"] !=
            expected["forward_explicit_fields_sha256"], "Synthetic cast mutation did not change parsed semantics")
    with TemporaryDirectory(prefix="e232-rms-source-fixture-") as tmp:
        file = Path(tmp) / "mutated.py"
        file.write_bytes(changed)
        try:
            source_audit(file, pin)
        except ValueError as error:
            require("exact" in str(error).lower() or "complete" in str(error).lower(),
                    "Changed source did not fail its byte or semantic pin")
        else:
            raise AssertionError("Changed source passed the exact gate")
    return {"legacy_ast_display_change_nongating": True, "changed_cast_source_rejected": True}


def main(out):
    lock, source, (_, _, _, _, _, _, e222, _) = setup()
    z = {"generated_only": True, "native_or_roles_available": False, "stable_rms_source": {k: source[k] for k in STABLE_KEYS},
         **source_fixture(lock["rms_source"], source), **generated(lock, e222["limits"]), **score_fixture(lock)}
    print(write(out, z, sync=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
