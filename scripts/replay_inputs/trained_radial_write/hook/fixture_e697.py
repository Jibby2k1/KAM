"""Generated-only FP32 and BF16 checks with the genuine archive model constructor."""

import argparse
import json
from pathlib import Path
import sys

import torch

from attention_e697 import audit_lifted_scores, capture, continue_head, same_bits


def must_reject(func, expected):
    try:
        func()
    except ValueError as error:
        assert expected in str(error)
    else:
        raise AssertionError("bad invocation entered the original model")


def reset_proposal_metric(model):
    score = model.blocks[-1].context.score
    if score.score_type == "rbf":
        score.raw_metric[0].copy_(torch.linspace(-1.0, 1.25, 16))
        score.raw_bandwidth[0].fill_(0.21)


def independent_stock(model, raw, source, mixed):
    with torch.autocast("cpu", torch.bfloat16, enabled=mixed):
        return source.GuardDecoder(model, "hard_clock_and_rank").eval()(raw)


def one(model, raw, tokens, positions, source, mixed):
    reference = capture(model, tokens, positions, autocast_bf16=mixed)
    audit = audit_lifted_scores(reference)
    assert same_bits(reference.stock_logits, independent_stock(model, raw, source, mixed))
    assert reference.stock_logits.shape == (len(tokens), 192)
    assert reference.scores.shape == reference.probabilities.shape == reference.allowed.shape == tokens.shape[:2]
    assert torch.equal(reference.allowed, torch.arange(tokens.shape[1])[None, :] <= positions[:, None])
    assert bool((reference.contracted_probabilities.masked_select(~reference.allowed) == 0).all())
    assert bool((audit.probabilities.masked_select(~reference.allowed) == 0).all())
    assert reference.head_write.shape == reference.prepared_queries.shape == (len(tokens), 16)
    assert reference.prepared_keys.shape == reference.values.shape == (len(tokens), tokens.shape[1], 16)
    assert reference.stock_capture_exact and reference.clone_noop_exact and reference.pristine_removal_exact
    assert reference.contraction_traced is mixed
    assert reference.native_contraction_output_exact is (True if mixed else None)
    assert reference.contracted_probabilities.dtype == reference.head_write.dtype
    assert reference.contracted_values.dtype == reference.head_write.dtype

    max_error = float(audit.max_score_error.max())
    if reference.geometry == "radial":
        assert bool((reference.metric > 0).all()) and float(reference.bandwidth) > 0
        assert bool((audit.key_energy.masked_select(reference.allowed) < 0).all())
        assert torch.unique(audit.key_energy[0]).numel() > 8
        key_norm_error = float((reference.prepared_keys.double().norm(dim=-1) - 1).abs().max())
        assert key_norm_error < (0.008 if mixed else 1e-6)
    else:
        assert reference.metric is None and reference.bandwidth is None
        assert bool((audit.key_energy == 0).all())
        assert not bool(torch.isclose(reference.prepared_keys.double().norm(dim=-1),
                                      torch.ones(reference.scores.shape, dtype=torch.float64)).all())
    assert max_error <= (0.04 if mixed else 3e-6)

    delta = torch.zeros((len(tokens), 16), dtype=torch.float64)
    delta[::3, 0] = 0.25
    delta[1::3, 7] = -0.2
    zero = (delta == 0).all(dim=-1)
    issued_a = continue_head(reference, delta)
    issued_b = continue_head(reference, delta, round_dtype=reference.head_write.dtype)
    assert same_bits(issued_a.logits, issued_b.logits)
    assert same_bits(issued_a.issued_head, issued_b.issued_head)
    assert same_bits(issued_a.logits[zero], reference.stock_logits[zero])
    assert bool(((issued_a.logits != reference.stock_logits).any(dim=-1)[~zero]).all())
    expected = (reference.head_write.double() + delta).to(reference.head_write.dtype)
    assert same_bits(issued_a.issued_head, expected)
    assert same_bits(issued_a.realized_delta, expected.double() - reference.head_write.double())
    assert issued_a.exact_offband_context and issued_a.exact_offrow_residual and issued_a.exact_unchanged_rows
    custom_band = torch.zeros_like(reference.pre_output_context, dtype=torch.bool)
    custom_band[torch.arange(len(tokens)), positions, :16] = True
    assert same_bits(issued_a.pre_output_context[~custom_band], reference.pre_output_context[~custom_band])
    assert same_bits(issued_a.pre_output_context[custom_band].reshape(len(tokens), 16), expected)
    assert same_bits(continue_head(reference, torch.zeros_like(delta)).logits, reference.stock_logits)
    assert same_bits(independent_stock(model, raw, source, mixed), reference.stock_logits)

    must_reject(lambda: continue_head(reference, delta[:-1]), "delta must be")
    must_reject(lambda: continue_head(reference, delta / 0), "delta must be")
    bad_precision = torch.float32 if mixed else torch.bfloat16
    must_reject(lambda: continue_head(reference, delta, round_dtype=bad_precision), "original head dtype")
    no_query = positions.clone()
    no_query[0] = tokens.shape[1]
    must_reject(lambda: capture(model, tokens, no_query), "out of bounds")

    return {
        "valid": True, "rows": len(tokens), "physical_width": tokens.shape[1],
        "query_visibility_range": [int((positions + 1).min()), int((positions + 1).max())],
        "native_score_dtype": str(reference.scores.dtype),
        "softmax_dtype": str(reference.probabilities.dtype),
        "contracted_dtype": str(reference.contracted_probabilities.dtype),
        "native_contraction_output_exact": reference.native_contraction_output_exact,
        "max_fp64_score_equation_error": max_error,
        "max_fp64_anchored_error": float(audit.max_anchored_error.max()),
        "max_native_probability_l1_half": float(audit.max_probability_l1_half.max()),
        "max_contracted_probability_l1_half": float(audit.max_contracted_probability_l1_half.max()),
        "max_lifted_write_error": float(audit.max_lifted_write_error.max()),
        "unchanged_zero_requests": int(zero.sum()),
        "changed_nonzero_requests": int((~zero).sum()),
        "bad_invocations_rejected": 4,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.repository), str(args.repository / "scripts")]
    import run_kam_bitemporal_decoder as decoder
    from run_kam_bitemporal_noise import generate
    import run_kam_typed_clock_guard as source

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    batch = 16
    depth = 128
    scene = generate(697331, batch, depth, "mixed", "cpu")
    order = decoder.record_order(batch, depth, 697477, "cpu")
    raw, _, _ = decoder.encode(scene, order, hide_query_clock=True)
    tokens, positions = source.guarded_tokens(raw, ranked=True)
    assert torch.unique(positions).numel() > 1 and int(positions.min()) >= 32
    outputs = {}
    with torch.inference_mode():
        for geometry in ("radial", "dot"):
            model = decoder.make_decoder(geometry + "_without_position", 697619, "cpu").eval()
            reset_proposal_metric(model)
            outputs[geometry] = {
                mode: one(model, raw, tokens, positions, source, mixed)
                for mode, mixed in (("fp32", False), ("bf16", True))
            }
            default = capture(model, tokens)
            assert bool((default.query_positions == tokens.shape[1] - 1).all())
            assert bool(default.allowed.all())
            model.train()
            must_reject(lambda: capture(model, tokens, positions), "eval mode")
    print(json.dumps({"scope": "generated constructor weights and carriers only",
                      "torch": str(torch.__version__), "results": outputs},
                     sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
