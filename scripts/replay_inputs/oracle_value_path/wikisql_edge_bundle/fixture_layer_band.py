"""Check registered layer-band maps and BF16 splices on generated CPU GQA."""

from pathlib import Path
import sys

import torch
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

from edge_read import same_words, zero_senders
from layer_band import BANDS, apply_layer_action, layer_action


BATCH, QUERY_HEADS, KV_HEADS, WIDTH, HEAD_DIM = 2, 32, 8, 14, 128
SENDERS, RECEIVER = (1, 4, 6), 10
SIBLINGS = ("wikisql_circuit_geometry", "wikisql_residual_patch", "wikisql_fallback")


def make_reads(generator, incoming=None):
    def operand(heads):
        return torch.randn(BATCH, WIDTH, heads, HEAD_DIM, generator=generator).bfloat16().transpose(1, 2)

    q, k, v = operand(QUERY_HEADS), operand(KV_HEADS), operand(KV_HEADS)
    if incoming is not None:
        residual = incoming.transpose(1, 2).float() / 4
        grouped = residual[:, ::QUERY_HEADS // KV_HEADS]
        q, k, v = (x.add(delta).bfloat16() for x, delta in ((q, residual), (k, grouped), (v, grouped)))
    original = v.clone()
    blanked = zero_senders(v, SENDERS)
    other = [position for position in range(WIDTH) if position not in SENDERS]
    assert blanked.stride() == v.stride()
    assert same_words(blanked[:, :, other], v[:, :, other])
    assert int(blanked[:, :, SENDERS, :].count_nonzero()) == 0
    with sdpa_kernel(SDPBackend.MATH):
        native, zeroed, copies = (
            functional.scaled_dot_product_attention(q, k, x, is_causal=True, enable_gqa=True)
            .transpose(1, 2).contiguous()
            for x in (v, blanked, original)
        )
    assert native.shape == (BATCH, WIDTH, QUERY_HEADS, HEAD_DIM) and native.dtype == torch.bfloat16
    assert same_words(v, original) and same_words(native, copies)
    assert not same_words(native[:, :RECEIVER], zeroed[:, :RECEIVER])
    return native, zeroed


def verify_schedules(reads):
    from preoption_patch import sham_patch

    assert BANDS == ((1, 8), (9, 16), (17, 24), (25, 32))
    schedules = [("native_stock", None, ["native"] * 32),
                 ("all_layer_cut", None, ["cut"] * 32),
                 ("all_layer_rotated_removal", None, ["rotate_removal"] * 32)]
    for index, band in enumerate(BANDS):
        for arm, active, complement in (
            ("cut_band", "cut", "native"), ("rotated_band_cut", "rotate_removal", "native"),
            ("retain_band", "native", "cut"), ("rotated_band_add_back", "rotate_add_back", "cut"),
        ):
            schedules.append((arm, band, [complement] * (8 * index) + [active] * 8 + [complement] * (24 - 8 * index)))

    references = []
    for native, zeroed in reads:
        f, f0 = native[:, RECEIVER:], zeroed[:, RECEIVER:]
        removal, _ = sham_patch(f, f0)
        add_back, _ = sham_patch(f0, f)
        assert not same_words(add_back, removal)
        references.append({"native": f, "cut": f0, "rotate_removal": removal, "rotate_add_back": add_back})

    issued, rotation_norms, angle_cosines = {}, [], []
    for arm, band, schedule in schedules:
        for layer, expected_action in enumerate(schedule):
            action = layer_action(arm, layer, band)
            assert action == expected_action
            native, zeroed = reads[layer]
            output, audit = apply_layer_action(action, native, RECEIVER,
                                               zeroed=zeroed if action != "native" else None)
            assert audit["action"] == expected_action
            assert same_words(output[:, :RECEIVER], native[:, :RECEIVER])
            assert same_words(output[:, RECEIVER:], references[layer][expected_action])
            if action.startswith("rotate"):
                source, target = ("F0", "F") if action == "rotate_add_back" else ("F", "F0")
                assert (audit["reference"], audit["target"]) == (source, target)
                geometry = audit["geometry"]
                assert all(geometry["result_norm_compatible_in_real_geometry"])
                assert all(geometry["within_one_percent_raw_norm"])
                assert all(geometry["within_one_percent_result_norm"])
                rotation_norms.extend(geometry["issued_over_raw_norm"])
                angle_cosines.extend(geometry["cosine_to_target_delta"])
            if action == "native":
                assert output is native
            issued[arm, band, layer] = output

    for band in BANDS:
        first, last = band
        for layer in range(32):
            if not first <= layer + 1 <= last:
                actual = issued["retain_band", band, layer]
                sham = issued["rotated_band_add_back", band, layer]
                assert same_words(actual, sham)
                assert same_words(actual, issued["all_layer_cut", None, layer])
    assert len(issued) == len(schedules) * 32 == 608
    assert len(rotation_norms) == len(angle_cosines) == 192
    return max(abs(ratio - 1) for ratio in rotation_norms), max(abs(cosine) for cosine in angle_cosines)


def verify_arm_local_reads(native, zeroed):
    band = (1, 8)
    # These generated arms share current F/F0 before the last active block.
    # Let its emitted suffix feed the next block's local read to expose caching.
    retained, _ = apply_layer_action(layer_action("retain_band", 7, band), native, RECEIVER)
    rotated, _ = apply_layer_action(layer_action("rotated_band_add_back", 7, band), native, RECEIVER, zeroed=zeroed)
    following = []
    for arm, incoming in (("retain_band", retained), ("rotated_band_add_back", rotated)):
        # Use the same next-layer base Q/K/V and recompute both local reads
        # after adding this arm's preceding attention output.
        generator = torch.Generator(device="cpu").manual_seed(12917)
        own_native, own_zeroed = make_reads(generator, incoming)
        action = layer_action(arm, 8, band)
        output, _ = apply_layer_action(action, own_native, RECEIVER, zeroed=own_zeroed)
        assert action == "cut"
        assert same_words(output[:, :RECEIVER], own_native[:, :RECEIVER])
        assert same_words(output[:, RECEIVER:], own_zeroed[:, RECEIVER:])
        following.append(output)
    assert not same_words(*following)


def verify_edge_cases(native, zeroed):
    # Rotating a nonzero F to zero cannot preserve both displacement and
    # result norm. The registered fallback still issues a finite perturbation.
    incompatible, audit = apply_layer_action("rotate_removal", native, RECEIVER, zeroed=torch.zeros_like(zeroed))
    assert audit["geometry"]["result_norm_compatible_in_real_geometry"] == [False, False]
    assert all(audit["geometry"]["within_one_percent_raw_norm"])
    assert torch.isfinite(incompatible).all()
    assert same_words(incompatible[:, :RECEIVER], native[:, :RECEIVER])
    unchanged, audit = apply_layer_action("rotate_add_back", native, RECEIVER, zeroed=native)
    assert same_words(unchanged, native)
    assert audit["geometry"]["changed_coordinates"] == [0, 0]

    for invalid in (
        lambda: layer_action("native_stock", 32),
        lambda: layer_action("native_stock", 0, (1, 8)),
        lambda: layer_action("retain_band", 0, (0, 7)),
        lambda: layer_action("retain_band", 0),
        lambda: apply_layer_action("rotate_add_back", native, RECEIVER),
        lambda: apply_layer_action("cut", native, WIDTH, zeroed=zeroed),
        lambda: apply_layer_action("cut", native, RECEIVER, zeroed=zeroed.float()),
    ):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("invalid layer-band request was accepted")


def main():
    folder = Path(__file__).resolve().parent.parent
    sys.path.extend(str(folder / name) for name in SIBLINGS)
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(738161)
    with torch.inference_mode():
        reads = [make_reads(generator) for _ in range(32)]
        norm_error, angle_cosine = verify_schedules(reads)
        verify_arm_local_reads(*reads[7])
        verify_edge_cases(*reads[0])
    print(f"Generated CPU BF16 GQA, 608 layer/arm checks, 192 rotations across mirrors. "
          f"Maximum relative dose error {norm_error:.6g}, maximum absolute target cosine {angle_cosine:.6g}.")


if __name__ == "__main__":
    main()
