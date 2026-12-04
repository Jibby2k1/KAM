"""Check native grouped reads and O/residual words on invented live-token inputs."""

from dataclasses import replace
from pathlib import Path
import sys

import torch


SCRIPTS = Path(__file__).resolve().parents[2]
if (SCRIPTS / "kam_live_token_factorial.py").is_file():
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent),
                    str(SCRIPTS / "replay_inputs" / "live_token_even_intervention")]
from even_intervention import EvenIntervention, same_words
from kam_live_token_factorial import LiveTokenAdapter
from native_write_observation import ObserveNativeWrite, _copy_layout, _layout, anchored_crossover


def reject(callback, diagnostic):
    try:
        callback()
    except ValueError as error:
        assert diagnostic in str(error), str(error)
    else:
        raise AssertionError("native word fidelity should have failed")


def observe(adapter, observer, inputs, mode, *, autocast):
    edit = EvenIntervention(adapter, mode, audit=False)
    with torch.autocast("cpu", enabled=autocast, dtype=torch.bfloat16), edit.installed():
        reference = adapter(inputs)
    with torch.autocast("cpu", enabled=autocast, dtype=torch.bfloat16), observer.installed(), edit.installed():
        output = adapter(inputs)
    assert same_words(output, reference)
    assert observer.calls == edit.calls == 1
    assert same_words(observer.last.final_x, inputs[:, -1])
    assert same_words(observer.last.final_residual, output[:, -1])
    assert same_words(observer.last.final_value,
                      observer.last.value_read(observer.last.final_weights, observer.last.route.values))
    assert observer.last.final_out_input.dtype == observer.last.final_up.dtype == torch.bfloat16
    return observer.last, output


def verify_independent_hybrid(adapter, reference, inputs, projection, mode, *, autocast):
    calls = []

    def replace_out(_module, args):
        original, = args
        assert original.dtype == torch.bfloat16 and original.ndim == 3
        hybrid = original.clone()
        hybrid[:, -1] = projection.out_input
        calls.append(1)
        return hybrid,

    handle = adapter.out.register_forward_pre_hook(replace_out)
    try:
        with torch.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
            with EvenIntervention(adapter, mode, audit=False).installed():
                output = adapter(inputs)
    finally:
        handle.remove()
    assert calls == [1]
    assert same_words(output[:, :-1], reference[:, :-1])
    assert same_words(output[:, -1], projection.residual)


def check_native_cross(*, autocast):
    torch.manual_seed(13)
    adapter = LiveTokenAdapter(24, "top4-silu", 781031).eval()
    if not autocast:
        adapter.bfloat16()
    adapter.query_in.weight.mul_(3.)
    adapter.query_out.weight.copy_(torch.randn_like(adapter.query_out.weight) * .75)
    adapter.up.weight.copy_(torch.randn_like(adapter.up.weight) * .25)
    inputs = torch.randn(3, 17, 24)
    if not autocast:
        inputs = inputs.bfloat16()
    adapter.mask = torch.tensor([[True] * 17,
                                 [False] * 2 + [True] * 2 + [False] * 12 + [True],
                                 [False] * 17])
    observer = ObserveNativeWrite(adapter)
    stock, stock_output = observe(adapter, observer, inputs, "stock", autocast=autocast)
    odd, odd_output = observe(adapter, observer, inputs, "odd", autocast=autocast)
    assert stock.route.allowed[:, 0].sum(-1).tolist() == [17, 3, 0]
    crossed = anchored_crossover(stock, odd)
    assert crossed.read.stable[1:].all() and not crossed.read.stable[0].all()
    assert crossed.odd_on_stock.issued.dtype == inputs.dtype
    verify_independent_hybrid(adapter, odd_output, inputs, crossed.odd_on_stock, "odd", autocast=autocast)
    verify_independent_hybrid(adapter, stock_output, inputs, crossed.stock_on_odd, "stock", autocast=autocast)

    zero_position = (~stock.route.selected).nonzero()[0].tolist()
    altered = stock.final_weights.clone()
    altered[tuple(zero_position)] = -0.
    assert torch.equal(altered, stock.final_weights) and not same_words(altered, stock.final_weights)
    reject(lambda: anchored_crossover(replace(stock, final_weights=altered), odd), "exact native probability/value")
    assert not adapter._forward_pre_hooks and not adapter._forward_hooks and not adapter.qkv._forward_hooks
    assert not adapter.out._forward_pre_hooks and not adapter.up._forward_hooks


def check_residual_signed_zero():
    adapter = LiveTokenAdapter(8, "top4-linear", 531).eval().bfloat16()
    original = torch.zeros((1, 9, 8), dtype=torch.bfloat16)
    observer = ObserveNativeWrite(adapter)
    with observer.installed():
        adapter(original)
    tape = observer.last
    cross = anchored_crossover(tape, tape)
    assert cross.read.stable.all() and not cross.read.total.any()
    drift = tape.final_residual.clone()
    drift[0, 0] = -0.
    assert torch.equal(drift, tape.final_residual) and not same_words(drift, tape.final_residual)
    reject(lambda: anchored_crossover(replace(tape, final_residual=drift), tape), "exact native probability/value")


def check_strides_and_offset():
    storage = torch.arange(96).float()
    original = storage.as_strided((3, 4, 2), (26, 5, 1), 3)
    copied = _copy_layout(original)
    assert _layout(copied) == _layout(original) and same_words(copied, original)
    copied[:, -1].mul_(-1)
    assert same_words(copied[:, :-1], original[:, :-1]) and not same_words(copied[:, -1], original[:, -1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        check_native_cross(autocast=False)
        check_native_cross(autocast=True)
        check_residual_signed_zero()
        check_strides_and_offset()
    print("Generated native full GEMM, BF16/FP32 projection, residual, and signed-zero parity passed")
