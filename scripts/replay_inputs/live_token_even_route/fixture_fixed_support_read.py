"""Check the live-token read crossover and mass algebra on generated tensors."""

from dataclasses import replace
from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_token_even_intervention"))
from even_intervention import same_words
from fixed_support_read import MassStatus, RoutedRead, crossover, fp32_value_read, restore_group_mass
from route_observation import NativeRead


def observed(scores, legal, keys, values):
    masked = scores.masked_fill(~legal, -torch.inf)
    indices = masked.topk(min(4, masked.size(-1)), dim=-1).indices
    selected = torch.zeros_like(legal).scatter_(-1, indices, True) & legal
    query = torch.zeros((*masked.shape[:2], 4))
    return NativeRead(masked, legal, selected, query, keys, values)


def native_full(scores, allowed, values):
    """Run the original mask/softmax/matmul sequence on a full query axis."""
    q_count = scores.size(-2)
    positions = torch.arange(q_count)
    mask = (positions[:, None] >= positions[None, :]) & allowed[:, :, None, :]
    scores = scores.masked_fill(~mask, -torch.inf)
    indices = scores.topk(min(4, scores.size(-1)), dim=-1).indices
    selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
    permitted = mask & selected
    scores = scores.masked_fill(~permitted, -torch.inf).masked_fill(~mask.any(-1, keepdim=True), 0.)
    weights = scores.softmax(-1).masked_fill(~permitted, 0.)
    return weights, weights @ values.float()


def check_crossover():
    generator = torch.Generator().manual_seed(185403)
    shape = (3, 4, 7)
    inside = torch.tensor([9., 7., 6., 5., 2., 1., 0.]).expand(shape).clone()
    edit = inside.clone()
    edit[0, 0, 0] += .75
    edit[0, 1, 6] += 8.
    edit[1, 0, 1] -= .25
    allowed = (torch.arange(7)[None, None, :] < torch.tensor([7, 3, 0])[:, None, None]).expand(shape)
    keys = torch.randn(3, 7, 16, generator=generator).bfloat16()
    values = torch.randn(3, 7, 16, generator=generator).bfloat16()
    stock = observed(inside, allowed, keys, values)
    odd = observed(edit, allowed, keys.clone(), values.clone())
    source_full = torch.randn(3, 4, 7, 7, generator=generator)
    alternate_full = source_full.clone()
    source_full[..., -1, :] = inside
    alternate_full[..., -1, :] = edit
    native_bank = values.unflatten(-1, (4, 4)).transpose(1, 2)
    native_p, native_y = native_full(source_full, allowed, native_bank)
    native_q, native_z = native_full(alternate_full, allowed, native_bank)

    def full_writer(weights, unchanged_bank):
        assert same_words(unchanged_bank, values)
        tape = native_p.clone()
        tape[..., -1, :] = weights
        return (tape @ native_bank.float())[..., -1, :]

    result = crossover(stock, odd, value_read=full_writer)
    assert same_words(result.stock.weights, native_p[..., -1, :])
    assert same_words(result.odd.weights, native_q[..., -1, :])
    assert same_words(result.stock.value, native_y[..., -1, :])
    assert same_words(result.odd.value, native_z[..., -1, :])
    assert result.stable.sum() == result.stable.numel() - 1 and not result.stable[0, 1]
    assert same_words(result.odd_on_stock.value[result.stable], result.odd.value[result.stable])
    assert same_words(result.stock_on_odd.value[result.stable], result.stock.value[result.stable])
    assert torch.equal(result.total, result.weight_on_stock + result.membership_under_odd)
    assert torch.equal(result.total, result.membership_under_stock + result.weight_on_odd)
    assert not result.membership_under_odd[result.stable].any()
    assert result.weight_on_stock[0, 0].norm() > 0.
    assert result.membership_under_odd[0, 1].norm() > 0.
    assert not result.stock.weights[2].any() and not result.odd.value[2].any()

    gold = (torch.arange(7)[None, None, :] == 0).expand(shape)
    restoration = restore_group_mass(result.stock, result.odd_on_stock, stock.selected, gold, values,
                                     value_read=full_writer)
    assert restoration.status[0, 0] == MassStatus.APPLIED
    assert restoration.status[0, 1] == MassStatus.ZERO_DOSE
    assert (restoration.status[2] == MassStatus.EMPTY_SUPPORT).all()
    torch.testing.assert_close(restoration.ideal_read_delta, restoration.represented_read_delta,
                               rtol=1e-5, atol=1e-7)

    edited_bank = values.clone()
    edited_bank[0, 0, 0] = 0
    reject(lambda: crossover(stock, replace(odd, values=edited_bank)), "exact legal keys and values")
    illegal_top = stock.selected.clone()
    illegal_top[0, 0, 3], illegal_top[0, 0, 4] = False, True
    reject(lambda: crossover(replace(stock, selected=illegal_top), odd), "not a top-four support")

    calls = 0

    def faulty_writer(weights, bank):
        nonlocal calls
        calls += 1
        output = full_writer(weights, bank).clone()
        if calls == 3:
            output[0, 0, 0] += 1.
        return output

    reject(lambda: crossover(stock, odd, value_read=faulty_writer), "stable support failed")


def check_tied_native_membership():
    legal = torch.ones(1, 1, 6, dtype=torch.bool)
    scores = torch.zeros(1, 1, 6)
    keys = torch.ones(1, 6, 1, dtype=torch.bfloat16)
    values = torch.arange(6).reshape(1, 6, 1).bfloat16()
    original = observed(scores, legal, keys, values)
    first = torch.tensor([[[True, True, True, True, False, False]]])
    second = torch.tensor([[[False, False, True, True, True, True]]])
    result = crossover(replace(original, selected=first), replace(original, selected=second))
    assert not result.stable.item()
    assert not result.weight_on_stock.any() and not result.weight_on_odd.any()
    assert result.membership_under_odd.item() == result.membership_under_stock.item() == 2.


def check_mass_partition():
    tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
    ordinary = [.125, .25, .125, .5]
    p = torch.tensor([[[.25, .5, .125, .125], ordinary, ordinary, [0., 0., 0., 0.],
                       ordinary, [1., 0., tiny, 0.], ordinary, [tiny, 0., .25, .75]]])
    q = torch.tensor([[ordinary, ordinary, ordinary, [0., 0., 0., 0.],
                       [0., 0., .125, .875], ordinary, ordinary, [tiny, .25, .25, .5]]])
    q[0, 0, 3] = torch.nextafter(q[0, 0, 3], torch.tensor(1.))
    p, q = p.float(), q.float()
    selected = torch.ones_like(q, dtype=torch.bool)
    selected[:, 3] = False
    group = torch.tensor([[[True, True, False, False]]]).expand_as(selected).clone()
    group[:, 1] = False
    group[:, 2] = True
    bank = (torch.arange(4 * 8 * 3).reshape(1, 4, 8 * 3) / 64.).bfloat16()
    stock = RoutedRead(p, fp32_value_read(p, bank))
    edited = RoutedRead(q, fp32_value_read(q, bank))
    result = restore_group_mass(stock, edited, selected, group, bank)
    assert result.status.tolist() == [[MassStatus.APPLIED, MassStatus.GROUP_ABSENT, MassStatus.COMPLEMENT_ABSENT,
                                      MassStatus.EMPTY_SUPPORT, MassStatus.DEGENERATE_MASS, MassStatus.TARGET_OUTSIDE_TOTAL,
                                      MassStatus.ZERO_DOSE, MassStatus.UNREPRESENTABLE_SUPPORT]]
    assert same_words(result.read.weights[:, 1:], q[:, 1:])
    assert same_words(result.read.value[:, 1:], edited.value[:, 1:])
    assert result.edited_total_mass[0, 0] != 1.
    torch.testing.assert_close(result.issued_group_mass[0, 0], result.target_group_mass[0, 0], rtol=0., atol=3e-8)
    torch.testing.assert_close(result.issued_total_mass, result.edited_total_mass, rtol=0., atol=3e-8)
    before, after = q[0, 0].double(), result.read.weights[0, 0].double()
    for columns in (slice(0, 2), slice(2, 4)):
        torch.testing.assert_close(before[columns] / before[columns].sum(), after[columns] / after[columns].sum(),
                                   rtol=0., atol=3e-8)

    inside = before[:2] @ bank[0, :2, :3].double() / before[:2].sum()
    outside = before[2:] @ bank[0, 2:, :3].double() / before[2:].sum()
    expected = (p[0, 0, :2].double().sum() - before[:2].sum()) * (inside - outside)
    torch.testing.assert_close(result.ideal_read_delta[0, 0], expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(result.represented_read_delta[0, 0], expected, rtol=1e-6, atol=1e-7)
    assert not result.ideal_read_delta[0, 1:].any() and not result.represented_read_delta[0, 1:].any()
    wrong_bank = bank + 1.
    reject(lambda: restore_group_mass(stock, edited, selected, group, wrong_bank), "same value bank")


def reject(callback, expected):
    try:
        callback()
    except ValueError as error:
        assert expected in str(error)
    else:
        raise AssertionError("invalid read replay was accepted")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_crossover()
    check_tied_native_membership()
    check_mass_partition()
    print("Generated full-shape FP32 replay, stable support and signed mass restoration passed")
