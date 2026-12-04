"""Invented tensor tests of native cast/add custody and common physical dose."""
from dataclasses import replace

import torch
from torch import nn

from up_exchange import (SingleUpExchange, bracket_dose, match_scope, outgoing_at,
                        mix_up, physical_change, same_words, verify_issued_pair)


class InventedAdapter(nn.Module):
    def __init__(self, up_dtype):
        super().__init__()
        self.up = nn.Linear(4, 4, bias=False, dtype=up_dtype)
        with torch.no_grad():
            self.up.weight.copy_(torch.eye(4, dtype=up_dtype) * .5)
        self.corrupt, self.fail = False, False

    def forward(self, residual):
        native_up = self.up(residual.to(self.up.weight.dtype))
        if self.fail:
            raise RuntimeError('invented forward failure')
        output = residual + native_up.to(residual.dtype)
        if self.corrupt:
            output[0, 0, 0] += 2
        return output


def rejects(action):
    try:
        action()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('Invalid hook call or physical geometry was admitted')


def invoke(network, exchange, residual, **kwargs):
    with exchange.installed(**kwargs):
        result = network(residual)
    assert exchange.calls == 1 and exchange.last is not None
    assert not network._forward_pre_hooks and not network._forward_hooks and not network.up._forward_hooks
    return result, exchange.last


@torch.inference_mode()
def test_observe_and_exchange():
    zero = torch.tensor([-0., 0.], dtype=torch.bfloat16)
    swapped = -zero
    assert same_words(mix_up(zero, swapped, 0.), zero) and same_words(mix_up(zero, swapped, .5), zero)
    assert same_words(mix_up(zero, swapped, 1.), swapped)
    for resid_dtype, up_dtype in ((torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
                                 (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)):
        network = InventedAdapter(up_dtype).eval()
        residual = ((torch.arange(2*6*4).reshape(2, 6, 4) - 19) / 16).to(resid_dtype)
        exchange = SingleUpExchange(network, 2, batch=1)
        plain = network(residual)
        stock_out, stock = invoke(network, exchange, residual)
        assert same_words(stock_out, plain) and same_words(stock.incoming, residual[1, 2])
        assert same_words(network(residual), plain)
        assert stock.stock_up.dtype == up_dtype and stock.outgoing.dtype == resid_dtype
        assert same_words(stock.stock_up, stock.issued_up)
        donor = stock.stock_up + stock.stock_up.new_tensor([2., -1., 0., 1.])
        zero, _ = invoke(network, exchange, residual, alpha=0., donor=donor, reference=stock)
        assert same_words(zero, plain)
        same, _ = invoke(network, exchange, residual, alpha=.31, donor=stock.stock_up, reference=stock)
        assert same_words(same, plain)
        actual, recorded = invoke(network, exchange, residual, alpha=.3125, donor=donor, reference=stock)
        predicted_up = (stock.stock_up.double() + .3125 * (donor.double() - stock.stock_up.double())).to(up_dtype)
        assert same_words(recorded.issued_up, predicted_up)
        assert same_words(recorded.outgoing, outgoing_at(stock, donor, .3125))
        expected = plain.clone()
        expected[1, 2] = stock.incoming + predicted_up.to(resid_dtype)
        assert same_words(actual, expected) and not same_words(actual, plain)
        require_changed = physical_change(stock.outgoing, recorded.outgoing)
        assert require_changed[0] > 0 and require_changed[1] < 0 and require_changed[2] == 0
        full, endpoint = invoke(network, exchange, residual, alpha=1., donor=donor, reference=stock)
        assert same_words(endpoint.issued_up, donor) and same_words(full[1, 2], outgoing_at(stock, donor, 1.))


@torch.inference_mode()
def test_failures():
    network = InventedAdapter(torch.bfloat16).eval()
    residual = torch.ones(1, 5, 4, dtype=torch.bfloat16)
    exchange = SingleUpExchange(network, 1)
    baseline, stock = invoke(network, exchange, residual)
    donor = stock.stock_up + 1.
    for amount in (-.1, 1.01, float('nan'), float('inf'), True):
        rejects(lambda: invoke(network, exchange, residual, alpha=amount, donor=donor, reference=stock))
    rejects(lambda: invoke(network, exchange, residual, alpha=.1, donor=donor))
    rejects(lambda: invoke(network, exchange, residual, alpha=.25, donor=donor.float(), reference=stock))
    rejects(lambda: invoke(network, exchange, residual, alpha=.25, donor=donor, reference=replace(stock, row=2)))
    rejects(lambda: invoke(network, exchange, residual + 1., alpha=.25, donor=donor, reference=stock))
    def repeated_forward():
        with exchange.installed():
            network(residual)
            network(residual)
    rejects(repeated_forward)
    assert exchange.last is None
    assert not network._forward_pre_hooks and not network._forward_hooks and not network.up._forward_hooks
    network.fail = True
    rejects(lambda: invoke(network, exchange, residual, alpha=.25, donor=donor, reference=stock))
    network.fail = False
    network.corrupt = True
    rejects(lambda: invoke(network, exchange, residual, alpha=.25, donor=donor, reference=stock))
    network.corrupt = False
    assert same_words(network(residual), baseline)
    assert not network._forward_pre_hooks and not network._forward_hooks and not network.up._forward_hooks


@torch.inference_mode()
def test_matched_represented_scope():
    network = InventedAdapter(torch.bfloat16).eval()
    residual = torch.ones(1, 5, 4, dtype=torch.bfloat16)
    exchange = SingleUpExchange(network, 1)
    _, stock = invoke(network, exchange, residual)
    stock_up = stock.stock_up
    donor = stock_up + stock_up.new_tensor([1., 0., 0., 0.])
    sham = stock_up + stock_up.new_tensor([0., 2., 0., 0.])
    enhanced = (stock_up + stock_up.new_tensor([4., 0., 0., 0.]), stock_up + stock_up.new_tensor([0., 0., 4., 0.]))
    scope = [(stock, donor, sham), (stock, *enhanced)]
    plan = match_scope(scope)
    assert plan['matched'] and plan['target'] == .5 and plan['full_norms'] == ((1., 2.), (4., 4.))
    for (baseline, *candidates), cell in zip(scope, plan['cells'], strict=True):
        assert cell['lengths'] == (.5, .5) and cell['radial_gap'] == 0.
        assert not same_words(*cell['outgoing'])
        actual = [invoke(network, exchange, residual, alpha=a, donor=end, reference=baseline)[1]
                  for a, end in zip(cell['alphas'], candidates, strict=True)]
        assert verify_issued_pair(baseline, cell, actual)
        rejects(lambda: verify_issued_pair(baseline, cell, actual[::-1]))

    # Equal norms can still disagree radially. Identical donor/sham words also fail.
    ahead = stock_up + stock_up.new_tensor([1., 0., 0., 0.])
    behind = stock_up - stock_up.new_tensor([1., 0., 0., 0.])
    opposite = match_scope([(stock, ahead, behind)])
    assert not opposite['matched'] and opposite['cells'][0]['norms_pass'] and not opposite['cells'][0]['radial_pass']
    identical = match_scope([(stock, donor, donor)])
    assert not identical['matched'] and not identical['cells'][0]['pair_and_stock_words_distinct']
    no_direction = match_scope([(stock, stock_up, donor)])
    assert not no_direction['matched'] and no_direction['reason'] == 'zero_full_swap'
    floor = match_scope([(stock, donor, sham)], floor_ratio=2.)
    assert not floor['matched'] and floor['reason'] == 'below_target_floor'
    (endpoint, _, length), hit = bracket_dose(stock, donor, 1.5)
    assert not hit and (endpoint, length) == (.5, .5)
    small = stock_up + stock_up.new_tensor([.03125, 0., 0., 0.])
    (_, _, tie_dose), hit = bracket_dose(stock, small, .00390625)
    assert hit and tie_dose == 0., 'An equal represented-dose error must choose the lower scale'


if __name__ == '__main__':
    torch.set_num_threads(1)
    test_observe_and_exchange()
    test_failures()
    test_matched_represented_scope()
    print('Invented FP32/BF16 row exchange, hook cleanup, common bisection and actual native-add parity passed')
