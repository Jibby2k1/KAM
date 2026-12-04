"""Invention-only hook check covering both host worlds and both crossed recipients."""

from dataclasses import replace

import torch
from torch import nn

from cube_hooks import HOSTS, OutgoingRowExchange, matched_capture, recombine
from up_exchange import same_except, same_words


class Toy(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.up = nn.Linear(4, 4, bias=False, dtype=dtype)
        self.up.weight.copy_(torch.tensor([[.5, 0., -.25, 0.], [0., .5, 0., 0.], [0., 0., .5, 0.],
                                           [0., 0., 0., .5]], dtype=dtype))

    def forward(self, x):
        return x + self.up(x).to(x.dtype)


def rejects(step, expected):
    try:
        step()
    except ValueError as exc:
        assert expected in str(exc)
    else:
        raise AssertionError("accepted an invalid outgoing edit")


def exercise(dtype, width):
    network = Toy(dtype).eval()
    host = torch.arange(2 * width * 4, dtype=dtype).reshape(2, width, 4) / 7
    other = host.clone()
    other[1, 2] = torch.tensor([.2, -.3, .45, -.55], dtype=dtype)
    inputs = dict(zip(HOSTS, (host, other), strict=True))
    passive, baseline = {}, {}
    exchange = OutgoingRowExchange(network, 2, batch=1)

    def run(value, expected=None, outcome=None):
        with exchange.installed(expected, outcome):
            result = network(value)
        return result

    for label, item in inputs.items():
        baseline[label] = network(item)
        assert same_words(run(item), baseline[label])
        passive[label] = exchange.last
    predictions = recombine(passive)
    assert not same_words(predictions["RS"], predictions["SR"])
    for label, item in inputs.items():
        old = baseline[label]
        stock = passive[label]
        assert same_words(run(item, stock), old)
        assert same_words(run(item, stock, stock.outgoing), old)
        for expected in predictions.values():
            edited = run(item, stock, expected)
            assert matched_capture(stock, exchange.last)
            assert same_except(old, edited, 1, 2) and same_words(edited[1, 2], expected)
            assert same_words(exchange.represented, expected)
    label = HOSTS[0]
    rejects(lambda: run(inputs[label], replace(passive[label], row=1), predictions["SS"]), "did not replay")
    rejects(lambda: run(inputs[label], passive[label], predictions["SS"][:3]), "finite represented row")
    assert exchange.last is None and exchange.represented is None
    assert not network._forward_hooks and not network._forward_pre_hooks and not network.up._forward_hooks
    assert same_words(network(inputs[label]), baseline[label])


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    for dtype in (torch.float32, torch.bfloat16):
        for width in (4, 13):
            exercise(dtype, width)
    print("both opposite worlds, unhooked/passive/self, all mixed rows and failure cleanup passed")


if __name__ == "__main__":
    main()
