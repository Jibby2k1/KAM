"""Invented causal Q/K/V+up models only. No source, checkpoint, or answer data."""
from dataclasses import replace

import torch
from torch import nn

from cube_hooks import CORNERS, HOSTS, represented_add
from source_components import SourceComponentExchange, matching_words, recombine_worlds
from span_exchange import SETS, SourcePositions, same_outside, select_rows
from up_exchange import exact_layout, same_words


class ToyCausalAdapter(nn.Module):
    def __init__(self, hidden, up_dtype, strided):
        super().__init__()
        self.qkv = nn.Linear(hidden, 3*hidden, bias=False, dtype=torch.bfloat16)
        self.up = nn.Linear(hidden, hidden, bias=False, dtype=up_dtype)
        self.strided = strided
        self.break_add = self.skip_qkv = self.stop = False

    def forward(self, x):
        if self.stop:
            raise RuntimeError("invented forward failure")
        if self.skip_qkv:
            return represented_add(x, self.up(x.to(self.up.weight.dtype)))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = q.float() @ k.float().transpose(1, 2)
        later = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool).triu(1)
        scores = scores.masked_fill(later, -torch.inf)
        selected = scores.topk(4, dim=-1).indices
        selected_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
        weights = scores.masked_fill(~selected_mask, -torch.inf).softmax(dim=-1)
        gated_values = (weights @ v.float()) * q.float().sigmoid()
        self.route = tuple(tensor.clone() for tensor in (q, k, v, selected, weights, gated_values))
        result = represented_add(x, self.up(gated_values.to(self.up.weight.dtype)))
        if self.break_add:
            result[:, -1] += 1.  # Outside every nominated source position.
        if not self.strided:
            return result
        storage = result.new_empty((1, result.shape[-1], result.shape[1]+1))
        layout = storage.transpose(1, 2)[:, 1:]
        return layout.copy_(result)


def assert_same(left, right):
    assert same_words(left, right)


def rejects(call, exc, message):
    try:
        call()
    except exc as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"An invalid call succeeded, expected {message}")


def verify_one(dtype, width, strided):
    hidden = 6
    s = SourcePositions((1, 4, 5), (2, 7), 8)
    observer_input = torch.randn((1, width, hidden), generator=torch.Generator().manual_seed(1234)).bfloat16()
    alternative = observer_input.clone()
    alternative[:, list(s.witness)] *= -1.75
    alternative[:, list(s.control)] += 1.875
    if strided:
        observer_input, alternative = (x.transpose(1, 2).contiguous().transpose(1, 2)
                                       for x in (observer_input, alternative))
    worlds = dict(zip(HOSTS, (observer_input, alternative), strict=True))
    native = ToyCausalAdapter(hidden, dtype, strided).eval()
    observer = SourceComponentExchange(native, s, hidden)
    stocks, full_words, routes = {}, {}, {}

    def run(host, **arguments):
        with observer.installed(width, **arguments):
            result = native(worlds[host])
        return result

    def compare_host(host):
        assert all(same_words(before, after) for before, after in zip(native.route, routes[host], strict=True))
        assert observer.calls == {"adapter_input": 1, "qkv": 1, "up": 1, "adapter_output": 1}
        assert matching_words(observer.last, stocks[host])

    for host, x in worlds.items():
        full_words[host] = native(x)
        routes[host] = native.route
        captured = run(host)
        stocks[host] = observer.last
        assert_same(full_words[host], captured)
        assert exact_layout(full_words[host]) == exact_layout(captured)
        assert observer.audit is None and observer.issued_rows is None
        assert_same(stocks[host].incoming, select_rows(x, s.union))
        assert stocks[host].up.dtype == dtype
        compare_host(host)
    corners = recombine_worlds(stocks)
    assert tuple(corners) == CORNERS
    assert_same(corners["RR"], stocks["removed"].outgoing)
    assert_same(corners["SS"], stocks["sham"].outgoing)
    assert not same_words(corners["RS"], corners["SR"])

    for host, own, opposite in (("removed", "R", "S"), ("sham", "S", "R")):
        reference = stocks[host]
        original = full_words[host]
        assert_same(run(host, reference=reference), original)
        compare_host(host)
        self_copy = run(host, group="union", reference=reference, x_donor=reference, u_donor=reference)
        assert_same(self_copy, original)
        assert observer.audit.self_replay_exact and observer.audit.changed_outgoing_rows == 0
        compare_host(host)
        for corner in CORNERS:
            x_host, u_host = (HOSTS["RS".index(branch)] for branch in corner)
            by_group = {}
            for group in SETS:
                positions, local = s.within(group)
                edited = run(host, group=group, reference=reference, x_donor=stocks[x_host], u_donor=stocks[u_host])
                compare_host(host)
                assert same_outside(original, edited, positions)
                assert exact_layout(original) == exact_layout(edited)
                assert_same(select_rows(edited, positions), select_rows(corners[corner], local))
                assert_same(observer.issued_rows, select_rows(corners[corner], local))
                assert observer.audit.rows == len(positions)
                assert observer.audit.self_replay_exact == (corner == 2*own)
                if corner != 2*own:
                    assert observer.audit.changed_outgoing_rows > 0
                by_group[group] = observer.issued_rows
            for group in ("W", "C"):
                assert_same(by_group[group], select_rows(by_group["union"], s.within(group)[1]))
            if corner in (opposite+own, own+opposite):
                optional = {"x_donor": stocks[x_host]} if corner[0] == opposite else {"u_donor": stocks[u_host]}
                edited = run(host, group="union", reference=reference, **optional)
                assert_same(select_rows(edited, s.union), corners[corner])
                compare_host(host)

        with observer.installed(width):
            suffix_edit = worlds[host].clone()
            suffix_edit[:, s.before+1:] -= 3.
            native(suffix_edit)
        assert matching_words(observer.last, reference)  # Exact causal independence of all source operands.

    reference = stocks[HOSTS[0]]
    donor = stocks[HOSTS[1]]

    def failure(call, exception, message):
        rejects(call, exception, message)
        assert observer.calls == {} and observer.last is observer.issued_rows is observer.audit is None
        assert not native._forward_pre_hooks and not native._forward_hooks
        assert not native.qkv._forward_hooks and not native.up._forward_hooks
        assert_same(run(HOSTS[0]), full_words[HOSTS[0]])

    failure(lambda: run(HOSTS[0], reference=donor), ValueError, "true-host stock")
    limit = torch.finfo(torch.bfloat16).max
    with torch.no_grad():
        high_x = torch.full_like(reference.incoming, limit)
        low_x = -high_x
        high_u = torch.full_like(reference.up, limit)
        low_u = -high_u
        finite = {"removed": replace(reference, incoming=high_x, up=low_u, outgoing=represented_add(high_x, low_u)),
                  "sham": replace(reference, incoming=low_x, up=high_u, outgoing=represented_add(low_x, high_u))}
    rejects(lambda: recombine_worlds(finite), ValueError, "became nonfinite")
    failure(lambda: run(HOSTS[0], group="W", reference=reference,
                        x_donor=replace(donor, positions=SourcePositions((1, 4, 6), (2, 7), 8))),
            ValueError, "different native cut or range")
    altered = donor.up.clone()
    altered[:, 0, 0] += .75
    failure(lambda: run(HOSTS[0], group="C", reference=reference, u_donor=replace(donor, up=altered)),
            ValueError, "diagonal failed")
    for switch, exception, message in (("break_add", ValueError, "complete true-host"),
                                       ("skip_qkv", ValueError, "additive up after Q/K/V"),
                                       ("stop", RuntimeError, "invented forward failure")):
        def bad_path():
            setattr(native, switch, True)
            try:
                return run(HOSTS[0], group="W", reference=reference, u_donor=donor)
            finally:
                setattr(native, switch, False)
        failure(bad_path, exception, message)

    def no_call():
        with observer.installed(width):
            pass
    failure(no_call, ValueError, "incomplete single")

    def two_calls():
        with observer.installed(width):
            native(worlds[HOSTS[0]])
            native(worlds[HOSTS[0]])
    failure(two_calls, ValueError, "one finite batch-one")


@torch.inference_mode()
def main():
    torch.manual_seed(57)
    torch.set_num_threads(1)
    for up_dtype in (torch.bfloat16, torch.float32):
        for width, strided in ((10, False), (19, True)):
            verify_one(up_dtype, width, strided)
    print("Invented source-bank tests passed: exact host Q/K/V and cast/add, both diagonals, all W/C/union corners, "
          "unrelated rows/layout, BF16/FP32 write operands, causal suffix and fail-closed cleanup.")


if __name__ == "__main__":
    main()
