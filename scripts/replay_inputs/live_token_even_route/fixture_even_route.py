"""Exercise actual archived reader source with generated masked BF16 inputs."""

import torch

from even_intervention import EvenIntervention, same_words
from kam_live_token_factorial import LiveTokenAdapter
from route_observation import ObserveNativeRead, final_route_statistics


@torch.inference_mode()
def check():
    torch.manual_seed(781023)
    adapter = LiveTokenAdapter(24, "top4-silu", 781031).eval().bfloat16()
    adapter.query_out.weight.copy_(torch.randn_like(adapter.query_out.weight) * 0.25)
    adapter.up.weight.copy_(torch.randn_like(adapter.up.weight) * 0.25)
    inputs = torch.randn(3, 17, 24).bfloat16()
    adapter.mask = torch.tensor([[True] * 17,
                                 [False] * 2 + [True] * 2 + [False] * 12 + [True],
                                 [False] * 17])
    original = adapter(inputs)
    saved = {name: parameter.clone() for name, parameter in adapter.state_dict().items()}
    observer = ObserveNativeRead(adapter)
    results = {}
    for mode in ("stock", "odd", "amplify"):
        experiment = EvenIntervention(adapter, mode, audit=False)
        with experiment.installed():
            prior = adapter(inputs)
        with observer.installed(), experiment.installed():
            actual = adapter(inputs)
        assert observer.calls == experiment.calls == 1 and same_words(prior, actual)
        assert torch.isfinite(actual).all()
        results[mode] = observer.last
    counts = results["stock"].allowed.sum(-1)
    slots = results["stock"].selected.sum(-1)
    assert counts[:, 0].tolist() == [17, 3, 0] and slots[:, 0].tolist() == [4, 3, 0]

    stats = final_route_statistics(**results)
    assert stats["contestable_rows"].sum() == 4
    for mode in ("odd", "amplify"):
        expected = (results[mode].scores[results["stock"].allowed].double()
                    - results["stock"].scores[results["stock"].allowed].double()).square().sum()
        assert torch.allclose(stats[f"{mode}_raw_delta_sq"].sum(), expected, atol=1e-15, rtol=1e-15)
        assert stats[f"{mode}_raw_delta_sq"][2].sum() == 0
        assert stats[f"{mode}_changed_rows"][1:].sum() == 0
    assert same_words(original, adapter(inputs))
    assert all(same_words(saved[key], value) for key, value in adapter.state_dict().items())
    assert not adapter._forward_pre_hooks and not adapter._forward_hooks and not adapter.qkv._forward_hooks

    # In a true native cutoff tie the operator may pick any tied membership.
    # Equal score changes across keys do not falsely manufacture a strict gap.
    adapter.mask = None
    repeated = inputs[:1, :1].expand(-1, 11, -1).contiguous()
    for mode in results:
        with observer.installed(), EvenIntervention(adapter, mode, audit=False).installed():
            adapter(repeated)
        results[mode] = observer.last
    tied = final_route_statistics(**results)
    assert tied["stock_tied_boundary_rows"].sum() == 4
    assert tied["odd_gap_stable_rows"].sum() == tied["amplify_gap_stable_rows"].sum() == 0
    assert tied["odd_directional_gap_stable_rows"].sum() == tied["amplify_directional_gap_stable_rows"].sum() == 0
    print("Native CPU/BF16 dispatch, exact stock/top-four, masked support, finite dose and hook cleanup passed.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
