"""Generated parity through the public adapter on the three matched routes."""

from hashlib import sha256

import torch

from kam_live_token_factorial import LiveTokenAdapter
from kam_pretrained_adapters import WIDTH
from route_control import fixed_route_write


def signature(tensor):
    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(152)
    archived = LiveTokenAdapter(2*WIDTH, "top4-silu", seed=31).bfloat16().eval()
    with torch.no_grad():
        archived.up.weight.copy_((torch.randn_like(archived.up.weight) / 16).bfloat16())
        archived.query_out.weight.copy_((torch.randn_like(archived.query_out.weight) / 16).bfloat16())
    short = torch.randn((1, 4, 2*WIDTH), dtype=torch.bfloat16)
    long = torch.randn((1, 11, 2*WIDTH), dtype=torch.bfloat16)
    basis = torch.eye(2*WIDTH, dtype=torch.float64)[:, :WIDTH]
    unchanged = {name: signature(value) for name, value in archived.state_dict().items()}
    with torch.no_grad():
        stock = signature(archived(long))
    short_words, long_words = {}, {}
    for route in ("soft-odd", "top4-odd", "top4-silu"):
        with fixed_route_write(archived, basis, route) as model:
            assert [name for name, value in model.named_parameters() if value.requires_grad] == ["up.coefficient"]
            assert signature(model.up.effective_weight()) == unchanged["up.weight"]
            short_words[route] = signature(model(short))
            active = model(long)
            long_words[route] = signature(active)
            active.float().square().mean().backward()
            assert bool(model.up.coefficient.grad.abs().sum() > 0.)
            assert model.down.weight.grad is model.qkv.weight.grad is model.query_out.weight.grad is None
    assert short_words["soft-odd"] == short_words["top4-odd"]
    assert long_words["soft-odd"] != long_words["top4-odd"]
    assert long_words["top4-silu"] == stock
    assert all(signature(value) == unchanged[name] for name,value in archived.state_dict().items())
    print("Verified current native adapter, rank-matched zero start, fixed route and isolated gradients.")


if __name__ == "__main__":
    main()
