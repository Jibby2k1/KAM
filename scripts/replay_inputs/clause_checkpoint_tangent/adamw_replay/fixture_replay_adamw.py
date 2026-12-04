"""Check finite product expansion and instrumentation on invented parameters."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import replay_adamw as replay


def must_fail(function, phrase):
    try:
        function()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError(f"expected rejection for {phrase}")


def factor_fixture():
    old = {"left": torch.tensor([[1., 2.], [-2., 3.]], dtype=torch.float64),
           "right": torch.tensor([[2., -1.], [4., 2.]], dtype=torch.float64),
           "out": torch.tensor([2., 3.], dtype=torch.float64)}
    delta = {"left": torch.tensor([[2., 1.], [4., 2.]], dtype=torch.float64),
             "right": torch.tensor([[1., 3.], [4., -2.]], dtype=torch.float64),
             "out": torch.tensor([3., -1.], dtype=torch.float64)}
    new = {key: old[key] + delta[key] for key in old}
    teacher = torch.tensor([[1., 0.], [0., 0.]], dtype=torch.float64)
    linear, high = replay.linear_terms(old, delta), replay.higher_terms(old, delta)
    target = replay.matrix(new) - replay.matrix(old)
    assert torch.equal(sum(linear.values()) + sum(high.values()), target)
    assert all(float(term.norm()) > 0 for term in high.values())
    result = replay.diagnose_step(old, new, delta, teacher, "full")
    assert result["finite_update_closure_max_abs_error"] == 0.
    assert result["higher_order_frobenius"] > 0
    assert result["euclidean_cosine"] < 0
    assert result["actual_linearized_step_cosine"] > 0


class ToyMatrix(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = torch.nn.Parameter(torch.tensor([[.25, -.5], [.125, .75]], dtype=torch.float32))

    def cost(self):
        target = torch.tensor([[1., 0.], [.25, -.5]])
        return (self.matrix - target).square().mean()


def instrumented_fixture():
    model, intact = ToyMatrix(), ToyMatrix()
    hooked = torch.optim.AdamW(model.parameters(), lr=replay.RATE, weight_decay=replay.DECAY)
    control = torch.optim.AdamW(intact.parameters(), lr=replay.RATE, weight_decay=replay.DECAY)
    observer = replay.Recorder(model, hooked)
    teacher = torch.tensor([[1., 0.], [0., 0.]], dtype=torch.float64)
    try:
        for _ in range(4):
            for current, optimizer in ((model, hooked), (intact, control)):
                optimizer.zero_grad(set_to_none=True)
                current.cost().backward()
                optimizer.step()
            replay.match_state(model.state_dict(), intact.state_dict())
            old, new, grads = observer.consume()
            assert torch.equal(new["matrix"], intact.matrix.detach().double())
            outcome = replay.diagnose_step(old, new, grads, teacher, "direct_matrix")
            assert 0 < outcome["euclidean_cosine"] <= 1 and outcome["actual_frobenius"] > 0
            for key, value in hooked.state[model.matrix].items():
                assert torch.equal(value, control.state[intact.matrix][key])
    finally:
        observer.close()
    assert not hooked._optimizer_step_pre_hooks and not hooked._optimizer_step_post_hooks
    frozen = replay.diagnose_step(new, new, grads, teacher, "direct_matrix")
    assert frozen["actual_zero"] and frozen["euclidean_cosine"] is None

    invalid_layout = model.matrix.detach().T.contiguous().T
    assert torch.equal(invalid_layout, model.matrix)
    must_fail(lambda: replay.match_state(model.state_dict(), {"matrix": invalid_layout}), "layout differs")
    fake = model.matrix.detach().clone()
    fake[0, 0] += .001
    must_fail(lambda: replay.match_state(model.state_dict(), {"matrix": fake}), "words differ")
    with TemporaryDirectory() as left, TemporaryDirectory() as right:
        original = Path(left) / "invented.pt"
        torch.save(intact.state_dict(), original)
        pin = sha256(original.read_bytes()).hexdigest()
        replay.checkpoint(model, Path(left), original.name, pin, Path(right))
        assert not list(Path(right).iterdir())


if __name__ == "__main__":
    torch.set_num_threads(1)
    factor_fixture()
    instrumented_fixture()
    print("PASS direct and crossed finite updates, raw checkpoint bytes/layout, zero movement, and observed/unobserved AdamW state parity")
