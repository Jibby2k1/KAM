import torch

from kam.memory import SparseMemoryConfig, SparseSeparableMemory


def test_route_statistics_are_optional_and_observational():
    torch.manual_seed(945)
    config = SparseMemoryConfig(d_model=8,num_supports=16,top_k=4,gate_init=.25)
    memory = SparseSeparableMemory(config,seed=362)
    x = torch.randn(3,8,requires_grad=True)
    default = memory.route(x)
    silent = memory.route(x,return_diagnostics=False)
    assert default.diagnostics and not silent.diagnostics
    for name in ("indices","scores","weights"):
        torch.testing.assert_close(getattr(default,name),getattr(silent,name),rtol=0,atol=0)
    normal = memory(x)
    logged, stats = memory(x,return_diagnostics=True)
    assert stats.keys() >= default.diagnostics.keys()
    torch.testing.assert_close(normal,logged,rtol=0,atol=0)
    parameters=(x, *memory.parameters())
    no_metrics = torch.autograd.grad(normal.square().sum(),parameters)
    with_metrics = torch.autograd.grad(logged.square().sum(),parameters)
    assert all(torch.equal(a,b) for a,b in zip(no_metrics,with_metrics,strict=True))


def test_zero_gate_blocks_expert_grad_without_blocking_its_opening():
    memory = SparseSeparableMemory(SparseMemoryConfig(d_model=2,num_supports=2,top_k=1),seed=15)
    with torch.no_grad():
        memory.experts.values.fill_(2.)
    x = torch.tensor([[1.,0.]])
    memory(x).sum().backward()
    assert memory.gate.logit.grad.item() == 4.
    assert memory.experts.values.grad.count_nonzero() == 0
    assert memory.keys.grad.count_nonzero() == 0
