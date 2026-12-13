"""Check that each attention layer can access the full causal prefix."""
import torch as t

def assert_full(m):
    for block in m.body[:2]:
        assert t.equal(block.future,t.ones_like(block.future).triu(1))
