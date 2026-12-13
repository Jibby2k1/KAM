"""Research fixture for separating signed activations and local backward operators."""
import torch as t

class Route(t.autograd.Function):
    @staticmethod
    def forward(ctx,value,surrogate):
        assert value.shape==surrogate.shape
        return value.clone()

    @staticmethod
    def backward(ctx,cotangent):
        return None,cotangent

def route(signed,bounded,forward_rule,backward_rule):
    d={'s':signed,'c':bounded}
    return Route.apply(d[forward_rule],d[backward_rule])
