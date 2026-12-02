"""Orthogonally control the diagonal update and anchored affine decay."""
from head_moments_e408 import HeadMoments


class FactorialHead(HeadMoments):
    def __init__(self, *args, role, **settings):
        super().__init__(*args, **settings)
        self.centered = role.startswith("centered-")
        self.anchored = role.endswith("-anchored")
        self.role = role

    def step(self, mu):
        torch = self.torch
        with torch.no_grad():
            x = self._offset(mu)
            if self.weight.grad is None or self.bias.grad is None:
                raise ValueError("affine factorial requires physical gradients")
            gw = self._double(self.weight.grad)
            gc = self._double(self.bias.grad)
            weight = self._double(self.weight)
            bias = self._double(self.bias)
            next_step = self.step_count + 1
            state = self._updated_effective_state(gw, gc)
            mw, vw, bound, relative = self._transport(state, x, next_step)
            graph = self._audit(x, state, mw, vw, bound, relative, (weight, bias, gw, gc))
            if self.lr != 0:
                if self.centered:
                    delta_w = self._adamw(torch.zeros_like(weight), mw, vw.clamp_min(0), next_step)
                    new_weight = self._adamw(weight, mw, vw.clamp_min(0), next_step)
                    new_bias = self._adamw(bias, state[1], state[3], next_step) - delta_w @ x
                else:
                    new_weight = self._adamw(weight, state[0], state[2], next_step)
                    new_bias = self._adamw(bias, state[1], state[3], next_step)
                if self.anchored:
                    new_bias = new_bias + (self.lr * self.weight_decay) * (self._w0 @ x)
                stored_weight = new_weight.to(dtype=self.weight.dtype)
                stored_bias = new_bias.to(dtype=self.bias.dtype)
                if not bool(torch.isfinite(stored_weight).all() & torch.isfinite(stored_bias).all()):
                    raise FloatingPointError("nonfinite physical storage after affine factorial")
                self.weight.copy_(stored_weight)
                self.bias.copy_(stored_bias)
            self.mW, self.mc, self.vW, self.vc, self.CWc = state
            self.step_count = next_step
            self.last_audit = graph
            return graph
