"""AdamW for a moving affine bias coordinate with effective-coordinate history."""

from math import isfinite, sqrt
from numbers import Real
from typing import NamedTuple


class CoordinateMoments(NamedTuple):
    mW: object
    mc: object
    vW: object
    vc: object
    audit: dict


class HeadMoments:
    """Own the head's optimizer history. The model itself keeps W and effective c.

    With fixed origin W0, the temporary bias coordinate at offset mu is
    b = c + (W - W0) @ mu. Offsets and the fixed origin have no gradient here.
    A step requires both effective-coordinate gradients and commits only after
    both rounded parameters and the transported moments pass the numeric gates.
    """

    def __init__(self, torch, weight, bias, w0, lr, betas, eps, weight_decay):
        self.torch = torch
        self.weight = weight
        self.bias = bias
        if (not all(torch.is_tensor(x) and x.is_floating_point() for x in (weight, bias, w0))
                or weight.ndim != 2 or bias.ndim != 1 or w0.shape != weight.shape
                or weight.shape[0] != bias.numel() or min(weight.shape) == 0
                or weight.device != bias.device):
            raise ValueError("expected same-device floating W[o,i], c[o] and a shaped W0")
        self.beta1, self.beta2 = betas
        if (not self._scalar(lr, 0, None) or not self._scalar(eps, 0, None) or eps == 0
                or not self._scalar(weight_decay, 0, None)
                or not all(self._scalar(beta, 0, 1) for beta in (self.beta1, self.beta2))):
            raise ValueError("invalid AdamW hyperparameters")
        self.lr = float(lr)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = float(self.beta1), float(self.beta2)
        self.step_count = 0
        self.last_audit = None
        with torch.no_grad():
            self._w0 = self._double(w0).clone()
            if not bool(torch.isfinite(self._w0).all().item()):
                raise ValueError("nonfinite fixed weight origin")
            self.mW = torch.zeros_like(self._w0)
            self.vW = torch.zeros_like(self._w0)
            self.CWc = torch.zeros_like(self._w0)
            self.mc = torch.zeros_like(bias, dtype=torch.float64)
            self.vc = torch.zeros_like(bias, dtype=torch.float64)
        self._precision = torch.finfo(torch.float64)
        self._smallest_subnormal = self._precision.tiny * self._precision.eps

    @staticmethod
    def _scalar(value, low, high):
        if not isinstance(value, Real) or isinstance(value, bool):
            return False
        try:
            return isfinite(value) and low <= value and (high is None or value < high)
        except OverflowError:
            return False

    def _double(self, value):
        return value.detach().to(device=self.weight.device, dtype=self.torch.float64)

    def _offset(self, mu):
        if not self.torch.is_tensor(mu) or not mu.is_floating_point() or mu.ndim != 1:
            raise ValueError("expected a floating offset vector")
        if mu.numel() != self.weight.shape[1]:
            raise ValueError("offset width differs from head input")
        return self._double(mu)

    def _updated_effective_state(self, gW, gc):
        torch = self.torch
        mW = torch.lerp(self.mW, gW, 1.0 - self.beta1)
        mc = torch.lerp(self.mc, gc, 1.0 - self.beta1)
        decay = 1.0 - self.beta2
        vW = self.vW.mul(self.beta2).addcmul_(gW, gW, value=decay)
        vc = self.vc.mul(self.beta2).addcmul_(gc, gc, value=decay)
        CWc = self.CWc.mul(self.beta2).addcmul_(gW, gc[:, None], value=decay)
        return mW, mc, vW, vc, CWc

    def _transport(self, state, mu, step_count):
        mW, mc, vW, vc, CWc = state
        mu = mu[None, :]
        mapped_mean = mW - mc[:, None] * mu
        quadratic = (vc[:, None] * mu) * mu
        mapped_second = vW - 2.0 * (CWc * mu) + quadratic
        # Scale the guard by the raw second-moment magnitudes before
        # cancellation. Cauchy bounds the magnitude of the cross-history by
        # sqrt(vW) * sqrt(vc). The step-dependent multiplier conservatively
        # allows FP64 accumulation and transport rounding, not local loss of
        # effective history or any negative value outside this envelope.
        relative = (8.0 * step_count + 32.0) * self._precision.eps
        if relative >= 0.01:
            raise ValueError("optimizer step count outside FP64 cancellation envelope")
        magnitude = vW.sqrt() + vc[:, None].sqrt() * mu.abs()
        bound = (magnitude * sqrt(relative)).square()
        bound = bound + (8.0 * step_count + 32.0) * self._smallest_subnormal
        return mapped_mean, mapped_second, bound, relative

    def _audit(self, offset, state, mapped_mean, mapped_second, bound, relative, parameters=()):
        torch = self.torch
        all_values = (offset, *state, mapped_mean, mapped_second, bound, *parameters)
        finite = torch.stack([torch.isfinite(x).all() for x in all_values]).all()
        vW, vc = state[2:4]
        nonnegative = (vW >= 0).all() & (vc >= 0).all()
        tolerance_pass = (mapped_second >= -bound).all()
        # Combine the success checks and measurements in one device read.
        row = torch.stack((finite, nonnegative, tolerance_pass, mapped_second.amin(), bound.amax(),
                           (mapped_second < 0).sum(), (-mapped_second).clamp_min(0).amax()))
        values = row.detach().cpu().tolist()
        if values[0] != 1 or values[1] != 1:
            raise FloatingPointError("nonfinite parameter or invalid effective moments")
        if values[2] != 1:
            raise FloatingPointError("transported second moment exceeded FP64 cancellation bound")
        return {
            "minimum_unclipped_second_moment": values[3],
            "maximum_absolute_second_moment_bound": values[4],
            "relative_cancellation_multiplier": relative,
            "clamped_second_moment_entries": int(values[5]),
            "maximum_clamped_second_moment": values[6],
        }

    def coordinate_bias(self, mu):
        """Read current b in FP64. Does not apply an optimizer step."""
        with self.torch.no_grad():
            x = self._offset(mu)
            coordinate = self._double(self.bias) + (self._double(self.weight) - self._w0) @ x
            if not bool(self.torch.isfinite(coordinate).all().item()):
                raise FloatingPointError("nonfinite moving bias")
            return coordinate

    def coordinate_moments(self, mu):
        """Read current-coordinate moments without changing either representation."""
        with self.torch.no_grad():
            x = self._offset(mu)
            state = (self.mW, self.mc, self.vW, self.vc, self.CWc)
            mW, raw_vW, bound, relative = self._transport(state, x, self.step_count)
            audit = self._audit(x, state, mW, raw_vW, bound, relative)
            return CoordinateMoments(mW, self.mc.clone(), raw_vW.clamp_min(0), self.vc.clone(), audit)

    def _adamw(self, parameter, first, second, step_count):
        correction1 = 1.0 - self.beta1 ** step_count
        root_correction2 = sqrt(1.0 - self.beta2 ** step_count)
        denom = second.sqrt().div_(root_correction2).add_(self.eps)
        output = parameter.mul(1.0 - self.lr * self.weight_decay)
        return output.addcdiv_(first, denom, value=-self.lr / correction1)

    def step(self, mu):
        """Update W and effective c from current .grad values. Return numeric audit."""
        torch = self.torch
        with torch.no_grad():
            x = self._offset(mu)
            if self.weight.grad is None or self.bias.grad is None:
                raise ValueError("a moving-coordinate head step requires W.grad and c.grad")
            if self.weight.grad.layout != torch.strided or self.bias.grad.layout != torch.strided:
                raise ValueError("a moving-coordinate head step requires dense gradients")
            gW, gc = self._double(self.weight.grad), self._double(self.bias.grad)
            W = self._double(self.weight)
            b = self._double(self.bias) + (W - self._w0) @ x
            next_count = self.step_count + 1
            state = self._updated_effective_state(gW, gc)
            mW, raw_vW, bound, relative = self._transport(state, x, next_count)
            inputs = (W, b, gW, gc)
            if self.lr == 0:
                audit = self._audit(x, state, mW, raw_vW, bound, relative, inputs)
            else:
                updated_W = self._adamw(W, mW, raw_vW.clamp_min(0), next_count)
                updated_b = self._adamw(b, state[1], state[3], next_count)
                stored_W = updated_W.to(dtype=self.weight.dtype)
                c = updated_b - (self._double(stored_W) - self._w0) @ x
                stored_c = c.to(dtype=self.bias.dtype)
                audit = self._audit(x, state, mW, raw_vW, bound, relative,
                                    (*inputs, updated_W, updated_b, stored_W, stored_c))
                self.weight.copy_(stored_W)
                self.bias.copy_(stored_c)
            self.mW, self.mc, self.vW, self.vc, self.CWc = state
            self.step_count = next_count
            self.last_audit = audit
            return audit
