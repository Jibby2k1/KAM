"""Natural-data loss and write-row derivative for one fixed native B1 adapter."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.nn import functional as F


VIEWS = ("I", "S", "R")


@dataclass(frozen=True)
class WriteDerivative:
    loss: float
    positions: torch.Tensor
    features: torch.Tensor
    covectors: torch.Tensor


def require(condition, message):
    if not condition:
        raise ValueError(message)


def b1_target_logits(model, prompt, targets, *, adapter=None, mixed_precision=nullcontext):
    """Run one exact causal prompt and return only the supplied-answer logit rows."""
    require(prompt.ndim == targets.ndim == 1 and prompt.numel() > 0 and targets.numel() > 0
            and prompt.dtype == targets.dtype == torch.long and prompt.device == targets.device,
            "expected one prompt and one target on the same native device")
    words = torch.cat((prompt, targets[:-1])).unsqueeze(0)
    mask = torch.ones_like(words, dtype=torch.bool)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    if adapter is not None:
        require(adapter.mask is None, "adapter already has an active native mask")
        adapter.mask = mask
    try:
        with mixed_precision():
            result = model.model(input_ids=words, attention_mask=mask, position_ids=positions,
                                 past_key_values=None, use_cache=False)
            hidden = result.last_hidden_state
            require(result.past_key_values is None and hidden.shape[:2] == words.shape
                    and hidden.dtype == torch.bfloat16, "native B1 target path changed its storage or cache")
            logits = model.lm_head(hidden[0, -targets.numel():])
        require(logits.dtype == torch.bfloat16 and logits.shape == (targets.numel(), model.config.vocab_size)
                and bool(torch.isfinite(logits).all()), "native BF16 full-vocabulary target words changed")
        return logits
    finally:
        if adapter is not None:
            adapter.mask = None


def mean_token_nll(logits, targets):
    require(logits.ndim == 2 and targets.ndim == 1 and logits.shape[0] == len(targets)
            and len(targets) > 0 and targets.dtype == torch.long and targets.device == logits.device,
            "target tokens and native score rows must align")
    return F.cross_entropy(logits.float(), targets)


def mean_teacher_kl(student_logits, teacher_logits):
    require(student_logits.ndim == 2 and student_logits.shape == teacher_logits.shape
            and student_logits.device == teacher_logits.device and student_logits.shape[0] > 0
            and teacher_logits.requires_grad is False and not teacher_logits.is_inference(),
            "teacher logits must be a fixed ordinary tensor on the same native rows")
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    return (teacher.exp() * (teacher - student)).sum(dim=-1).mean()


def view_loss(view, logits, targets, teacher_logits=None):
    if view == "R":
        require(teacher_logits is not None, "the removed-witness update needs fixed untouched scores")
        return mean_teacher_kl(logits, teacher_logits)
    require(view in ("I", "S") and teacher_logits is None, "unknown or mismatched objective view")
    return mean_token_nll(logits, targets)


def capture_write_derivative(up, read_logits, objective):
    """Return the unweighted scalar's derivative for every physical native up row."""
    require(not torch.is_inference_mode_enabled(), "the derivative requires an ordinary autograd context")
    capture = []

    def bind_write(_module, args, output):
        require(not capture and len(args) == 1 and isinstance(output, torch.Tensor) and output.ndim == 3
                and args[0].shape[:2] == output.shape[:2] and output.shape[0] == 1
                and output.dtype == args[0].dtype == torch.bfloat16 and not output.is_inference(),
                "expected exactly one native BF16 B1 value write")
        features = args[0][0].detach()
        write = output.detach().requires_grad_(True)
        capture.extend((features, write))
        return write

    with torch.enable_grad():
        handle = up.register_forward_hook(bind_write)
        try:
            value = objective(read_logits())
        finally:
            handle.remove()
        require(len(capture) == 2 and value.ndim == 0 and value.requires_grad and bool(torch.isfinite(value)),
                "basis view did not yield one finite differentiable objective")
        features, write = capture
        derivative, = torch.autograd.grad(value, (write,))
    covectors = derivative[0].detach()
    require(covectors.shape[0] == features.shape[0] and bool(torch.isfinite(covectors).all())
            and bool(torch.isfinite(features).all()), "nonfinite or misaligned write covector rows")
    positions = torch.arange(features.shape[0], dtype=torch.long, device=features.device)
    return WriteDerivative(float(value.detach()), positions, features, covectors)


def coefficient_step(up, predict, targets, teacher, *, rate, max_grad_norm):
    """Take one scalar SGD step after collecting all three per-view gradients."""
    from same_rank_core import scalar_sgd_step

    parameter = up.coefficient
    require(parameter.grad is None and parameter.requires_grad and parameter.dtype == torch.float32,
            "expected a clean FP32 coefficient parameter")
    values = {}
    gradient = torch.zeros_like(parameter)
    with torch.enable_grad():
        for name in VIEWS:
            logits = predict(name)
            loss = view_loss(name, logits, targets, teacher if name == "R" else None)
            require(loss.requires_grad and bool(torch.isfinite(loss)), "invalid case objective before update")
            derivative, = torch.autograd.grad(loss, (parameter,))
            require(derivative.dtype == torch.float32 and bool(torch.isfinite(derivative).all()),
                    "invalid coefficient derivative before update")
            gradient.add_(derivative.detach(), alpha=0.5)
            values[name] = float(loss.detach())
    parameter.grad = gradient
    step = scalar_sgd_step(up, rate=rate, max_grad_norm=max_grad_norm)
    return step | {"loss_by_view": values}
