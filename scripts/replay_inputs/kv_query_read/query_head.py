"""Compare a context-conditioned product with a parameter-matched additive read."""
import torch
from torch import nn

from state_forecast import WIDTH, Forecast, conditional, kl


class QueryForecast(nn.Module):
    def __init__(self, read_kind, state_kind="gru"):
        super().__init__()
        if read_kind not in ("additive", "product"):
            raise ValueError(read_kind)
        self.read_kind = read_kind
        self.encoder = Forecast(state_kind)
        del self.encoder.read, self.encoder.gain
        self.history = nn.Linear(WIDTH, WIDTH, bias=False)
        self.query = nn.Linear(2 * WIDTH, WIDTH, bias=True)
        nn.init.normal_(self.history.weight, std=.02)
        nn.init.normal_(self.query.weight, std=.02)
        nn.init.zeros_(self.query.bias)

    def forward(self, prefix, query, candidate, short, use_history=True):
        state = self.history(self.encoder.encode(prefix))[:, None]
        if not use_history:
            state = torch.zeros_like(state)
        previous = self.query(query)
        if self.read_kind == "additive":
            direction = state + previous
        else:
            # At zero state both arms give the same query-only score.
            # Near zero query the direct state path remains available.
            direction = previous + (1 + previous.tanh()) * state
        delta = torch.einsum("bqkd,bqd->bqk", candidate, direction) / WIDTH**.5
        return (short.clamp_min(1e-20).log() + delta).log_softmax(-1)


def training_loss(prediction, short, teacher, target, objective):
    if objective == "teacher":
        return kl(prediction, teacher).mean()
    if objective == "tokens":
        # Outside-shortlist targets contribute a constant under mass preservation.
        # Averaging over every position keeps the measured unit fixed.
        short_logp = conditional(short).clamp_min(1e-20).log()
        return -((prediction - short_logp) * target).sum(-1).mean()
    raise ValueError(objective)
