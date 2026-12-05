"""A direct GRU and signed-product reader with exactly matched trainable sizes."""
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 8
INPUTS = 9
ARMS = ("signed", "gru")


def pack(panel, device):
    def number(k, dtype=torch.float32):
        return torch.as_tensor(panel[k], dtype=dtype, device=device)
    visible = number("outcome")
    audit = F.one_hot(number("audit", torch.long), num_classes=2) * (visible != 0)[..., None]
    meta = torch.cat((number("badges")[:, None].expand(-1, visible.shape[1], -1),
                      number("hazard")[:, None, None].expand(-1, visible.shape[1], -1) * 4), dim=2)
    report_source = number("source", torch.long)
    report = number("report") * 2 - 1
    emitted = torch.cat((F.one_hot(report_source, num_classes=2), report[..., None]), dim=2)
    audits = torch.cat((audit, visible[..., None], meta), dim=2)
    return audits, emitted, report_source, report, number("hazard")


class Reader(nn.Module):
    def __init__(self, signed):
        super().__init__()
        self.signed = signed
        self.encoder = nn.GRU(INPUTS, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, trace=False):
        audits, emitted, source, report, hazard = x
        context = F.pad(emitted[:, :-1], (0, 0, 1, 0)) if self.signed else emitted
        y, _ = self.encoder(torch.cat((audits, context), dim=2))
        out = self.head(y)
        if not self.signed:
            return torch.sigmoid(out[..., 1] - out[..., 0])
        # Clip the log odds smoothly and keep the opposing report pair symmetric.
        odds = 6 * torch.tanh(out / 6)
        impulses = odds.gather(2, source[..., None]).squeeze(2) * report
        fact = torch.full_like(hazard, .5)
        priors, future = [], []
        for impulse in impulses.unbind(1):
            priors.append(fact)
            fact = revise(fact, impulse, hazard)
            future.append(fact)
        forecast = torch.stack(future, 1)
        return (forecast, odds, torch.stack(priors, 1)) if trace else forecast


def revise(prior, impulse, hazard):
    post = torch.sigmoid(torch.logit(prior, eps=1e-7) + impulse)
    return hazard + (1 - 2 * hazard) * post


def make(arm, seed, device):
    torch.manual_seed(seed)
    return Reader(arm == "signed").to(device)
