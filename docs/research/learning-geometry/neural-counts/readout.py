"""Reference count readout for batched next-token logits. No archive dependencies."""
from collections import Counter, defaultdict
import torch

def apply_memory(logits, tokens, first, rule='log', gate=None, additional=None):
    """tokens[b,t] is visible to logits[b,t], which predicts position t+1.

    first and additional are positive scalar amplitudes after softplus.
    gate is a [batch,time] sigmoid output for the power rule.
    """
    if rule not in ('linear', 'self', 'log', 'power'):
        raise ValueError('Unknown rule')
    if rule == 'power' and gate is None:
        raise ValueError('Power rule requires a gate')
    additional = first if additional is None else additional
    adjusted = logits.clone()
    for b, row in enumerate(tokens.tolist()):
        seen = defaultdict(Counter)
        repeats = Counter()
        for t in range(2, len(row)):
            seen[(row[t-2], row[t-1])][row[t]] += 1
            if row[t-1] == row[t]:
                repeats[row[t]] += 1
            for token, count in seen[(row[t-1], row[t])].items():
                c = logits.new_tensor(count)
                if rule == 'linear':
                    value = c
                elif rule == 'self':
                    value = c / max(1, repeats[row[t]])
                elif rule == 'log':
                    value = torch.log2(1+c)
                else:
                    value = c ** (1-gate[b,t])
                adjusted[b,t,token] += first + additional * (value - 1)
    return adjusted
