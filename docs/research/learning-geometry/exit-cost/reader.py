"""Small reference implementation. IDs are zero based, with special tokens removed."""
from collections import Counter
import numpy as np

def corpus_statistics(training, vocab_size=2046):
    """Build the smoothed prior and cosine table from independent token windows."""
    x = np.asarray(training, dtype=np.int64)
    if x.ndim != 2 or x.min() < 0 or x.max() >= vocab_size:
        raise ValueError("Expected a matrix of vocabulary IDs")
    prior = np.bincount(x.ravel(), minlength=vocab_size) + 0.5
    pairs = x[:, :-1] * vocab_size + x[:, 1:]
    c = np.bincount(pairs.ravel(), minlength=vocab_size**2).reshape(vocab_size, vocab_size)
    counts = np.hstack((c, c.T)).astype(float)
    independent = counts.sum(1, keepdims=True) * counts.sum(0)
    ppmi = np.log(np.maximum(1, counts * counts.sum() / np.maximum(1, independent)))
    ppmi /= np.maximum(1e-14, np.linalg.norm(ppmi, axis=1, keepdims=True))
    return prior / prior.sum(), ppmi @ ppmi.T

def forecast(prefix, prior, similarity, mode="self"):
    """Return a full probability distribution using only the visible prefix."""
    if mode not in {"wb1", "split", "self"}:
        raise ValueError("Choose wb1, split or self")
    if len(prefix) < 3:
        return prior.copy()
    current = prefix[-1]
    slots = [j for j in range(1, len(prefix) - 1) if prefix[j] == current]
    counts = Counter(prefix[j + 1] for j in slots)
    if not counts:
        return prior.copy()
    candidates = list(counts)
    probability = prior * len(candidates)
    for symbol, count in counts.items():
        probability[symbol] += count
    probability /= probability.sum()
    if mode == "wb1" or len(candidates) < 2:
        return probability
    offset = np.zeros(len(candidates))
    for j in slots:
        weight = (2.28016893 if prefix[j-1] == prefix[-2]
                  else 1.03410317 * similarity[prefix[j-1], prefix[-2]])
        offset += weight * similarity[prefix[j+1], candidates]
    if mode == "self":
        offset /= max(1, counts[current])
    mass = probability[candidates].sum()
    tilted = probability[candidates] * np.exp(offset - offset.max())
    probability[candidates] = mass * tilted / tilted.sum()
    return probability
