import numpy as np
N=2046
def context_reference(fit, x):
    """Independent smoothing via sorted occurrences and distinct continuations."""
    y = x[:,1:]
    prior = np.bincount(fit[:,1:].ravel(), minlength=N).astype(float) + .5
    q = np.stack([(prior/prior.sum())[y]] * 2)
    for depth in (1, 2):
        def prefix(w):
            return w[:,:-1] if depth == 1 else w[:, :-2] * N + w[:,1:-1]
        corpus = np.sort((prefix(fit)*N + fit[:,depth:]).ravel())
        unique = corpus[np.r_[True, corpus[1:] != corpus[:-1]]]
        left = prefix(x)*N
        pair = left + x[:,depth:]
        total = corpus.searchsorted(left + N) - corpus.searchsorted(left)
        count = corpus.searchsorted(pair + 1) - corpus.searchsorted(pair)
        types = unique.searchsorted(left + N) - unique.searchsorted(left)
        for b, scale in enumerate((1, 2)):
            base = q[b, :, depth-1:]
            nonempty = total > 0
            smooth = scale*types[nonempty]
            base[nonempty] = ((count[nonempty]+smooth*base[nonempty]) /
                              (total[nonempty]+smooth))
    return -np.log(q)
