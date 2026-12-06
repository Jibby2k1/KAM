"""Exact frozen mixture endpoints and label-free geometry of nested records."""
import numpy as np

G = 0.03324692364810315
ETA = 0.316037864240066
FEATURES = (
    "valid_count", "added_weight", "appended_unseen_weight", "current_direction_l1",
    "current_direction_l2", "narrow_peak", "wide_peak", "narrow_local_agreement",
    "wide_minus_narrow_local_agreement", "local_peak", "retained_weight",
    "added_mean_match_depth", "base_mean_match_depth", "added_mean_log_age",
    "base_mean_log_age", "prefix_repeat",
)


def weights(bank):
    age, depth = bank[..., 2], bank[..., 3]
    valid = depth > 0
    scores = np.where(valid, .75*depth - .40*np.log1p(age/8.), -10000.)
    w = np.exp(scores-scores.max(1, keepdims=True))*valid
    return w / np.maximum(w.sum(1, keepdims=True), 1.)


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den>0)


def geometry(x, bank, observation_logp, record_logp, peak_logp):
    previous, current = bank.transpose(1, 0, 2, 3)
    w_n = np.pad(weights(current[:, :12]), ((0, 0), (0, 12)))
    w_w = weights(current)
    all_weights = weights(previous[:, :12])
    compatible = previous[:, :12, 0] == x[:, -1, None]
    healthy = (previous[:, :12, 3] > 0).any(1)
    evidence = all_weights * compatible
    seen_mass = evidence.sum(1)
    conditional = ratio(evidence, seen_mass[:, None])
    local_prev = np.exp(observation_logp)
    gate = ETA * ratio(G*seen_mass, (1-G*healthy)*local_prev + G*seen_mass)

    values = current[..., 0]
    valid = current[..., 3]>0
    groups = (values[:, :, None]==values[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    first = valid & ~np.tril(groups, k=-1).any(2)
    narrow = np.einsum("bij,bj->bi", groups, w_n)
    wide = np.einsum("bij,bj->bi", groups, w_w)
    delta = (wide-narrow)*first
    app = w_w[:, 12:]
    add_mass = app.sum(1)
    unseen = ~groups[:, 12:, :12].any(2)
    local = np.exp(record_logp)
    log_age = np.log1p(current[..., 2]/8.)
    z = np.column_stack((
        valid.sum(1)/24., add_mass, (app*unseen).sum(1),
        np.abs(delta).sum(1), np.linalg.norm(delta, axis=1),
        narrow.max(1), wide.max(1), (w_n*local).sum(1), ((w_w-w_n)*local).sum(1),
        np.exp(peak_logp), gate,
        ratio((app*current[:, 12:, 3]).sum(1), add_mass), (w_n*current[..., 3]).sum(1),
        ratio((app*log_age[:, 12:]).sum(1), add_mass), (w_n*log_age).sum(1),
        (x[:, :-1]==x[:, -1, None]).mean(1),
    ))
    assert z.shape == (len(x), len(FEATURES))
    return z, (w_n, w_w, conditional, gate)


def endpoints(y, bank, state, target_logp):
    narrow, wide, conditional, gate = state
    match = bank[:, 1, :, 0] == y[:, None]
    retained = (conditional*(bank[:, 0, :12, 1] == y[:, None])).sum(1)
    active = (bank[:, 1, :, 3]>0).any(1)
    p = np.exp(target_logp)
    common = (1-gate)*(1-G*active)*p + gate*retained
    coefficient = (1-gate)*G
    return common + coefficient*(narrow*match).sum(1), common + coefficient*(wide*match).sum(1)
