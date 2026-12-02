"""Fixed-table rank truncation and label-blind FP64 scoring."""
import numpy as np

WIDTHS = (17, 16, 8, 4)


def tables(beta):
    matrix = beta.astype(np.float64)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    if np.max(abs((u * s) @ vh - matrix)) > 1e-11:
        raise ValueError('E445 independent dense SVD reconstruction')
    arrangements = {r: matrix if r == WIDTHS[0] else (u[:, :r] * s[:r]) @ vh[:r] for r in WIDTHS}
    diagnostics = {}
    for r, approximation in arrangements.items():
        row_distance = np.linalg.norm(approximation - matrix, axis=1)
        residual = np.linalg.norm(approximation - matrix, 'fro')
        if not np.isclose(residual, np.linalg.norm(s[r:]), atol=1e-10, rtol=1e-8):
            raise ValueError('E445 exact tail singular-energy check')
        diagnostics[str(r)] = {'frobenius_residual_relative_to_full': float(residual / np.linalg.norm(matrix, 'fro')),
                               'max_row_l2_shift': float(row_distance.max()),
                               'score_change_bound_for_unit_keys': float(20 * row_distance.max())}
    return arrangements, {'singular_values_descending': s.tolist(), 'width_diagnostics': diagnostics}


def scores(query, key, qref, kref, offset, templates, table):
    result = np.empty(len(kref), dtype=np.float64)
    for row, (lo, hi) in enumerate(zip(offset[:-1], offset[1:], strict=True)):
        passages = key[kref[lo:hi]]
        original = passages @ query[qref[row]]
        residual = passages @ table[templates[row]]
        result[lo:hi] = 20 * (original + residual)
    if not np.isfinite(result).all():
        raise ValueError('E445 nonfinite scores')
    return result


def parity(observed, known, lengths, old_order, new_order):
    identical, topfive, total = 0, 0, len(observed) * (len(lengths) - 1)
    for lo, hi in zip(lengths[:-1], lengths[1:], strict=True):
        a, b = old_order[:, lo:hi], new_order[:, lo:hi]
        identical += int(np.all(a == b, axis=1).sum())
        topfive += int(np.all(a[:, :5] == b[:, :5], axis=1).sum())
    return {'max_abs_score_error': float(np.max(abs(observed - known))), 'query_seed_total': total,
            'exact_full_rank_lists': identical, 'exact_top5_rank_lists': topfive,
            'portable_rank_gate_passed': bool(topfive / total >= .99 and np.max(abs(observed - known)) <= .002)}
