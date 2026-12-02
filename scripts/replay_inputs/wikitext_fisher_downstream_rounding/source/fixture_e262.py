"""Independent dense Fisher, classification, and actual-model CPU generated fixture."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import torch

from precision_core import check_accuracy, derivative_controls, exact_fisher, finite_metrics, mechanism, score_panel
from probe_e262 import fixed_geometry, summary
from run_e249 import build, param_pin, write

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify_dense():
    g = torch.Generator().manual_seed(262871)
    a, d, e = [torch.randn((3, 7), dtype=torch.float64, generator=g) for _ in range(3)]
    f = lambda t: a + d*t + e*t.square()
    gold = torch.tensor([1, 3, 4])
    z, u = torch.func.jvp(f, (torch.tensor(0., dtype=torch.float64),), (torch.tensor(1., dtype=torch.float64),))
    fisher, nll = exact_fisher(z, u, gold)
    p = z.softmax(-1)
    cov = torch.diag_embed(p) - p[:, :, None]*p[:, None, :]
    want = torch.einsum('bi,bij,bj->b', d, cov, d)
    z1 = z.detach().requires_grad_(True)
    grad, = torch.autograd.grad(-z1.log_softmax(-1)[torch.arange(3), gold].sum(), z1)
    dense = float((want - fisher).abs().max())
    gradient = float((nll - (grad * d).sum(-1)).abs().max())
    assert dense < 1e-12 and gradient < 1e-12
    shifts = torch.randn((3, 2), generator=g, dtype=torch.float64)
    sf, sn = exact_fisher(z + shifts[:, :1], u + shifts[:, 1:], gold)
    assert max(float((sf - fisher).abs().max()), float((sn - nll).abs().max())) < 1e-12
    assert float(exact_fisher(z, shifts[:, :1].expand_as(u), gold)[0].abs().max()) < 1e-29
    theta = .025
    pair = finite_metrics(z, z + theta*d + theta*theta*e, z - theta*d + theta*theta*e, gold, theta)
    assert abs(pair['predictive_fisher'] - float(want.mean())) < 1e-12
    even = torch.einsum('bi,bij,bj->b', e, cov, e).mean() * theta**2
    assert abs(pair['even_centered_fisher_over_theta2'] - float(even)) < 1e-12
    return {'maximum_dense_fisher_error': dense, 'maximum_independent_nll_derivative_error': gradient,
            'all_class_shifts_invariant': True, 'exact_odd_even_quadratic_components': True}


def verify_regimes(lock):
    good, bad = [1.0, 1.1], [1.0, 1.3]
    assert mechanism([check_accuracy(x, 1., lock) for x in (bad, bad, bad)]) == 'FP32_reference_finite_angle_departure'
    assert mechanism([check_accuracy(x, 1., lock) for x in (bad, bad, good)]) == 'endpoint_rounding_sufficient_for_FP32_departure'
    assert mechanism([check_accuracy(x, 1., lock) for x in (bad, good, good)]) == 'native_stack_or_operating_point_departure'
    assert mechanism([check_accuracy(x, 1., lock) for x in (good, good, good)]) == 'all_lanes_locally_accurate'
    assert mechanism([check_accuracy(good, 1.e-12, lock)] * 3) == 'unresolved_low_JVP_Fisher'
    assert not check_accuracy([.81, 1.19], 1., lock)['within_tolerance']
    return True


def model_check(history, lock, original):
    sys.path.insert(0, str(history))
    from kam.phase6 import overnight_runner
    cfg = read('FIT_CONFIG_E243.json')
    g = torch.Generator().manual_seed(lock['generated_seed'])
    source = torch.randint(0, 256, (cfg['batch'], cfg['physical_row_bytes']), generator=g)
    x, y = source[:, :-1].contiguous(), source[:, 1:].contiguous()
    pos, noise = fixed_geometry(x, cfg, original, lock)
    model, optimizer, _ = build(overnight_runner, cfg, lock['arm'], lock['seeds'][0], device='cpu')
    del optimizer
    model.eval()
    pin = param_pin(model)
    generated = score_panel(model, x, y, pos, noise, original, lock)
    checks = derivative_controls(model, x, pos, noise, lock)
    assert generated == score_panel(model, x, y, pos, noise, original, lock)
    assert param_pin(model) == pin and 'conditioned' not in model.blocks[0].attn.__dict__
    collapsed = summary([{'diagnostic': generated}] * 3, lock)
    assert all(abs(collapsed[d]['exact_fp32_jvp_fisher_mean'] - generated['directions'][d]['exact_fp32_jvp_fisher']) < 1e-14
               for d in lock['directions'])
    return {'shape': [*x.shape, len(pos)], 'historical_bf16_geometry_and_exact_repeat': True,
            'norm_angle_and_e257_cast_endpoint_controls': True, 'model_params_intact_and_hook_removed': True,
            'compiled_cpu_controls': checks, 'cpu_torch': torch.__version__, 'L4_yet_unverified': True}


def main(a):
    torch.set_num_threads(1)
    lock = read('LOCK_E262.json')
    print(write(a.out, {'status': 'generated_fixture_pass', 'publisher_text_or_checkpoints_opened': False,
        'independent_exact_fisher': verify_dense(), 'classification_branches': verify_regimes(lock),
        'model': model_check(a.history, lock, read('LOCK_E257.json'))}))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--history', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    main(p.parse_args())
