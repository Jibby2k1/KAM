"""Offline CPU replay of the generated study. Optionally check opened aggregate scores."""
import argparse
import json
from pathlib import Path

from calibration_source import simulate
from plot_signed import draw
from test_distributions import run as distributions
from test_stream import test as streaming
from verify_products import verify_products

HERE = Path(__file__).resolve().parent


def main(output, membership=None, credit=None):
    if not __debug__:
        raise ValueError("Run with assertions enabled.")
    output.mkdir(parents=True, exist_ok=True)
    tests = distributions()
    streaming()
    result = simulate()
    assert result['passes']
    expected = json.loads((HERE / 'expected.json').read_text())
    assert set(expected) == set(result['source'])
    for name, values in result['source'].items():
        ref = expected[name]
        assert abs(values['conditional_information'] - ref['info']) < 1e-10
        for k, seed in enumerate(result['seeds']):
            delta = values['by_seed'][seed]['gain'] - ref['gains'][k]
            assert abs(delta) < 1e-7, (name, seed, delta)
    report = verify_products(result)
    assert report['checked'] == 24
    print('Generated law reproduced. Largest cross-implementation risk error',
          report['max_risk_difference'])
    draw(result, output / 'signed-odds.png')
    summary = {'source':result, 'distribution_tests':tests, 'crosscheck':report}
    if membership or credit:
        if not (membership and credit):
            raise ValueError("Supply both opened-panel aggregates together.")
        from check_aggregates import audit
        from plot_membership import plot
        from plot_product import render
        a = json.loads(membership.read_text())
        b = json.loads(credit.read_text())
        summary['opened'] = audit(a, b)
        plot(a, output / 'membership.png')
        render(b, output / 'product-credit.png')
    (output / 'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('replay'))
    parser.add_argument('--membership', type=Path)
    parser.add_argument('--credit', type=Path)
    args = parser.parse_args()
    main(args.out, args.membership, args.credit)
