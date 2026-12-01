"""Check the scoped simulation and limiting arithmetic without a dataset."""
from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path


def main():
    package = Path(__file__).resolve().parent
    repo = package.parents[2]
    fingerprints = json.loads((package / 'manifest.json').read_bytes())
    for file, expected in fingerprints.items():
        assert sha256((repo / file).read_bytes()).hexdigest() == expected
    result_path = repo / 'results/general_benchmarks_evidence_loss/ld-debian-six-block-design-sensitivity.json'
    output = json.loads(result_path.read_bytes())
    assert output['simulated_only'] and not output['training_and_domain_variance_modeled']
    assert output['independently_sampled_blocks'] == 6 and output['exact_randomization_configurations'] == 64
    assert output['replicates_per_cell'] == 80_000 and len(output['cells']) == 120
    for row in output['cells']:
        assert row['positive_exact_sign_flip'] == row['all_block_point_estimates_strictly_positive']
        assert row['both_and_sample_at_least_10_points'] <= row['both_confirmations']
        assert row['both_confirmations'] <= min(row['positive_exact_sign_flip'], row['positive_t_lower_endpoint'])
    limits = json.loads((package / 'limits.json').read_bytes())
    assert limits['simulated_experiment'] and len(limits['cells']) == 4
    for row in limits['cells']:
        chance = row['probability_positive_block']
        for n, value in row['designs'].items():
            required, blocks = value['required_positive_blocks'], int(n)
            chance_positive = sum(comb(blocks, i) * chance ** i * (1 - chance) ** (blocks - i)
                                  for i in range(required, blocks + 1))
            assert isclose(chance_positive, value['limit_positive_sign_decision'], rel_tol=1e-14)
            assert sum(comb(blocks, i) for i in range(required, blocks + 1)) * 2 / (2 ** blocks) <= .05
            assert sum(comb(blocks, i) for i in range(required - 1, blocks + 1)) * 2 / (2 ** blocks) > .05
    print('Verified the 120 simulated design cells and analytic block checks.')


if __name__ == '__main__':
    main()
