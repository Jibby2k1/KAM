"""Test whether GPU embeddings depend on same-shape peer inputs or row position."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


def main(repo, assets, output):
    dense = runpy.run_path(str(repo / 'scripts/replay_inputs/debian_gtr_dense_scout/dense_scout.py'))
    gtr = dense['GTR'](assets / 'model', 'mps')
    torch = gtr.torch
    decision = {'protocol': 'gtr-fp32-mps-batch-peer-bitwise-fixture-v1', 'labels_opened': False,
                'runner_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
                'protocol_sha256': sha256(Path(__file__).with_name('fixture-protocol.json').read_bytes()).hexdigest(),
                'seed': 2370664, 'cells': {}}
    rng = np.random.default_rng(decision['seed'])
    for width in (8, 16, 24, 32, 48, 64, 96, 128):
        batch = 128
        keep = 32
        lengths = rng.integers(2, width + 1, size=batch)
        lengths[0] = width
        mask = np.arange(width)[None, :] < lengths[:, None]
        tokens = np.where(mask, rng.integers(100, 5000, size=mask.shape), 0)
        tokens[np.arange(batch), lengths - 1] = 1
        alternate = tokens.copy()
        alternate[keep:] = np.where(mask[keep:], rng.integers(5000, 15000, size=mask[keep:].shape), 0)
        alternate[np.arange(keep, batch), lengths[keep:] - 1] = 1
        permutation = rng.permutation(batch)
        reverse = np.argsort(permutation)

        def embed(ids, valid):
            inputs = torch.tensor(ids, device=gtr.device, dtype=torch.long)
            active = torch.tensor(valid, device=gtr.device, dtype=torch.long)
            with torch.inference_mode():
                hidden = gtr.net(input_ids=inputs, attention_mask=active).last_hidden_state
                pooled = (hidden * active.unsqueeze(-1)).sum(1)
                return torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()

        reference = embed(tokens, mask)
        checks = {"repeat": (embed(tokens, mask), batch),
                  "different_peers_same_row": (embed(alternate, mask), keep),
                  "different_peers_permuted_rows": (embed(alternate[permutation], mask[permutation])[reverse], keep),
                  "eight_extra_padding_positions": (embed(np.pad(tokens, ((0, 0), (0, 8))),
                                                             np.pad(mask, ((0, 0), (0, 8)))), batch)}
        result = {}
        for case, (values, count) in checks.items():
            expected = reference[:count]
            measured = values[:count]
            delta = np.abs(expected - measured)
            exact = (expected.view(np.uint32) == measured.view(np.uint32)).all(axis=-1)
            result[case] = {'checked_rows': count, 'unequal_rows': int((~exact).sum()),
                            'maximum_absolute_error': float(delta.max())}
        decision['cells'][str(width)] = result
    decision['fully_exact_same_shape'] = all(
        measure['unequal_rows'] == 0 for row in decision['cells'].values()
        for name, measure in row.items() if name != 'eight_extra_padding_positions')
    with output.open('x', encoding='utf-8') as file:
        json.dump(decision, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps({'fully_exact_same_shape': decision['fully_exact_same_shape'],
                      'same_shape_max_error': max(m['maximum_absolute_error'] for row in decision['cells'].values()
                                                  for key, m in row.items() if key != 'eight_extra_padding_positions'),
                      'different_shape_max_error': max(row['eight_extra_padding_positions']['maximum_absolute_error']
                                                       for row in decision['cells'].values())}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('repo', 'assets', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.repo, args.assets, args.output)
