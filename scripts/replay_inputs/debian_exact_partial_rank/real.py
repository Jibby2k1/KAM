"""Time exact partial final ranking on the unchanged frozen blind score pipeline."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
from run import partial_stable_descending, reference, score_fuse, timing


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def blind(path, digest):
    if fingerprint(path) != digest:
        raise ValueError('opaque corpus input fingerprint mismatch')
    return json.loads(gzip.decompress(path.read_bytes()))


def main(repo, scope, assets, prior, output):
    lock_path = Path(__file__).with_name('real-lock.json')
    lock = json.loads(lock_path.read_bytes())
    probes = {
        'real.py': Path(__file__), 'run.py': Path(__file__).with_name('run.py'),
        'real-protocol.json': Path(__file__).with_name('real-protocol.json'),
        'dense_scout.py': repo / 'scripts/replay_inputs/debian_gtr_dense_scout/dense_scout.py',
        'scout-source.py': repo / 'scripts/replay_inputs/debian_development_lexical_scout/scout-source.py',
        'assets.json': assets / 'assets.json', 'cache-manifest.json': prior / 'manifest.json',
    }
    for key, file in probes.items():
        assert fingerprint(file) == lock['files'][key]
    dense_src = runpy.run_path(str(probes['dense_scout.py']))
    lexical = SimpleNamespace(**runpy.run_path(str(probes['scout-source.py'])))
    assert dense_src['verify_assets'](lexical, assets)
    banks = blind(scope / 'restricted/augmented-banks.json.gz', lock['bank_sha256'])
    queries = blind(scope / 'restricted/blind-queries.json.gz', lock['queries_sha256'])
    prior_meta = json.loads(probes['cache-manifest.json'].read_bytes())
    assert prior_meta['candidate_source_sha256'] == lock['bank_sha256']
    assert prior_meta['asset_manifest_sha256'] == lock['files']['assets.json']
    assert fingerprint(prior / 'vectors.npy') == prior_meta['vector_sha256']
    array = np.load(prior / 'vectors.npy', allow_pickle=False)
    assert array.dtype == np.float32 and np.isfinite(array).all()
    texts, maps = dense_src['content_map'](banks)
    positions = {key: index for index, (key, _, _) in enumerate(prior_meta['rows'])}
    assert len(array) == len(positions) == len(texts) and set(positions) == set(texts)
    assert len(queries) == 652
    encoder = dense_src['GTR'](assets / 'model', 'cpu')
    torch = encoder.torch
    operations = {'reference': reference, 'partial': partial_stable_descending}
    rng = np.random.default_rng(64093112)
    checks, clocks = {}, {}
    lex_ranker = dense_src['full_ranker'](lexical)
    for ordinal, (bank, (_, keys)) in enumerate(zip(banks, maps, strict=True)):
        vectors = torch.from_numpy(array[[positions[key] for key in keys]])
        lex_index = lexical.Index(bank['profiles'])
        query_rows = [words for slot, words in queries.values() if slot == ordinal]
        embedded = torch.cat([encoder.encode([' '.join(row) for row in query_rows[i:i+64]])
                              for i in range(0, len(query_rows), 64)])
        with torch.inference_mode():
            scores = (embedded @ vectors.T).numpy()
        assert np.isfinite(scores).all()
        lexical_ranks = [lex_ranker(lex_index, words) for words in query_rows]
        dense_ranks = np.argsort(-scores, axis=1, kind='stable')
        number_changed = {name: 0 for name in ('dense', 'hybrid')}
        for raw, l, d in zip(scores, lexical_ranks, dense_ranks, strict=True):
            fused = score_fuse(l, d)
            for arm, values in (('dense', raw), ('hybrid', fused)):
                number_changed[arm] += not np.array_equal(reference(values, 128),
                                                           partial_stable_descending(values, 128))
        timed_rows = np.sort(rng.choice(len(scores), size=32, replace=False))
        checks[ordinal] = {'comparisons': len(scores), 'ordered_row_mismatches': number_changed,
                           'candidate_width': len(keys)}
        closures = {
            'dense_top_128': lambda select: np.stack([select(scores[i], 128) for i in timed_rows]),
            'hybrid_post_base_rank': lambda select: np.stack([
                select(score_fuse(lexical_ranks[i], dense_ranks[i]), 128) for i in timed_rows]),
            'hybrid_post_query_encoding': lambda select: np.stack([
                select(score_fuse(lex_ranker(lex_index, query_rows[i]), np.argsort(-raw, kind='stable')), 128)
                for i, raw in zip(timed_rows, (embedded[timed_rows] @ vectors.T).numpy(), strict=True)]),
        }
        clocks[ordinal] = {name: timing({arm: lambda op=op: op_closure(op)
                                         for arm, op in operations.items()}, rng, repeats=8)
                           for name, op_closure in closures.items()}
        del embedded, scores, dense_ranks, lexical_ranks, vectors
    exact = all(not any(row['ordered_row_mismatches'].values()) for row in checks.values())
    whole_gate = all(cell['hybrid_post_query_encoding']['median_paired_fractional_savings'] >= .03
                     for cell in clocks.values())
    result = {'protocol': lock['protocol'], 'source_lock_sha256': fingerprint(lock_path),
              'actual_blind_input_data_used': True, 'model_fit_or_labels_read': False,
              'cached_device': prior_meta['numeric_device'], 'query_scoring_device': 'cpu',
              'parity': checks, 'latency': clocks, 'fidelity_gate_passed': exact,
              'post_encoding_full_ranking_timing_gate_passed': whole_gate}
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps({'checks': checks, 'paired_savings': {
        cap: {k: v['median_paired_fractional_savings'] for k, v in cells.items()}
        for cap, cells in clocks.items()}}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('repo','scope','assets','prior','output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.repo, args.scope, args.assets, args.prior, args.output)
