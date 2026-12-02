"""Authenticate original ranks and export only group-level ordinal capacity."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from types import SimpleNamespace

import numpy as np

from ordinal_e504 import attainable


HERE = Path(__file__).resolve().parent
E499_STAGE = '2f9c0dcaeb7c3238ac6b79395f8a8be987f2949e4032228e00998ddecfd507f4'
E499_GRADE = '9f7821b09b2ebc0161f3c9a969e0fa127902578f55b3f3ec6f263b17dca83c95'
STUDY = 'kam-mashqa-e504-ordinal-existential-oracle-v1'
SOURCE = {'README.md', 'PROSPECTIVE_E504.md', 'ordinal_e504.py', 'fixture_e504.py', 'GENERATED_E504.safe.json', 'owner_e504.py'}
OLD_PATHS = {'e484_source', 'e484_grade', 'e471_source', 'e471_grade', 'stock', 'corrected', 'tokens', 'materialization',
             'stock_selection', 'fit', 'calibration', 'owner'}
OLD_PINS = {'e484_grade_sha256', 'e471_grade_sha256', 'stock_sha256', 'corrected_sha256', 'e470_stage_sha256',
            'e470_protocol_sha256', 'e472_stage_sha256', 'e472_protocol_sha256', 'fit_sha256', 'calibration_sha256'}


def need(satisfied, reason):
    if not satisfied:
        raise ValueError('e504-' + reason)


def read_canonical(path, pin, *, owner=False):
    need(path.is_absolute() and path == path.resolve(strict=True) and path.is_file(), 'canonical-file')
    info = path.stat()
    need(info.st_size <= 2 * 1024**2 and (not owner or stat.S_IMODE(info.st_mode) == 0o600), 'bounded-owner-file')
    raw = path.read_bytes()
    need(len(raw) == info.st_size and sha256(raw).hexdigest() == pin, 'byte-digest')
    return raw


def manifest(base, name, pin):
    values = {}
    for row in read_canonical(base / name, pin).decode('ascii').splitlines():
        digest, member = row.split('  ', 1)
        path = base / member
        need(path.parent == base and member not in values, 'unique-stage-member')
        read_canonical(path, digest)
        values[member] = digest
    return values


def load_source(args):
    own = manifest(HERE, 'E504_STAGE.sha256', args.stage_sha256)
    need(own.keys() == SOURCE, 'source-package-roster')
    parent = args.e499_source
    manifest(parent, 'E499_STAGE.sha256', E499_STAGE)
    sys.path.insert(0, str(parent))
    import owner_e499 as inherited
    from endpoint_e499 import METHODS, compare_legacy, from_arrays
    need(Path(inherited.__file__).resolve() == parent / 'owner_e499.py', 'exact-original-adapter-import')
    return own, inherited, METHODS, compare_legacy, from_arrays


def measure(s, c, paired, seed_count):
    output = [[], []]
    for a, b in paired.pairs:
        first = slice(*paired.offsets[a:a+2])
        second = slice(*paired.offsets[b:b+2])
        left, right = paired.support[a] - paired.support[b], paired.support[b] - paired.support[a]
        for seed in range(seed_count):
            for bank, acc in zip((s, c), output, strict=True):
                acc.append(attainable(bank[seed, first], bank[seed, second], left, right))
    return output


def point(count, n):
    value = Fraction(count, n)
    return {'trials': count, 'exact_fraction': str(value), 'percent': 100 * float(value)}


def stratum(n, keys, methods, output, profiles, parent):
    results = {}
    for name, values in zip(methods, output, strict=True):
        pairs = [values[i] for i in keys]
        profile = [profiles[name][i] for i in keys]
        known = {'raw_strict': sum(p.raw_strict for p in profile),
                 'nominal_ratio_one': sum(p.nominal_sign > 0 for p in profile),
                 'exists_positive_linear_ratio': sum(p.exists for p in profile),
                 'uniform_positive_ratios': sum(p.uniform for p in profile)}
        fields = {'raw_strict': 'native_strict_reversal', 'nominal_ratio_one': 'nominal_oracle_ratio_one',
                  'exists_positive_linear_ratio': 'individually_feasible_some_positive_ratio',
                  'uniform_positive_ratios': 'uniform_over_all_positive_ratios'}
        need(all(parent['pooled'][name][v]['component_seed_count'] == known[k] for k, v in fields.items()),
             'prior-metric-parity-within-every-frozen-stratum')
        need(all(ok or not p.exists for (ok, _), p in zip(pairs, profile, strict=True)),
             'linear-ratio-feasibility-must-be-ordinal-feasible')
        reached = sum(ok for ok, _ in pairs)
        stats = {**known, 'exists_tie_preserving_ordinal_reexpression': reached,
                 'ordinal_feasible_with_no_positive_linear_ratio': reached - known['exists_positive_linear_ratio'],
                 'ordinally_impossible': n - reached}
        results[name] = {k: point(v, n) for k, v in stats.items()}
        results[name]['total_checked_forbidden_comparisons'] = sum(count for _, count in pairs)
    return results


def execute(args):
    own, inherited, methods, check_legacy, from_arrays = load_source(args)
    raw = read_canonical(args.config, args.config_sha256, owner=True)
    config = json.loads(raw)
    need(set(config) == OLD_PATHS | OLD_PINS and all(type(v) is str for v in config.values()), 'inherited-owner-config-roster')
    old = SimpleNamespace(**{k: Path(v) if k in OLD_PATHS else v for k, v in config.items()}, stage_sha256=E499_STAGE)
    parent, prior = inherited.source(old)
    e471, e484 = inherited.receipt_auth(old, parent, prior)
    previous = prior.document(args.e499_grade, E499_GRADE, private=True)
    prior.static_fields(previous, {'study': inherited.STUDY, 'stage_sha256': E499_STAGE,
                                   'stock_rank_sha256': old.stock_sha256, 'corrected_rank_sha256': old.corrected_sha256,
                                   'e471_grade_sha256': old.e471_grade_sha256, 'e484_grade_sha256': old.e484_grade_sha256,
                                   'both_full_blind_rank_files_authenticated_before_owner_keys': True, 'components': 772},
                        'e504-prior-native-result-pins')
    source, refs, offsets, s, sr, c, cr = inherited.bind_blind(old, prior)
    paired = prior.owner_keys(old, source, refs, offsets)
    seeds = len(prior.SEEDS)
    profile = from_arrays(s, sr, c, cr, paired, seeds)
    check_legacy(profile, e471, e484, seeds)
    data = measure(s, c, paired, seeds)
    masks = {'all_components': np.ones(len(paired.pairs), bool), 'union_fits_at_five': paired.union <= 5,
             'union_above_five': paired.union > 5, 'both_endpoint_supports_fit_at_five': paired.both_feasible,
             'some_endpoint_support_above_five': ~paired.both_feasible}
    need(masks.keys() == previous['strata'].keys() and len(paired.pairs) == 772, 'complete-original-strata')
    strata = {}
    for title, mask in masks.items():
        rows = np.flatnonzero(np.repeat(mask, seeds))
        earlier = previous['strata'][title]
        need(int(mask.sum()) == earlier['components'] and len(rows) == earlier['component_seed_trials'], 'full-original-mask')
        strata[title] = {'components': int(mask.sum()), 'methods': stratum(len(rows), rows, methods, data, profile, earlier)}
    release = {'study': STUDY, 'stage_sha256': args.stage_sha256, 'protocol_sha256': own['PROSPECTIVE_E504.md'],
               'e499_stage_sha256': E499_STAGE, 'e499_grade_sha256': E499_GRADE, 'e466_role': prior.ROLE,
               'components': len(paired.pairs), 'fit_seeds': list(prior.SEEDS), 'stock_rank_sha256': old.stock_sha256,
               'conditional_rank_sha256': old.corrected_sha256, 'prior_native_grade_unchanged': True,
               'all_new_ordinal_positive_cases_constructively_verified': True,
               'supports_opened_only_after_both_original_rank_checks': True, 'row_data_emitted': False,
               'label_conditioned_per_pair_oracle': True, 'strata': strata}
    path = args.output
    need(path.is_absolute() and path.parent == path.parent.resolve(strict=True), 'fresh-owner-output')
    wire = prior.wire(release)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(wire)
    return sha256(wire).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('e499-source', 'e499-grade', 'config', 'output'):
        parser.add_argument('--' + field, type=Path, required=True)
    for field in ('stage-sha256', 'config-sha256'):
        parser.add_argument('--' + field, required=True)
    try:
        print(execute(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, ImportError) as error:
        code = str(error)
        raise SystemExit(code if re.fullmatch(r'e(?:471|484|499|504)-[\w-]+', code) else 'e504-owner-validation-stopped') from None


if __name__ == '__main__':
    main()
