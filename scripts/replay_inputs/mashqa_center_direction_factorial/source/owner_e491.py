"""Re-authenticate the E487 native grade before its exact score-field diagnostic."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

import numpy as np

from factorial_e491 import METRICS, panel, reply, summarize


HERE = Path(__file__).resolve().parent
PROTOCOL = '9ed478870774c3a43aa8bd5cadaa7f0ccde3e3b899ab30e0c1a5e5fccd26f19c'
E487_STAGE = '7c7b6f24afed297198af1a50f880aebfec75fd8f4270b14e4401bb426b5b2f74'
STUDY = 'kam-mashqa-e491-center-direction-factorial-v1'
MEMBERS = {'README.md', 'PROSPECTIVE_E491.md', 'factorial_e491.py', 'owner_e491.py', 'fixture_e491.py', 'GENERATED_E491.safe.json'}


def manifest(path, pin):
    raw = path.read_bytes()
    reply(sha256(raw).hexdigest() == pin, 'manifest-digest')
    checked = {}
    for line in raw.decode('ascii').splitlines():
        digest, name = line.split('  ', 1)
        item = path.parent / name
        reply(item.is_relative_to(path.parent) and item.resolve(strict=True) == item
              and name not in checked and item.is_file() and sha256(item.read_bytes()).hexdigest() == digest,
              'manifest-source-file')
        checked[name] = digest
    return checked


def verify_source(a):
    gate = manifest(HERE / 'E491_STAGE.sha256', a.stage_sha256)
    reply(gate.keys() == MEMBERS and gate['PROSPECTIVE_E491.md'] == PROTOCOL, 'prospective-lock')
    reply(a.e487_source.is_absolute() and a.e487_source.resolve(strict=True) == a.e487_source, 'parent-path')
    manifest(a.e487_source / 'E487_STAGE.sha256', E487_STAGE)
    sys.path.insert(0, str(a.e487_source))
    import owner_e487 as original
    from metrics_e487 import informative
    reply(Path(original.__file__).resolve() == a.e487_source / 'owner_e487.py', 'unexpected-parent-import')
    original.stage(E487_STAGE)
    return original, informative


def scope_report(a):
    original, informative = verify_source(a)
    prior = original.prior
    published = prior.document(a.e487_grade, a.e487_grade_sha256)
    prior.static_fields(published, {'study': original.STUDY, 'stage_sha256': E487_STAGE,
                                   'protocol_sha256': original.PROTOCOL, 'role': prior.ROLE,
                                   'e486_stage_sha256': original.E486_STAGE, 'e486_rank_sha256': a.rank_sha256,
                                   'e486_selection_sha256': a.selection_sha256, 'e486_bridge_sha256': a.bridge_sha256,
                                   'e466_materialization_sha256': prior.E466_SOURCE, 'e466_encoding_sha256': prior.E466_ENCODING,
                                   'owner_keys_opened_after_all_rank_authentication': True}, 'e491-registered-native-grade')
    ranking, _, _ = original.trial(a)
    source, qref, kref, offsets, values, ranks = original.blind_inputs(a, ranking)
    paired = prior.owner_keys(a, source, kref, offsets)
    inf = informative(paired, qref, kref)
    scopes = {'all_components': np.ones(len(inf), bool), 'shared_unequal_informative': inf, 'other': ~inf,
              'union_at_most_5': paired.union <= 5, 'union_above_5': paired.union > 5,
              'both_endpoints_individually_fit_at_5': paired.both_feasible, 'some_endpoint_above_5': ~paired.both_feasible}
    seeds = original.SEEDS
    output, direction_sign = panel(values, ranks, paired, len(seeds))
    strata = {}
    for name, mask in scopes.items():
        measured = summarize(output, direction_sign, mask)
        reported = published['strata'][name]
        reply(measured['components'] == reported['components'], 'registered-stratum-parity')
        for arm, stats in (measured['arms'] or {}).items():
            for cell, estimate in (('ordinary', 'ordinary'), ('both', arm)):
                for field in METRICS:
                    reply(abs(stats['cell_means'][cell][field] - 100 * reported['means'][estimate][field]) <= 1e-12,
                          'registered-original-point-parity')
        strata[name] = measured
    return {'study': STUDY, 'role': prior.ROLE, 'protocol_sha256': PROTOCOL, 'stage_sha256': a.stage_sha256,
            'e487_grade_sha256': a.e487_grade_sha256, 'e487_stage_sha256': E487_STAGE,
            'e486_rank_sha256': a.rank_sha256, 'e486_selection_sha256': a.selection_sha256, 'e486_bridge_sha256': a.bridge_sha256,
            'e466_materialization_sha256': prior.E466_SOURCE, 'source_candidate_occurrences': prior.SCORE_SHAPE[1],
            'original_score_rosters_reproduced': len(seeds) * 3 * prior.SCORE_SHAPE[0], 'fit_seed_order': list(seeds),
            'pcg64_seed': 491091, 'paired_bootstrap_draws_per_scope': 20_000,
            'metric_unit': 'percentage_points_or_percent', 'diagnostic_uses_both_queries': True,
            'prior_grade_unchanged': True, 'owner_keys_opened_after_full_rank_authentication': True,
            'row_data_emitted': False, 'strata': strata}


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ('e487-source', 'e487-grade', 'rank', 'selection', 'bridge', 'tokens', 'materialization', 'owner', 'output'):
        cli.add_argument('--' + field, type=Path, required=True)
    for field in ('stage-sha256', 'e487-grade-sha256', 'rank-sha256', 'selection-sha256', 'bridge-sha256'):
        cli.add_argument('--' + field, required=True)
    args = cli.parse_args()
    try:
        result = scope_report(args)
        reply(args.output.is_absolute() and args.output.parent.resolve() == args.output.parent, 'output-path')
        from owner_e487 import prior
        raw = prior.wire(result)
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
        print(sha256(raw).hexdigest())
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, OverflowError) as exc:
        code = str(exc)
        raise SystemExit(code if re.fullmatch(r'e(?:471|487|491)-[a-zA-Z0-9_-]+', code)
                         else 'e491-owner-validation-stopped') from None


if __name__ == '__main__':
    main()
