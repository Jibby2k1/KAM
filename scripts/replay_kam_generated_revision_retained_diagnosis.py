#!/usr/bin/env python3
"""Verify or replay the generated retained-state diagnosis with the original canary."""

import argparse
from hashlib import sha256
from io import BytesIO
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results/general_benchmarks_evidence_loss'
PREFIX = 'ld-generated-revision-retained-diagnosis'
FROZEN = '6ab2dfe239533cdddf4832d07ad74d28bc0a486ba595977d28cad394e4eee317'
CANDIDATE = REPO / 'scripts/replay_inputs/generated_revision_retained_diagnosis'
REFERENCE = REPO / 'scripts/replay_inputs/persistent_revision_generated'
EXACT_CANARY = CANDIDATE / 'reference_exact/fit-canary.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_shape_and_evidence(lock):
    raw = json.loads((RESULTS / f'{PREFIX}-summary.json').read_bytes())
    cert = json.loads((RESULTS / f'{PREFIX}-margin-certificate.json').read_bytes())
    old = json.loads(EXACT_CANARY.read_bytes())
    public = json.loads((RESULTS / 'ld-persistent-revision-mlp-fit-canary.json').read_bytes())
    assert old['fit_trace'] == public['fit_trace'] and old['deployed_fit_scores'] == public['deployed_fit_scores']
    assert old['comparable_parameters'] == public['mlp_trainable_parameters']
    assert raw['original_source_hashes']['fit-canary.json'] == digest(EXACT_CANARY)
    dimensions = raw['dimensions']
    assert dimensions == {'cases':8,'views':40,'observations_per_view':36,'retained_bytes':320,'write_bytes_ceiling':8}
    assert raw['original_source_hashes']['revision_smoke.py'] == old['prototype_source_sha256']
    for step, point in raw['faithful_original_replay'].items():
        registered=old['fit_trace'][step]
        assert all(point[name] == registered[name] for name in ('joint_cases','presence_count','view_count'))
        assert abs(point['presence_bce'] - registered['presence_loss']) <= 2e-6
        assert abs(point['payload_bce'] - registered['payload_loss']) <= 2e-6
    initial, final = (raw['faithful_original_replay'][str(step)]['state_evidence']['36']['observability'] for step in (0,96))
    assert initial['different_label_collision_groups'] == 4 and initial['exact_view_ceiling_by_signature'] == 36
    assert final['distinct_state_query_pairs'] == final['exact_view_ceiling_by_signature'] == 40
    assert final['different_label_collision_groups'] == 0
    fixed=raw['fixed_append_control']
    assert fixed['retained_bytes'] == dimensions['retained_bytes'] and fixed['retained_clock_bytes'] == 1
    assert fixed['max_bytes_written_per_observation'] == 8 and fixed['actual_max_dirty_bytes_per_observation'] <= 8
    assert fixed['other_persistent_side_bits'] == 0 and fixed['fit_and_serialized_deployment_state_bitwise']
    assert fixed['training_parameters_each_arm'] == old['comparable_parameters'] == 32049
    assert fixed['typed_match_pretraining_exact_views'] == 40
    assert fixed['fit_traces']['fixed_append_raw_reader']['96']['view_count'] == 24
    assert fixed['fit_traces']['fixed_append_typed_conditioning']['96']['view_count'] == 38
    assert cert['original_canary_sha256'] == raw['original_source_hashes']['fit-canary.json']
    assert cert['affine_parameter_denominator'] == lock['signed_margin_check']['common_coefficient_denominator']
    assert not cert['unverified_classifiers'] and cert['exact_fit_views']=={'joint_cases':8,'presence_count':40,'view_count':40}
    assert [x['column'] for x in cert['solved_classifiers']] == list(range(17))
    assert [x['rows_certified'] for x in cert['solved_classifiers']] == [40]+[32]*16
    assert all(x['positive_integer_minimum_signed_margin'] > 0 for x in cert['solved_classifiers'])
    return raw, cert


def source_closure():
    manifest=RESULTS / f'{PREFIX}-manifest.json'
    assert digest(manifest)==FROZEN
    lock=json.loads(manifest.read_bytes())
    for group in ('source_sha256','artifact_sha256'):
        for file, expected in lock[group].items():
            assert digest(REPO/file)==expected, file
    pin=lock['kam_import_package']
    revision=f"{pin['git_commit']}:{pin['subtree']}"
    stored=subprocess.check_output(['git','-C',str(REPO),'rev-parse',revision],text=True).strip()
    assert stored==pin['git_tree']
    reference, certificate=validate_shape_and_evidence(lock)
    return lock, reference, certificate


def import_file(name, path):
    spec=importlib.util.spec_from_file_location(name, path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def replay(lock, output):
    output.mkdir(parents=True,exist_ok=False)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    pin=lock['kam_import_package']
    archive=subprocess.check_output(['git','-C',str(REPO),'archive',pin['git_commit'],pin['subtree']])
    with TemporaryDirectory(prefix='kam-retained-replay-') as td:
        with tarfile.open(fileobj=BytesIO(archive)) as content:
            for member in content.getmembers():
                path=Path(member.name)
                if path.is_absolute() or '..' in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError(f'Unsupported archive path {path}')
            content.extractall(td)
        sys.path.insert(0,td)
        source=import_file('diagnose',CANDIDATE/'diagnose.py')
        source.PROTOTYPE=REFERENCE/'revision_smoke.py'
        source.CANARY=CANDIDATE/'reference_exact/persistent_fit_smoke.py'
        source.ORIGINAL=EXACT_CANARY
        certificate=import_file('margin_certificate',CANDIDATE/'margin_certificate.py')
        oldargs=sys.argv[:]
        try:
            for runner, name in ((source,'summary.json'),(certificate,'margin-certificate.json')):
                sys.argv=[oldargs[0],'--report',str(output/name)]
                runner.main()
        finally:
            sys.argv=oldargs
    for kind in ('summary.json','margin-certificate.json'):
        archive=RESULTS/f'{PREFIX}-{kind}'
        print(f'{kind} replay SHA-256 {digest(output/kind)}; archived SHA-256 {digest(archive)}')
    print(f'CPU runtime {platform.system()} {platform.machine()}, Python {platform.python_version()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','replay'))
    parser.add_argument('--work',type=Path,help='fresh directory for regenerated results')
    args=parser.parse_args()
    if not __debug__ or sys.version_info < (3,10):
        parser.error('Use Python 3.10 or later with assertions enabled')
    lock, original, cert=source_closure()
    print(f"Verified {len(lock['source_sha256'])} exact input sources and the archived diagnosis. "
          f"Affine signs certified {cert['exact_fit_views']['view_count']}/{original['dimensions']['views']} generated fit views.")
    if args.action=='replay':
        if args.work is None:
            parser.error('replay requires --work')
        replay(lock,args.work.resolve())


if __name__=='__main__':
    main()
