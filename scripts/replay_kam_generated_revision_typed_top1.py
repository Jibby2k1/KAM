#!/usr/bin/env python3
"""Verify the generated exact typed-key replay, calibration, and stale counterexample."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results/general_benchmarks_evidence_loss'
SOURCE = ROOT/'scripts/replay_inputs/generated_revision_typed_top1'
PREFIX = 'ld-generated-revision-typed-top1'
LOCK_SHA = '75dc209f529ead431cb729a291b6f29ba4fce420d7110d26ac1c98c3795db2df'
STATIC = {
    'fit-seal': 'db0c92ecbb13e74569381be407d25443f437fe37f9575ae466e17f9cd3809fb1',
    'calibration-seal': '036b43e691610825d5f766127c0808249cc940cb26da4e09a31b12ce1fea89d3',
    'endpoint': '41109cad6cf1190a1cb68b74c939c814c35a69ef5f02cec1f10fcbb4d898d734',
    'prefit-stale-fixture': '201cf5dad75d142772304d5d73e39fc4a6c8affebbf2cf86d7ee5afd8e1a8868',
    'verification': '4908f5e9cd851794830b1d3a45b5cc8b171361f5caa565f484b1952c68a66162',
    'independent-calibration-verification': 'a423c34fc3f09cf18a22b9323090e0690c3020098486e832a6d8a97f1e30ea27',
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    assert __debug__
    files = {'manifest': LOCK_SHA, **STATIC}
    provenance = read(RESULTS/f'{PREFIX}-provenance.json')
    assert provenance['stage_receipt_sha256'] == files
    for kind,pin in provenance['source_sha256'].items():
        assert digest(ROOT/kind)==pin
    old_manifest = ROOT/provenance['prior_study']['manifest_path']
    old_source = ROOT/provenance['prior_study']['exact_generator_source_path']
    assert digest(old_manifest)==provenance['prior_study']['manifest_sha256']
    assert digest(old_source)==read(old_manifest)['study_source_sha256']
    spec=importlib.util.spec_from_file_location('generated_typed_top1_audit',SOURCE/'verify_endpoint.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    with TemporaryDirectory(prefix='kam-typed-top1-') as stage:
        destination=Path(stage)
        for name,pin in files.items():
            original=RESULTS/f'{PREFIX}-{name}.json'
            assert digest(original)==pin
            (destination/f'{name}.json').write_bytes(original.read_bytes())
        computed=verifier.verify(destination,SOURCE/'study.py')
        assert computed==read(destination/'verification.json')
        calibration=read(destination/'independent-calibration-verification.json')
        assert calibration['calibration_only_access']=={'calibration_id':16,'calibration_near':24}
        assert len(calibration['direct_float32_candidates_and_selection_reproduced'])==3
    assert provenance['replay_audit']['scientific_endpoint_reproduced']
    print('Verified the typed guard, calibration-only threshold replay, stale fixture, paired gate, and CPU timing.')


if __name__=='__main__':main()
