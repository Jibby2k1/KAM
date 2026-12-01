#!/usr/bin/env python3
"""Verify the sealed generated recency and OOD null comparison."""
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
PREFIX='ld-generated-revision-latest-event'
RESULTS=ROOT/'results/general_benchmarks_evidence_loss'
SOURCE=ROOT/'scripts/replay_inputs/generated_revision_latest_event'


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    assert __debug__
    provenance=json.loads((RESULTS/f'{PREFIX}-provenance.json').read_bytes())
    for path,dig in provenance['stage_source_sha256'].items():
        assert hash_file(SOURCE/path)==dig
    verify_file=SOURCE/'verify_endpoint.py'
    spec=importlib.util.spec_from_file_location('latest_event_verifier',verify_file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with TemporaryDirectory(prefix='kam-latest-event-') as td:
        stage=Path(td)
        for name,pin in provenance['stage_artifact_sha256'].items():
            src=RESULTS/f'{PREFIX}-{name}.json'; assert hash_file(src)==pin
            (stage/f'{name}.json').write_bytes(src.read_bytes())
        value=module.verify(stage,SOURCE/'study.py')
        expected=json.loads((stage/'verification.json').read_bytes())
        assert value==expected
    print('Verified latest-event and OOD null evidence, including the paired gate and timing.')


if __name__=='__main__':main()
