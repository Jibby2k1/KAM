from hashlib import sha256
import json
from math import isclose
from pathlib import Path, PurePosixPath
from statistics import mean
import tarfile


ROOT = Path(__file__).resolve().parent
SEEDS = (731201, 731211, 731221)
SOURCE_HASH = 'efb4cecce3ed87e9e6202f20ca8f1e2b9969324b95446dbb5adfd0455b2fd134'
AGGREGATE_HASH = '7d3e93e97cf8335504314278759df5eb2a1a1a02c6ccfda51fceb026f6ac4cef'
ARCHIVE_HASH = '4fdc6244658b2bf46eeccf437492925badbe3de0ed2196cd10d3205f0dffcd48'
MANIFEST_HASH = 'e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_stage():
    path = ROOT / 'source-stage.tar.gz'
    assert digest(path) == ARCHIVE_HASH
    with tarfile.open(path) as archive:
        files = {PurePosixPath(item.name): item for item in archive.getmembers() if item.isfile()}
        manifest_path, = [p for p in files if p.name == 'E314_STAGE.sha256']
        with archive.extractfile(files.pop(manifest_path)) as stream:
            manifest = stream.read()
        assert sha256(manifest).hexdigest() == MANIFEST_HASH
        for line in manifest.decode().splitlines():
            expected, name = line.split('  ', 1)
            entry = files.pop(manifest_path.parent / name)
            with archive.extractfile(entry) as stream:
                assert sha256(stream.read()).hexdigest() == expected
        assert not files


def main():
    verify_stage()
    source_file = ROOT / 'receipts/source-receipt.json'
    score_file = ROOT / 'aggregate.json'
    assert digest(source_file) == SOURCE_HASH and digest(score_file) == AGGREGATE_HASH
    source, scores = read(source_file), read(score_file)
    assert scores['status'] == 'complete-official-development'
    assert scores['includes_no_raw_model_predictions'] and not scores['native_test_accessed']
    assert not source['native_test_accessed'] and not source['gold_field_explicitly_supplied_to_reader']
    assert scores['author_independent_per_item_and_global_parity']
    assert scores['source_wire_sha256'] == source['blind_wire_sha256']
    assert scores['source_geometry'] == source['geometry']
    assert scores['scopes'] == source['scopes'] == {
        'dev_components': 51, 'dev_rows': 1688, 'source_clean_components': 7, 'source_clean_rows': 447,
    }
    assert scores['source_geometry']['full_batches'] == 211
    assert scores['full_original_reader_rows_scored'] == 7 * 1688
    compared = scores['compared_models']
    assert len(compared) == 7
    admission_files = sorted((ROOT / 'receipts').glob('run-*/timing-admission.json'))
    assert len(admission_files) == 7
    seen = set()
    for admission_file in admission_files:
        admission = read(admission_file)
        terminal_file = admission_file.with_name('terminal.json')
        terminal = read(terminal_file)
        model = terminal['model_key']
        assert model not in seen and admission['model_key'] == model
        seen.add(model)
        assert terminal['status'] == 'complete' and terminal['rows'] == 1688 and not terminal['gold_accessed']
        assert terminal['source_receipt_sha256'] == admission['source_receipt_sha256'] == SOURCE_HASH
        assert terminal['lock_sha256'] == admission['lock_sha256'] == source['lock_sha256'] == scores['lock_sha256']
        assert digest(terminal_file) == scores['terminal_sha256'][model]
        assert digest(admission_file) == terminal['timing_admission_sha256']
        assert admission['go'] and admission['generated_b8_repeat_parity'] and admission['generated_b8_singleton_parity']
        assert not admission['native_wire_opened_before_admission'] and admission['projection_s'] <= 900
        assert admission['forced_physical_width'] == 422
    assert seen == set(compared)
    assert sum(row['cap_hits'] for row in compared.values()) == 1
    assert sum(row['normalized_blank_count'] for row in compared.values()) == 0

    def item(seed, arm, scope, field):
        return compared[f'{seed}-lower_lr_kl05-{arm}'][scope][field]

    for scope in ('official_development', 'prespecified_exact_clean_sensitivity'):
        for field in ('exact_match_percent', 'word_f1_percent'):
            for arm in ('kam', 'dot'):
                pooled = mean(item(seed, arm, scope, field) for seed in SEEDS)
                assert isclose(pooled, scores['three_seed_pooled'][arm][scope][field], abs_tol=1e-10)
            deltas = [item(seed, 'kam', scope, field) - item(seed, 'dot', scope, field) for seed in SEEDS]
            metric = field.removesuffix('_percent')
            if scope == 'official_development':
                paired = scores['full_development_paired'][metric]
                low, high = paired['crossed_paired_seed_and_component_95_pp']
                assert paired['components'] == 51 and paired['paired_checkpoint_seeds'] == 3
                assert paired['draws'] == 8192 and 0 < low < mean(deltas) < high
                assert isclose(mean(deltas), paired['kam_minus_dot_pp'], abs_tol=1e-10)
            else:
                paired = scores['small_scope_descriptive'][metric]
                assert isclose(mean(deltas), paired['point_pp'], abs_tol=1e-10)
            for seed, delta in zip(SEEDS, deltas):
                assert delta > 0 and isclose(delta, paired['per_seed_pp'][str(seed)], abs_tol=1e-10)
    print('Verified native ROPES public receipts and arithmetic for 7 models, 1,688 questions and 3 paired seeds.')


if __name__ == '__main__':
    main()
