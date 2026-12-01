"""Check the scoped aggregate and the rejected exact-order decision."""
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    package = Path(__file__).resolve().parent
    repo = package.parents[2]
    manifest = read(package / 'publication-manifest.json')
    local_sources = {'dense_scout.py': package.parent / 'debian_gtr_dense_scout/dense_scout.py',
                     'scout-source.py': package.parent / 'debian_development_lexical_scout/scout-source.py',
                     **{path: package / path for path in ('run.py', 'protocol.json')}}
    for name, path in local_sources.items():
        assert digest(path) == manifest['public_run_sources'][name]
    assert read(package / 'lock.json')['sources'] == manifest['public_run_sources']
    padding_path = package / 'padding-audit.json'
    assert digest(padding_path) == manifest['padding_audit_receipt_sha256']
    assert digest(package / 'padding_audit.py') == manifest['padding_audit_source_sha256']
    padding = read(padding_path)
    assert padding['cpu_untimed_input_labels_opened'] == 0 and padding['unique_texts'] == 37_256
    old = padding['policies']['published_word_sorted']
    new = padding['policies']['exact_token_sorted']
    assert old['useful_tokens'] == new['useful_tokens'] == 1_106_545
    assert old['allocated_tokens'] == 1_879_576 and new['allocated_tokens'] == 1_113_480
    result_path = repo / 'results/general_benchmarks_evidence_loss/ld-debian-gtr-token-bucketing-metal.json'
    assert digest(result_path) == manifest['metal_receipt_sha256']
    result = read(result_path)
    assert result['runner_sha256'] == manifest['original_run']['sources']['run.py']
    assert result['protocol_sha256'] == digest(package / 'protocol.json')
    assert result['input_sha256s'][0] == padding['candidate_bank_sha256']
    assert result['requests_checked'] == 652 and not result['model_fit_or_labels_read']
    assert len(result['timings_ms']) == len(result['candidate_wall_savings']) == 1
    clocks = result['timings_ms'][0]
    savings = (clocks['reference'] - clocks['token_bucket']) / clocks['reference']
    assert savings == result['candidate_wall_savings'][0] and 0.48 < savings < 0.481
    assert set(result['changes']) == {'dense', 'hybrid'}
    assert all(change == {'membership_row_differences': 0, 'ordered_row_differences': 2}
               for change in result['changes'].values())
    assert 0 < result['max_embedding_abs_drift'] < 2.5e-7
    assert not result['adoption_gate_passed']
    print('Verified the scoped inputs, preserved membership, and rejected exact-order adoption.')


if __name__ == '__main__':
    main()
