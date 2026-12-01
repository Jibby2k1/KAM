"""Check committed E177 aggregate source evidence without licensed passages or private roles."""
import json
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent


def digest(p):
    return sha256((root / p).read_bytes()).hexdigest()


def get(p):
    return json.loads((root / p).read_bytes())


def verify():
    plan = get('protocol.json')
    receipt = get('source-receipt.json')
    independent = get('locator-audit.json')
    assert digest('source-receipt.json') == independent['verified_blind_receipt_sha256']
    assert digest('build_wire.py') == receipt['builder_sha256']
    assert digest('protocol.json') == receipt['source_protocol_sha256']
    assert plan['qualified_groups'] == receipt['qualified_groups'] == 1214
    assert plan['available_disjoint_groups'] == receipt['remaining_unscored_eligible_groups'] == 830
    assert plan['excluded_e171_groups'] == receipt['prior_e171_excluded_groups'] == 384
    assert plan['rows'] == receipt['rows'] == receipt['groups'] == independent[
        'independently_reconstructed_source_rows'] == 384
    assert receipt['normalized_overlap_E164_rows'] == receipt['normalized_overlap_E171_rows'] == independent[
        'old_model_scored_panels_overlapping_exact_text'] == 0
    assert independent['exact_one_or_two_token_spans'] == 2 * receipt['rows']
    assert independent['exact_original_supports'] == len(plan['modes']) * receipt['rows']
    assert sum(v['rows'] for v in receipt['width_buckets']) == receipt['rows']
    assert sum((v['rows'] + plan['batch'] - 1) // plan['batch'] for v in receipt['width_buckets']) == (
        receipt['physical_b8_batches_per_view'])
    assert sum(int(n) * count for n, count in receipt['target_token_histogram'].items()) == (
        receipt['target_tokens']) == 480
    assert independent['exact_scored_query_key_sets'] == len(plan['modes']) * receipt['target_tokens'] == 1920
    assert receipt['gpu_actions'] == receipt['model_outputs_opened'] == 0
    assert independent['gpu_actions'] == independent['model_outputs_opened'] == independent['private_rows_exported'] == 0
    assert receipt['independent_semantic_irrelevance_review'] is False
    entries = [(digest_, filename) for digest_, filename in [
        row.split() for row in (root / 'SHA256SUMS').read_text().splitlines()]]
    assert {p.name for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS'} == {n for _, n in entries}
    assert all(digest(name) == expected for expected, name in entries)
    print('Verified E177 source package, 384 distinct groups, 768 exact spans and 1,920 scored query/key checks.')


if __name__ == '__main__':
    verify()
