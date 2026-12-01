"""Independently regenerate four O05 Sid table projections from signed bytes."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_bookworm import PLAN_PIN, ROOT, load_checked, write_json
from run import MAIN, bytes_sha, load_prior


def read_projection(path):
    with gzip.open(path, 'rt', encoding='utf-8') as data:
        return json.load(data)


def main():
    plan = load_checked(ROOT / 'plan.json', PLAN_PIN)
    pins = plan['signed_cache_pins']
    load_prior(plan)
    import audit_main as parser
    inventory = load_checked(MAIN / 'snapshots/signed-budget.json', pins['original_signed_index_inventory'])
    releases = [row for row in inventory['releases'] if row['codename'] == 'sid' and
                row['requested_import'] in plan['original_requested_imports']]
    assert [row['effective_import'] for row in releases] == plan['fixed_effective_archive_endpoints']
    checked = []
    with TemporaryDirectory(prefix='sid-o05-projections-', dir=ROOT) as scratch:
        existing = parser.PROJECTED
        parser.PROJECTED = Path(scratch)
        for release in releases:
            for name, pin in sorted(release['indexes'].items()):
                software_source = '/Sources.' in name
                kind = 'sources' if software_source else 'packages'
                parser.project(pin['sha256'], software_source, pin)
                projected = f'{pin["sha256"]}.{kind}.json.gz'
                assert read_projection(existing/projected) == read_projection(parser.PROJECTED/projected)
                checked.append({'effective_import': release['effective_import'], 'index_sha256': pin['sha256'],
                                'signed_compressed_bytes': pin['bytes'], 'projection_content_equal': True})
    assert len({row['index_sha256'] for row in checked}) == len(checked) == 4
    write_json(ROOT / 'cached-sid-projection-verification.json', {
        'protocol': 'kam-ld-debian-bookworm-o05-cached-sid-projection-verification-v1',
        'plan_sha256': PLAN_PIN,
        'verifier_code_sha256': bytes_sha(Path(__file__)),
        'projections': checked,
        'additional_download_bytes': 0,
        'no_model_inputs_or_oracle_rows_assembled': True,
    })
    print('All four cached Sid O05 projections exactly reproduced from their signed compressed inputs.')


if __name__ == '__main__':
    main()
