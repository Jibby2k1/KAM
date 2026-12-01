"""Verify generated old-read preservation, convergence rates and finite replay."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    scope=Path(__file__).resolve().parent
    repo=scope.parents[2]
    manifest=read(scope/'manifest.json')
    for path, pin in manifest['sha256'].items():
        assert digest(repo/path)==pin
    archive=repo/'results/general_benchmarks_evidence_loss/ld-generated-overlapping-fixed-read-updates.json.gz'
    raw=gzip.decompress(archive.read_bytes())
    assert sha256(raw).hexdigest()==manifest['uncompressed_receipt_sha256']==manifest['independent_repeat_sha256']
    result=json.loads(raw)
    assert result['lock_sha256']==digest(scope/'lock.json') and result['generated_only']
    assert result['values_budget']==32 and result['top_k_each']==8 and len(result['rows'])==78
    assert result['max_trajectory_difference']<2e-12
    for row in result['rows']:
        for name, values in row['methods'].items():
            if name != 'native':
                assert values['largest_observed_old_read_delta']<2e-12
        if row['signed_control']:
            assert row['inner_product']==0 and row['methods']['native']['largest_observed_old_read_delta']<2e-12
    assert {name:item['agreed_updates_to_one_percent'] for name,item in result['summary']['7'].items()}=={
        'frozen_rows':44,'native':3,'projection_equal_gradient_norm':10,'projection_equal_residual_rate':3,
        'read_projection':23}
    assert result['summary']['7']['native']['max_old_read_abs_delta']==1.640625
    assert all(values['agreed_updates_to_one_percent'] is None for name,values in result['summary']['8'].items()
               if name!='native')
    print('Verified protected-read endpoint, numerical trajectory, and byte-exact independent replay.')


if __name__=='__main__':
    main()
