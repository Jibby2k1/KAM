"""Check generated width, precision and mean-normalization experiments."""
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    scope = Path(__file__).resolve().parent
    repo = scope.parents[2]
    for file, sha in read(scope/'manifest.json').items():
        assert digest(repo/file)==sha
    prior = scope.parent/'generated_silu_binding_signal/gradient_scale/run.py'
    grouped = scope.parent/'generated_silu_binding_signal/zero_symmetry/run.py'
    out = repo/'results/general_benchmarks_evidence_loss'
    width = read(out/'ld-generated-silu-rounding-width-layout.json')
    companion = read(out/'ld-generated-silu-rounding-nondyadic.json')
    mean = read(out/'ld-generated-silu-mean-placement.json')
    for section, result, label in (('width_audit',width,'lock_sha256'),('non_dyadic_companion',companion,'lock_sha256'),
                                   ('mean_placement',mean,'lock_sha256')):
        stage = scope/section
        lock = stage/'lock.json'
        pins = read(lock)
        assert result[label] == digest(lock)
        if 'sources' in pins:
            assert pins['sources']=={key:digest(path) for key,path in (
                ('prior',prior),('group',grouped),('protocol',stage/'protocol.json'),('script',stage/'run.py'))}
        else:
            assert pins['prior_source_sha256']==digest(prior)
            assert pins['protocol_sha256']==digest(stage/'protocol.json') and pins['runner_sha256']==digest(stage/'run.py')
    assert len(width['cells']) == 168 and len(companion['cells']) == 264
    assert all(row['grouped_exact'] for row in width['cells']+companion['cells'])
    assert {row['quartet_count'] for row in width['cells'] if row['native_nonzero_weights']}=={12}
    assert sum(row['native_nonzero_weights']>0 for row in width['cells'])==24
    assert all(row['native_nonzero_weights']>0 for row in companion['cells'])
    assert mean['scope_generated_only'] and len(mean['rows']) == 96
    assert mean['first_readout_always_exact']
    assert mean['mean_nonzero_cells'] == sum(row['mean_dW_max']>0 for row in mean['rows']) == 48
    assert mean['sum_then_divide_nonzero_cells'] == sum(row['sum_then_divide_dW_max']>0 for row in mean['rows']) == 0
    print('Verified all generated precision and reduction-order zero-gradient controls.')


if __name__=='__main__':
    main()
