"""Verify generated gradient-slope, symmetry, and matched first-step receipts."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    scope = Path(__file__).resolve().parent
    repo = scope.parents[2]
    manifest = read(scope/'manifest.json')
    for file, expected in manifest['sha256'].items():
        assert digest((repo/file).read_bytes()) == expected
    result = repo/'results/general_benchmarks_evidence_loss'
    decoded = {}
    for tag in ('gradient_scale','zero_symmetry','zero_readout'):
        path = result/f'ld-generated-silu-{tag.replace("_","-")}.json.gz'
        original = gzip.decompress(path.read_bytes())
        assert digest(original)==manifest['source_output_sha256'][tag]==manifest['independent_replay_sha256'][tag]
        decoded[tag] = json.loads(original)
        assert decoded[tag]['generated_only']
        lock = read(scope/tag/'lock.json')
        assert lock['protocol_sha256']==digest((scope/tag/'protocol.json').read_bytes())
        assert lock['runner_sha256']==digest((scope/tag/'run.py').read_bytes())
        if tag != 'gradient_scale':
            assert lock['prior_source_sha256'] == digest((scope/'gradient_scale/run.py').read_bytes())
    gain = decoded['gradient_scale']
    assert gain['n_trainable_comparable']==104 and len(gain['separate_learning_curves'])==120
    assert gain['gradient_pass'] and len(gain['gradient_probes'])==6
    assert all(.9<=s['fit']['W_norm']<=1.1 and 1.8<=s['fit']['V_norm']<=2.2 for s in gain['gradient_probes'])
    symmetry = decoded['zero_symmetry']
    assert symmetry['exact_grouped_zero_stays_zero_all_six'] and len(symmetry['cells'])==36
    assert symmetry['stock_zero_end_complete_total']==383 and symmetry['stock_zero_end_complete_denominator']==384
    assert symmetry['stock_zero_any_nonzero_gradient']==6
    assert symmetry['maximum_nonzero_cross_check_absolute_gradient_difference'] < 1.e-13
    for row in symmetry['cells']:
        if row['accumulation']=='grouped' and row['scale']==0:
            assert row['maximum_parameter_gradient_abs']==0 and row['heldout']['96']['complete']==0
    readout = decoded['zero_readout']
    assert readout['same_zero_initial_scores_and_stationary_first_hidden_layer'] and len(readout['cells'])==288
    slope = readout['aligned_measured_log_slopes']
    assert 3.99<=slope['SGD']['at_low_scales']<=4.01 and 3.99<=slope['AdamW']['at_low_scales']<=4.01
    assert 2.<=slope['AdamW']['middle_scales']<=2.2
    for optimizer in ('SGD','AdamW'):
        small = [r for r in readout['cells'] if r['optimizer']==optimizer and r['scale']==.01]
        assert sum(r['raw_complete'] for r in small if r['layout']=='random')==0
        assert all(r['projected_positive']==64 for r in small)
        assert all(r['raw_complete']==64 for r in small if r['layout']=='paired_oracle')
    print('Verified three generated studies and the byte-exact repeat of every structured outcome.')


if __name__=='__main__':
    main()
