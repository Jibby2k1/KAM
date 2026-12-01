"""Verify the exact public aggregate and seal chain without opening private inputs."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECEIPTS = HERE / 'receipts'
ARMS = ('literal', 'anonymized', 'identity_only')
FAMILIES = {'cause-effect', 'instrument-agency', 'component-whole', 'message-topic'}
EXPECTED = {
    'apple': ('mlx', 'af44a8376301f964b8e33e6e217a68dd95d40ff7b53ed3c563b4dad8d63f4ce5'),
    'hpg': ('cuda', 'daf3d897b556c6438157c65643851bea5e565b8609237e416a53ac79f5906d49'),
}
BENIGN_RUNTIME = {
    'mlx': {'chat_enable_thinking', 'device', 'mlx', 'mlx-lm', 'model_revision', 'verified_assets_sha256'},
    'cuda': {'gpu', 'model', 'registered_model_pin', 'revision', 'tokenizers', 'torch', 'transformers'},
}
AGG_FIELDS = {'anonymization_effect', 'anonymized_retention_gate_passed', 'backend', 'cases', 'context_use_gate_passed',
              'families', 'intact_context_effect', 'pooled_pair_exact_match', 'runtime', 'score_seal_sha256'}
SEAL_FIELDS = {'backend', 'elapsed_seconds', 'gold_read', 'private_scores_sha256', 'runtime', 'trial_lock_sha256'}
SOURCE_FIELDS = {'n', 'pooled_complete_pairs', 'strict_unpooled_pairs', 'source_pooled_accuracy', 'raw_choice_accuracy',
                 'raw_choice_nll', 'mean_tokens', 'max_tokens', 'min_tokens'}
LOCK_FIELDS = {'backbone_loaders_sha256', 'code_sha256', 'gold_sha256', 'protocol_sha256', 'reader_sha256', 'source_admission_sha256'}
PIN = re.compile(r'[0-9a-f]{64}\Z')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def check_device(side, backend, expected):
    prefix = RECEIPTS / side
    aggregate = prefix.with_name(f'{side}-aggregate.json')
    score = prefix.with_name(f'{side}-score-seal.json')
    trial = prefix.with_name(f'{side}-trial-lock.json')
    assert digest(aggregate) == expected
    stats, seal, lock = map(load, (aggregate, score, trial))
    assert set(stats) == AGG_FIELDS and set(seal) == SEAL_FIELDS and set(lock) == LOCK_FIELDS
    assert set(seal['runtime']) == BENIGN_RUNTIME[backend] and stats['runtime'] == seal['runtime']
    assert seal['backend'] == stats['backend'] == backend and seal['gold_read'] is False
    assert math.isfinite(seal['elapsed_seconds']) and seal['elapsed_seconds'] > 0
    assert stats['score_seal_sha256'] == digest(score) and seal['trial_lock_sha256'] == digest(trial)
    assert PIN.fullmatch(seal['private_scores_sha256'])
    assert lock['protocol_sha256'] == digest(HERE / 'protocol.json')
    assert lock['code_sha256'] == digest(HERE / 'semeval_score.py')
    assert lock['source_admission_sha256'] == digest(ROOT / 'semeval_native_role_reader' / 'reader-receipt.json')
    source = load(ROOT / 'semeval_native_role_reader' / 'reader-receipt.json')['commitments_to_private_inputs']
    assert lock['reader_sha256'] == source['blind/portable-prompts.json']['sha256']
    assert lock['gold_sha256'] == source['truth/portable-directions.json']['sha256']
    assert lock['backbone_loaders_sha256'] == {
        'cuda': digest(ROOT / 'fewrel_llama_context_hpg' / 'score.py'),
        'mlx': digest(ROOT / 'fewrel_smollm3_role_replication' / 'replicate.py'),
    }
    assert stats['cases'] == 48 and set(stats['families']) == FAMILIES
    for rows in stats['families'].values():
        assert set(rows) == set(ARMS)
        for row in rows.values():
            assert set(row) == SOURCE_FIELDS and row['n'] == 12
            assert 0 <= row['strict_unpooled_pairs'] <= row['pooled_complete_pairs'] <= 12
            assert all(math.isfinite(row[name]) and 0 <= row[name] <= 1 for name in ('source_pooled_accuracy', 'raw_choice_accuracy'))
            assert math.isfinite(row['raw_choice_nll']) and row['raw_choice_nll'] >= 0
            assert 0 < row['min_tokens'] <= row['mean_tokens'] <= row['max_tokens']
    n = {a: sum(row[a]['pooled_complete_pairs'] for row in stats['families'].values()) for a in ARMS}
    assert stats['pooled_pair_exact_match'] == {a: n[a] / 48 for a in ARMS}
    for field, lhs, rhs in [('intact_context_effect', 'literal', 'identity_only'), ('anonymization_effect', 'anonymized', 'literal')]:
        contrast = stats[field]
        assert set(contrast) == {'delta', 'conditional_95_pct'}
        assert contrast['delta'] == (n[lhs] - n[rhs]) / 48
        lo, hi = contrast['conditional_95_pct']
        assert -1 <= lo <= contrast['delta'] <= hi <= 1
    body, names = stats['intact_context_effect'], stats['anonymization_effect']
    assert stats['context_use_gate_passed'] == (n['literal'] / 48 >= .40 and body['delta'] >= .10 and body['conditional_95_pct'][0] > 0)
    assert stats['anonymized_retention_gate_passed'] == (n['literal'] / 48 >= .40 and names['conditional_95_pct'][0] >= -.10)
    return n


def main():
    expected_paths = {'README.md', 'SHA256SUMS', 'protocol.json', 'semeval_score.py', 'freeze_trial.py',
                      'semeval-role.sbatch', 'verify_public.py', 'receipts/hpg-scheduling.txt'}
    expected_paths.update(f'receipts/{device}-{kind}.json' for device in EXPECTED for kind in ('aggregate', 'score-seal', 'trial-lock'))
    assert {p.relative_to(HERE).as_posix() for p in HERE.rglob('*') if p.is_file()} == expected_paths
    parsed_checksums = {}
    for line in (HERE / 'SHA256SUMS').read_text().splitlines():
        value, rel = line.split('  ',1)
        assert rel not in parsed_checksums and PIN.fullmatch(value)
        parsed_checksums[rel] = value
    assert set(parsed_checksums) == expected_paths - {'SHA256SUMS'}
    assert all(digest(HERE / rel) == pin for rel, pin in parsed_checksums.items())
    assert digest(RECEIPTS / 'apple-trial-lock.json') == digest(RECEIPTS / 'hpg-trial-lock.json')
    totals = {k: check_device(k, *arg) for k, arg in EXPECTED.items()}
    assert totals == {'apple': {'literal': 16, 'anonymized': 11, 'identity_only': 10},
                      'hpg': {'literal': 28, 'anonymized': 22, 'identity_only': 21}}
    assert (RECEIPTS / 'hpg-scheduling.txt').read_text().splitlines() == [
        'JobID|State|Account|Elapsed|ExitCode|Partition|AllocTRES',
        '53701513|COMPLETED|joel.harley|00:01:02|0:0|hpg-rtx6000|billing=4,cpu=4,gres/gpu=1,mem=40G,node=1',
    ]
    print('Exact source, model and run seals, public file allowlist, and both aggregate decisions verified.')


if __name__ == '__main__':
    main()
