"""Verify paired CC/CS patch receipts against the two frozen study snapshots."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

archives = {'cc': Path('../xpiecewidthtransfer-v1'), 'cs': Path('../xpiecelayercross-v1')}
snapshots = {
    'cc': 'd8ed66ea5c201ab7133c90102318076beb689ffe50a6558e340c1935b2362721',
    'cs': '1de76273479d19bde66078c07b68f53aacfbc1b6c090dfc5d0b9c0c4b396e135'
}
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('cc', 'cs')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule, historical=False):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    folder = archives[rule] / 'receipts' if historical else root
    width = (192, 384)[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50111+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules] + [f'patch-{i}.npz']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(file):
    rows = [line.split('  ', 1) for line in file.read_text().splitlines()]
    entries = {str(Path(name)): value for value, name in rows}
    assert len(entries) == len(rows) and entries
    return entries


def read(p, expected=None):
    p = Path(p)
    data = p.read_bytes()
    if expected is not None:
        assert digest(data) == expected, p.name
    assert manifest(Path(str(p)+'.sha256')) == {p.name: digest(data)}, p.name
    return np.load(io.BytesIO(data), allow_pickle=False)


def check_seals():
    run = manifest(Path('RUN.sha256'))
    shared = manifest(Path('shared.sha256'))
    assert Path('RUN.sha256').read_bytes() == (root/'RUN.sha256').read_bytes()
    seals = manifest(Path('ANALYSIS.sha256'))
    assert 'RUN.sha256' in seals
    for name, value in seals.items():
        assert digest(Path(name).read_bytes()) == value, name
    for name, value in run.items():
        if name in shared:
            assert value == shared[name], name
        else:
            assert digest(Path(name).read_bytes()) == value, name

    common = {'shared.sha256', 'fresh.npy', 'measure.py', 'teacher.py', 'context.py',
              'calibration.py', 'base.py', 'prior.py', 'decoder.py', 'train.py', 'masks.py',
              'route.py'} | set(shared)
    assert common <= run.keys()
    refs = {}
    for rule, folder in archives.items():
        snapshot = folder/'SNAPSHOT.sha256'
        assert digest(snapshot.read_bytes()) == snapshots[rule], rule
        frozen = manifest(snapshot)
        for name in ('RUN.sha256', 'receipts/RUN.sha256', 'ANALYSIS.sha256'):
            assert digest((folder/name).read_bytes()) == frozen[name], (folder, name)
        old = manifest(folder/'RUN.sha256')
        for name in common:
            assert old[name] == run[name], (folder, name)
        for i in range(96):
            ref = path(i, rule, historical=True)
            refs[ref] = frozen[str(ref.relative_to(folder))]
    return refs


def accounting():
    jobs = (root/'base.jobs').read_text().splitlines()
    records = [line.split('|') for line in (root/'base.accounting').read_text().splitlines()]
    by_job = {row[0]: row[1:] for row in records}
    assert 1 <= len(records) == len(by_job) == len(jobs) <= 96
    seconds, ids = 0, []
    for line in jobs:
        job, account, ix = line.split(' ', 2)
        assert job.isdigit() and account in accounts
        state, code, name, elapsed, resources = by_job.pop(job)
        assert state == 'COMPLETED' and code == '0:0' and name == account
        tres = dict(item.split('=', 1) for item in resources.split(','))
        assert tres['gres/gpu'] == tres['gres/gpu:l4'] == '1'
        assert int(elapsed) > 0
        seconds += int(elapsed)
        runs = ast.literal_eval(ix)
        assert isinstance(runs, list) and runs and all(type(i) is int for i in runs)
        ids.extend(runs)
        assert (root/f'slurm-{job}.out').read_text().splitlines() == [
            f+' complete' for i in runs for f in names(i)], job
    assert not by_job and sorted(ids) == list(range(96))
    assert {p.name for p in root.glob('*.npz')} == {f for i in ids for f in names(i)}
    return len(jobs), seconds


def schedule(order):
    return np.array([digest(np.random.default_rng(50121+order*2+j).permutation(32768)
                            .astype('<i8').tobytes()) for j in range(2)])


def recipient(i, rule, refs, hashes):
    """Check retraining and return the clamp-only reference at the archived temperature."""
    p, ref = path(i, rule), path(i, rule, historical=True)
    key, dev = ('score2048', 'dev2048') if rule == 'cc' else ('alt', 'altdev')
    with read(p) as z, read(ref, refs[ref]) as old:
        assert z['count'] == (1712004, 5191428)[i//48]
        np.testing.assert_array_equal(z['epochs'], hashes)
        assert z['trace'].shape == (len(steps),)
        assert z['rows'].shape == (2048, 7) and z['grads'].shape == (2048, 6)
        assert z['scales'].shape == (len(steps), 6) and (z['scales'][0] == 0).all()
        assert 0 < z['fit_seconds'] <= z['all_seconds']
        for field in z.files:
            a = z[field]
            if a.dtype.kind == 'f':
                assert np.isfinite(a).all(), (p.name, field)
        for field in ('init', 'shared', 'head', 'epochs', 'trace', 'count', 'scales', dev):
            np.testing.assert_array_equal(z[field], old[field], err_msg=f'{p.name} {field}')
        assert z[dev].shape == (6,) and .5 <= z[dev][0] <= 2.
        for data in (z, old):
            assert data[key].shape == (1024, 16) and data[key].dtype == np.float64
        own = old[key][:, [1, 3]]
        np.testing.assert_allclose(z[key][:, [1, 3]], own, rtol=0, atol=1e-10,
                                   equal_nan=False, err_msg=p.name)
        start = [z[k] for k in ('init', 'shared', 'head', 'dev0', 'score0', 'gram0')]
        return start, old['trace'], old[dev][0], own


def task(i, refs, hashes):
    recipients = [recipient(i, rule, refs, hashes) for rule in rules]
    for cc, cs in zip(recipients[0][0], recipients[1][0]):
        np.testing.assert_array_equal(cc, cs)
    assert recipients[0][1][0] == recipients[1][1][0]
    with read(root/f'patch-{i}.npz') as z:
        assert z['task'].shape == () and z['task'].dtype.kind in 'iu' and z['task'] == i
        restored = z['restored']
        assert restored.shape == (2,) and restored.dtype == np.bool_ and restored.all(), i
        assert z['beta'].dtype == np.float64 and z['beta'].shape == (2,)
        assert z['trace'].shape == (2, len(steps))
        score = z['score']
        assert score.dtype == np.float64 and score.shape == (2, 4, 1024, 2)
        assert np.isfinite(score).all() and (score >= 0).all()
        assert (score[..., 0] + 1e-10 >= score[..., 1]).all()
        assert (score[..., 1] <= np.log(2046) + 1e-10).all()
        for j, (_, trace, beta, own) in enumerate(recipients):
            np.testing.assert_array_equal(z['trace'][j], trace)
            assert z['beta'][j] == beta, (i, j)
            np.testing.assert_allclose(score[j, 0], own, atol=1e-10, rtol=0,
                                       equal_nan=False, err_msg=f'task {i} recipient {rules[j]}')
        return score


def load():
    """Axes: start, order, width, scorer, recipient, intervention, document, metric.

    Recipients CC and CS both evaluate with clamps. Intervention order is own,
    donor, own + J(donor-own), own - J(donor-own). Metrics are NLL and log rank.
    """
    refs = check_seals()
    jobs, seconds = accounting()
    hashes = [schedule(o) for o in range(4)]
    result = np.full((6, 4, 2, 2, 2, 4, 1024, 2), np.nan)
    for i in range(96):
        order = i%24//6
        result[i%6, order, i//48, i%48//24] = task(i, refs, hashes[order])
    assert np.isfinite(result).all()
    print('Verified 192 archived training traces, clamp-only temperatures and document scores,'
          ' and 192 exact restoration flags.', jobs, 'jobs', seconds, 'L4 seconds')
    return result


def gate():
    load()


if __name__ == '__main__':
    gate()
