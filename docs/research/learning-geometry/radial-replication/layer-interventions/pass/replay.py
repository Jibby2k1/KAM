"""Verify receipts and archived first passes before reading final scores."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Replay verification requires Python assertions enabled.')

archive = Path('../xpiecejacobiancross-v1')
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('ss', 'sc', 'cs', 'cc')


def path(i, rule):
    rule = rule.lower()
    assert 0 <= i < 48 and rule in rules
    folder = archive / 'receipts' if rule[0] == rule[1] else root
    arch = ('dot', 'radial')[i // 24]
    return folder / f'{rule}{arch}-{49811+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in ('sc', 'cs')]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(file):
    rows = [line.split('  ', 1) for line in file.read_text().splitlines()]
    entries = {str(Path(name)): value for value, name in rows}
    assert len(entries) == len(rows) and entries
    return entries


def read(p):
    p = Path(p)
    data = p.read_bytes()
    assert manifest(Path(str(p)+'.sha256')) == {p.name: digest(data)}, p.name
    return np.load(io.BytesIO(data), allow_pickle=False)


def check_seals():
    for file, value in manifest(Path('ANALYSIS.sha256')).items():
        assert digest(Path(file).read_bytes()) == value, file
    run = manifest(Path('RUN.sha256'))
    shared = manifest(Path('shared.sha256'))
    assert (root/'RUN.sha256').read_bytes() == Path('RUN.sha256').read_bytes()
    snapshot = manifest(archive/'SNAPSHOT.sha256')
    assert digest((archive/'RUN.sha256').read_bytes()) == snapshot['RUN.sha256']
    old = manifest(archive/'RUN.sha256')
    assert run.keys() == old.keys()
    for file, value in run.items():
        if file in shared:
            assert value == shared[file], file
        else:
            assert digest(Path(file).read_bytes()) == value, file
        if file not in ('run.py', 'cut.sbatch', 'admit.py', 'PLAN.md'):
            assert value == old[file], file
    for i in range(48):
        for rule in ('ss', 'cc'):
            p = path(i, rule)
            assert digest(p.read_bytes()) == snapshot[str(p.relative_to(archive))], p.name


def accounting():
    jobs = (root/'base.jobs').read_text().splitlines()
    assert jobs == Path('submitted.log').read_text().splitlines()[2:]
    records = [line.split('|') for line in (root/'base.accounting').read_text().splitlines()]
    by_job = {row[0]: row[1:] for row in records}
    assert len(records) == len(by_job) == len(jobs) == 17
    seconds, bala, ids = 0, 0, []
    for line in jobs:
        job, account, ix = line.split(' ', 2)
        state, code, name, elapsed, resources = by_job.pop(job)
        assert state == 'COMPLETED' and code == '0:0' and name == account
        assert account in ('bala1s', 'uf-sps', 'uf-dsi', 'joel.harley')
        bala += int(account == 'bala1s')
        tres = dict(item.split('=', 1) for item in resources.split(','))
        assert tres['gres/gpu'] == tres['gres/gpu:l4'] == '1'
        seconds += int(elapsed)
        runs = ast.literal_eval(ix)
        ids.extend(runs)
        assert (root/f'slurm-{job}.out').read_text().splitlines() == [
            f+' complete' for i in runs for f in names(i)], job
    assert bala <= 2 and sorted(ids) == list(range(48))
    assert {p.name for p in root.glob('*.npz')} == {f for i in ids for f in names(i)}
    return len(jobs), seconds


def equal(x, y, context):
    assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), context


def first_pass(z, ref, label):
    for key in ('epochs', 'shared', 'head', 'init'):
        equal(z[key], ref[key], (label, key))
    for key, shape, end in [('trace', (7,), 5), ('rows', (2048, 7), 1024),
                            ('grads', (2048, 6), 1024), ('scales', (7, 6), 5)]:
        x, y = z[key], ref[key]
        assert x.shape == y.shape == shape, (label, key)
        equal(x[:end], y[:end], (label, key))
    for step in steps[:5]:
        for group in ('score', 'dev', 'geometry', 'gram'):
            key = f'{group}{step}'
            equal(z[key], ref[key], (label, key))


def gate():
    check_seals()
    jobs, seconds = accounting()
    for i in range(48):
        for switch, original in [('sc', 'ss'), ('cs', 'cc')]:
            with read(path(i, switch)) as z, read(path(i, original)) as ref:
                first_pass(z, ref, (i, switch))
    print('Verified archived SS/CC controls and 96 switched fits through update 1024.',
          jobs, 'jobs', seconds, 'L4 seconds')


def load():
    gate()
    main = np.empty((6, 4, 2, 2, 2, 1024, 5))
    for i in range(48):
        for rule in rules:
            # alt is the opposite of the final training map. It is C only
            # when the second pass was signed. Both have their own dev fits.
            key, dev = ('alt', 'altdev') if rule[1] == 's' else ('score2048', 'dev2048')
            with read(path(i, rule)) as z:
                score, calibration = z[key], z[dev]
                assert score.shape == (1024, 16) and score.dtype == np.float64
                assert np.isfinite(calibration).all() and .5 <= calibration[0] <= 2
                main[i%6, i%24//6, i//24, int(rule[0]=='c'), int(rule[1]=='c')] = score[:, :5]
    assert np.isfinite(main).all()
    return main


if __name__ == '__main__':
    gate()
