"""Authenticate the layer crossing and match its archived width-study controls."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

archive = Path('../xpiecewidthtransfer-v1')
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('ss', 'sc', 'cs', 'cc')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    folder = archive / 'receipts' if rule[0] == rule[1] else root
    width = (192, 384)[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50111+i%6}-{i%24//6}-L.npz'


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
    for prefix in (Path('.'), archive):
        run = prefix/'RUN.sha256'
        assert run.read_bytes() == (prefix/'receipts'/'RUN.sha256').read_bytes()
        seals = manifest(prefix/'ANALYSIS.sha256')
        assert seals['RUN.sha256'] == digest(run.read_bytes())
        if prefix == Path('.'):
            for name, value in seals.items():
                assert digest(Path(name).read_bytes()) == value, name
    run = manifest(Path('RUN.sha256'))
    old = manifest(archive/'RUN.sha256')
    shared = manifest(Path('shared.sha256'))
    assert run.keys() == old.keys()
    for file, value in run.items():
        if file in shared:
            assert value == shared[file], file
        else:
            assert digest(Path(file).read_bytes()) == value, file
        if file not in ('run.py', 'extra.py', 'residual.py', 'cut.sbatch', 'admit.py', 'PLAN.md'):
            assert value == old[file], file
    # A finalized width snapshot independently anchors its control hashes.
    if (archive/'SNAPSHOT.sha256').exists():
        snapshot = manifest(archive/'SNAPSHOT.sha256')
        for i in range(96):
            for rule in ('ss', 'cc'):
                p = path(i, rule)
                assert digest(p.read_bytes()) == snapshot[str(p.relative_to(archive))], p.name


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


def initial(z, label, hashes, count):
    assert z['count'] == count, label
    np.testing.assert_array_equal(z['epochs'], hashes)
    assert z['trace'].shape == (7,) and z['rows'].shape == (2048, 7)
    assert z['grads'].shape == (2048, 6) and z['scales'].shape == (7, 6)
    assert (z['scales'][0] == 0).all()
    for key in z.files:
        a = z[key]
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all(), (label, key)
    for step in steps:
        assert z[f'score{step}'].shape == (1024, 16)
        assert z[f'gram{step}'].shape == (2, 32, 32)
        assert z[f'geometry{step}'].shape == (2, 3, 5)
    for key in ['altdev']+[f'dev{j}' for j in steps]:
        diag = z[key]
        assert diag.shape == (6,) and .5 <= diag[0] <= 2 and diag[2] <= diag[1]+2e-6
    assert z['alt'].shape == (1024, 16)
    return [z[k] for k in ('init', 'shared', 'head', 'epochs', 'dev0', 'score0',
                           'geometry0', 'gram0')] + [z['trace'][0]]


def gate():
    check_seals()
    jobs, seconds = accounting()
    hashes = [schedule(o) for o in range(4)]
    for i in range(96):
        starts = []
        for rule in rules:
            with read(path(i, rule)) as z:
                starts.append(initial(z, (i, rule), hashes[i%24//6], (1712004, 5191428)[i//48]))
                if rule in ('sc', 'cs'):
                    assert z['both'].shape == (1024,)
        for values in starts[1:]:
            for observed, ref in zip(values, starts[0]):
                np.testing.assert_array_equal(observed, ref)
    print('Matched 192 mixed-layer fits to 96 SS and 96 CC controls including starts,'
          ' epoch permutations and calibrated initial scores.', jobs, 'jobs', seconds, 'L4 seconds')


def load():
    gate()
    main = np.empty((6, 4, 2, 2, 2, 2, 1024, 5), dtype=np.float64)
    for i in range(96):
        for rule in rules:
            # SS, SC and CS use alt with a fresh clamp-only dev calibration.
            # CC already uses the clamp at both layers in its native pass.
            key = 'score2048' if rule == 'cc' else 'alt'
            with read(path(i, rule)) as z:
                score = z[key]
                assert score.shape == (1024, 16) and score.dtype == np.float64
                main[i%6, i%24//6, i//48, i%48//24, int(rule[0]=='c'), int(rule[1]=='c')] = score[:, :5]
    assert np.isfinite(main).all()
    return main


if __name__ == '__main__':
    gate()
