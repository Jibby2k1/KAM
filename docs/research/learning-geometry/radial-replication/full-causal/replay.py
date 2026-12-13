"""Authenticate causal fits and their paired three-token width-study references."""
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
rules = ('l', 'ss', 'cc')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule, historical=False):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    folder = archive / 'receipts' if historical else root
    width = (192, 384)[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50111+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules]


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
    # Mask construction and scheduling can differ. Shared inputs, scores and
    # measurement code must match the original reference by digest.
    shared_code = {'shared.sha256', 'fresh.npy', 'measure.py', 'teacher.py', 'extra.py', 'route.py',
                   'calibration.py', 'base.py', 'prior.py', 'decoder.py', 'train.py', 'masks.py'}
    assert (shared_code | set(shared)) <= run.keys()
    for file in shared_code | set(shared):
        assert run[file] == old[file], file
    for file, value in run.items():
        if file in shared:
            assert value == shared[file], file
        else:
            assert digest(Path(file).read_bytes()) == value, file
    # A finalized width snapshot independently anchors its control hashes.
    if (archive/'SNAPSHOT.sha256').exists():
        snapshot = manifest(archive/'SNAPSHOT.sha256')
        for i in range(96):
            for rule in rules:
                p = path(i, rule, historical=True)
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


def initial(z, label, hashes, count, rule):
    assert z['count'] == count, label
    np.testing.assert_array_equal(z['epochs'], hashes)
    assert z['trace'].shape == (7,) and z['rows'].shape == (2048, 7)
    assert 0 < z['fit_seconds'] <= z['all_seconds']
    for key in z.files:
        a = z[key]
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all(), (label, key)
    for step in steps:
        assert z[f'score{step}'].shape == (1024, 16)
        assert z[f'gram{step}'].shape == (2, 32, 32)
    for key in [f'dev{j}' for j in steps] + ([] if rule == 'l' else ['altdev']):
        diag = z[key]
        assert diag.shape == (6,) and .5 <= diag[0] <= 2 and diag[2] <= diag[1]+2e-6
    shared = z['init'] if rule == 'l' else z['shared']
    if rule != 'l':
        assert z['alt'].shape == (1024, 16)
        assert z['grads'].shape == (2048, 6) and z['scales'].shape == (7, 6)
        assert (z['scales'][0] == 0).all()
        for step in steps:
            assert z[f'geometry{step}'].shape == (2, 3, 5)
        if rule == 'ss':
            a = z['sensitivity']
            assert a.shape == (1024, 8)
            assert (a[:, 0]+1e-9 >= a[:, 1]).all() and (a[:, 0]+1e-9 >= a[:, 3]).all()
            np.testing.assert_allclose(a[:, 5], z['score2048'][:, 1], atol=1e-10, rtol=0)
    # The common parameters are comparable even when the attention masks differ.
    weights = [shared, z['head'], z['epochs'], z['count'], z['init'], z['trace'][0]]
    # These quantities depend on the mask, so only compare them within one study.
    activations = [z[k] for k in ('dev0', 'score0', 'gram0')]
    return weights, activations


def equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def gate():
    check_seals()
    jobs, seconds = accounting()
    hashes = [schedule(o) for o in range(4)]
    for i in range(96):
        latest = {}
        for historical in (False, True):
            for rule in rules:
                p = path(i, rule, historical)
                count = (1711998, 5191422)[i//48] + (0 if rule == 'l' else 6)
                with read(p) as z:
                    weights, activations = initial(z, p.name, hashes[i%24//6], count, rule)
                if rule == 'l':
                    common = weights[:3]
                    baseline = activations
                else:
                    equal(common, weights[:3])
                    equal(baseline, activations)
                if historical:
                    equal(latest[rule], weights)
                else:
                    latest[rule] = weights
    print('Verified 288 fully causal fits and 288 paired three-token references. '
          'Matched parameters and orders across masks, initial scores within mask.',
          jobs, 'jobs', seconds, 'L4 seconds')


def assemble(historical):
    """Axes: start, order, width, architecture, variant, document, metric.

    Variants in order are plain, SS-S, SS-C, CC-S, CC-C. The metric order
    is raw NLL, calibrated NLL, accuracy, natural log rank, reciprocal rank.
    """
    result = np.full((6, 4, 2, 2, 5, 1024, 5), np.nan)
    for i in range(96):
        index = (i%6, i%24//6, i//48, i%48//24)
        for rule, native, alternate in (('l', 0, None), ('ss', 1, 2), ('cc', 4, 3)):
            with read(path(i, rule, historical)) as z:
                result[index+(native,)] = z['score2048'][:, :5]
                if alternate is not None:
                    result[index+(alternate,)] = z['alt'][:, :5]
    assert np.isfinite(result).all()
    return result


def load():
    gate()
    return assemble(False)


def local():
    gate()
    return assemble(True)


if __name__ == '__main__':
    gate()
