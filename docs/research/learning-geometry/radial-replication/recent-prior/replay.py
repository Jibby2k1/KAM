"""Replay matched width-192 fits for local, full, recent and spread causal ranges."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

modes = ('local', 'full', 'recent', 'spread')
archives = {'local': Path('../xpiecewidthtransfer-v1'), 'full': Path('../xpiecefullcausal-v1')}
# Frozen RUN manifests and SHA256 of the concatenated 144 width-192 sidecars
# in filename order. Neither archive needs a completed snapshot to authenticate.
pinned = {
    'local': ('5720a4712e01947ddef025379f7fae345a3ad97c685c6ba9808e89d41227c19e',
              '328110dc109a9bae7ef9ddb62b9399c67d2df5def5fbf803bb33b1cbf0a7a798'),
    'full': ('a4f4c1844398ad6d22719c42bd49308c7065f500ceed64b8f875a7b6d88b6b51',
             '544b0308ea48cc51346501df5658b8c5ae2d03733f535269acb211fbdca1f7cd'),
}
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('l', 'ss', 'cc')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule, mode=None):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    if mode is None:
        mode = modes[2+i//48]
    assert mode in modes
    folder = archives[mode]/'receipts' if mode in archives else root
    label = '192' if mode in archives else mode
    arch = ('dot', 'radial')[i%48//24]
    return folder / f'{label}-{rule}{arch}-{50111+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules]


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
    for prefix in (Path('.'), *archives.values()):
        run = prefix/'RUN.sha256'
        assert run.read_bytes() == (prefix/'receipts'/'RUN.sha256').read_bytes()
        seals = manifest(prefix/'ANALYSIS.sha256')
        assert seals['RUN.sha256'] == digest(run.read_bytes())
        if prefix == Path('.'):
            for name, value in seals.items():
                assert digest(Path(name).read_bytes()) == value, name
    run = manifest(Path('RUN.sha256'))
    shared = manifest(Path('shared.sha256'))
    # Mask construction and scheduling can differ. Shared inputs, scores and
    # measurement code must match the original reference by digest.
    shared_code = {'shared.sha256', 'fresh.npy', 'measure.py', 'teacher.py', 'extra.py', 'route.py',
                   'calibration.py', 'base.py', 'prior.py', 'decoder.py', 'masks.py'}
    assert (shared_code | set(shared)) <= run.keys()
    for file, value in run.items():
        if file in shared:
            assert value == shared[file], file
        else:
            assert digest(Path(file).read_bytes()) == value, file
    refs = {}
    for mode, archive in archives.items():
        assert digest((archive/'RUN.sha256').read_bytes()) == pinned[mode][0]
        old = manifest(archive/'RUN.sha256')
        for file in shared_code | set(shared):
            assert run[file] == old[file], file
        files = sorted(path(i, rule, mode) for i in range(48) for rule in rules)
        stream = b''.join(Path(str(p)+'.sha256').read_bytes() for p in files)
        assert digest(stream) == pinned[mode][1], mode
        hashes = dict(line.split('  ', 1)[::-1] for line in stream.decode().splitlines())
        assert len(hashes) == len(files) == 144
        refs.update({p: hashes[p.name] for p in files})
        if (archive/'SNAPSHOT.sha256').exists():
            snapshot = manifest(archive/'SNAPSHOT.sha256')
            for p in files:
                assert refs[p] == snapshot[str(p.relative_to(archive))], p.name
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


def check_mass(z, rule, label):
    m = z['recent_mass']
    assert m.shape == (7, 2, 3, 2) and m.dtype == np.float64, label
    assert np.isfinite(m).all() and (m <= 1 + 1e-6).all(), label
    assert (m[..., 0] >= -1e-6).all(), label
    assert (m[..., 1] >= (-1 if rule == 'ss' else 0) - 1e-6).all(), label
    # Only the signed arm can give the recent keys negative total mass.
    # All gates start at zero, and the plain arm has no gate at any checkpoint.
    same = m if rule == 'l' else m[:1]
    np.testing.assert_allclose(same[..., 0], same[..., 1], atol=1e-12, rtol=0, err_msg=label)
    return m


def verified():
    refs = check_seals()
    jobs, seconds = accounting()
    hashes = [schedule(o) for o in range(4)]
    result = np.full((6, 4, 4, 2, 5, 1024, 5), np.nan)
    mass = np.full((6, 4, 2, 2, 3, 7, 2, 3, 2), np.nan)
    for i in range(48):
        starts = {}
        seed, order, arch = i%6, i%24//6, i//24
        for k, mode in enumerate(modes):
            cell = result[seed, order, k, arch]
            for j, rule in enumerate(rules):
                p = path(i, rule, mode)
                count = 1711998 + (0 if rule == 'l' else 6)
                expected = refs[p] if mode in archives else None
                with read(p, expected) as z:
                    weights, activations = initial(z, str(p), hashes[order], count, rule)
                    if j == 0:
                        common = weights[:3]
                        baseline = activations
                    else:
                        equal(common, weights[:3])
                        equal(baseline, activations)
                    if k == 0:
                        starts[rule] = weights
                    else:
                        equal(starts[rule], weights)
                    if mode not in archives:
                        m = check_mass(z, rule, p.name)
                        if j == 0:
                            first = m[0]
                        else:
                            np.testing.assert_allclose(first, m[0], atol=1e-12, rtol=0,
                                                       err_msg=p.name)
                        mass[seed, order, k-2, arch, j] = m
                    assert z['score2048'].dtype == np.float64
                    cell[(0, 1, 4)[j]] = z['score2048'][:, :5]
                    if j:
                        assert z['alt'].dtype == np.float64
                        cell[2 if rule == 'ss' else 3] = z['alt'][:, :5]
    assert np.isfinite(result).all() and np.isfinite(mass).all()
    print('Verified 288 new fits and mass probes with 288 archived references. '
          'Matched starts and orders across ranges and initial scores within ranges.',
          jobs, 'jobs', seconds, 'L4 seconds')
    return result, mass


def load():
    """Start, order, local/full/recent/spread, dot/radial, variant, report, metric.

    Variants are plain, SS-S, SS-C, CC-S, CC-C. Metrics are raw NLL,
    calibrated NLL, accuracy, natural log rank and reciprocal rank.
    """
    return verified()[0]


def probes():
    """Start, order, recent/spread, dot/radial, plain/SS/CC, step, layer, head, pre/post."""
    return verified()[1]


def gate():
    verified()


if __name__ == '__main__':
    gate()
