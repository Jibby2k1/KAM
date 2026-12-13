"""Run after infer.py. Read-only, independent alignment table and interval audit.
Use --self-test to run only seeded synthetic fixtures with no receipt access.
"""
import csv
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCH = ('dot', 'radial')
WIDTH = ('192', '384')
WHO = ('CC', 'CS')
METHOD = ('own', 'identity', 'aligned', 'sham')
METRIC = ('cal', 'logrank')
# Raw state order: CC own/identity/aligned/sham then CS own/identity/aligned/sham.
PAIRS = {'total': (0, 4), 'direct-insertion': (0, 1), 'direct-removal': (5, 4),
         'insertion': (0, 2), 'removal': (6, 4), 'cc-identity': (1, 2),
         'cs-identity': (5, 6), 'cc-sham': (3, 2), 'cs-sham': (7, 6)}
WIDTH_TESTS = ('cc-identity', 'cs-identity', 'insertion', 'removal')


def close(a, b, tol=1e-12):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def effects(values):
    """Leading axes may be draws, cells or documents. Last axes are width to metric."""
    prefix = values.shape[:-5]
    raw = values.reshape(prefix + (2, 2, 8, 2))
    out = {}
    for j, arch in enumerate(ARCH):
        for metric, label in enumerate(METRIC):
            v = raw[..., :, j, :, metric]
            for name, (plus, minus) in PAIRS.items():
                for w, width in enumerate(WIDTH):
                    out[width+'-'+arch+'-'+name, label] = v[..., w, plus]-v[..., w, minus]
                if name in WIDTH_TESTS:
                    diff = v[..., 1, :]-v[..., 0, :]
                    out['width-'+arch+'-'+name, label] = diff[..., plus]-diff[..., minus]
    assert len(out)==88
    return list(out), np.stack(list(out.values()), axis=-1)


def bootstrap(x, n, block=256):
    """Resample original readings first. Compute contrasts only after taking means."""
    d = x.shape[-2]
    rng = np.random.Generator(np.random.PCG64(50877))
    s = rng.integers(6, size=(n,6), dtype=np.int64)
    o = rng.integers(4, size=(n,4), dtype=np.int64)
    by_doc = np.ascontiguousarray(np.moveaxis(x, -2, 0).reshape(d, -1))
    out = np.empty((n,88))
    for j in range(0,n,block):
        k = min(n-j,block)
        idx = rng.integers(d,size=(k,d),dtype=np.int64)
        hist = np.stack([np.bincount(row,minlength=d) for row in idx]).astype(float)
        means = (hist @ by_doc).reshape(k,6,4,2,2,2,4,2)/d
        sampled = means[np.arange(k)[:,None,None],s[j:j+k,:,None],o[j:j+k,None,:]]
        _,out[j:j+k] = effects(sampled.mean((1,2)))
    return out


def endpoints(draws):
    # Explicit interpolation on the sorted samples rather than np.quantile.
    a = np.sort(draws,axis=0)
    p = (len(a)-1)/3520.
    i = int(p)
    t = p-i
    return np.stack(((1-t)*a[i]+t*a[i+1],(1-t)*a[-1-i]+t*a[-2-i]),axis=1)


def index(rows, keys):
    result = {}
    for r in rows:
        key = tuple(str(r[k]) for k in keys)
        assert key not in result, key
        if 'start' in r:
            assert int(r['seed']) == 50111+int(r['start'])
        result[key] = r
    return result


def check_tables(x, g, tables, draws=50000):
    assert x.shape[:6]==(6,4,2,2,2,4) and x.shape[-1]==2
    assert g.shape==(6,4,2,2,3,512) and (g>=0).all()
    assert np.isfinite(g).all() and np.isfinite(x).all()
    assert np.all(x[...,0]+1e-10>=x[...,1]) and np.all(x[...,1]>=0)
    fit = ['start','order']
    group = ['width','arch']
    arm = group+['recipient','intervention']
    test = ['contrast','metric']
    layout = {'geometry':group,'geometry_cells':group+fit,'scores':arm,'cells':arm+fit,
              'tests':test,'margins':test+['axis','index'],'contrasts':test+fit}
    refs = {k:index(tables[k],v) for k,v in layout.items()}
    def compare(name,key,fields,want,tol=1e-12):
        row = refs[name].pop(key)
        close([float(row[f]) for f in fields],want,tol)
        return row

    def score(name,key,val):
        row = compare(name,key,('cal','logrank'),val)
        close(np.log(float(row['ppl'])),val[0])

    for i,j in np.ndindex(2,2):
        key = (WIDTH[i],ARCH[j])
        for s,o in np.ndindex(6,4):
            compare('geometry_cells',key+(str(s),str(o)),METHOD[1:],g[s,o,i,j].mean(-1))
        compare('geometry',key,METHOD[1:],g[:,:,i,j].mean((0,1,3)))
        for r,k in np.ndindex(2,4):
            armkey = key+(WHO[r],METHOD[k])
            v = x[:,:,i,j,r,k]
            for s,o in np.ndindex(6,4):
                score('cells',armkey+(str(s),str(o)),v[s,o].mean(0))
            score('scores',armkey,v.mean((0,1,2)))

    keys, per_document = effects(np.moveaxis(x,-2,2))
    cells = np.ascontiguousarray(np.moveaxis(per_document,2,-1)).mean(-1)
    bounds = endpoints(bootstrap(x,draws))
    for c,key in enumerate(keys):
        a = cells[...,c]
        row = compare('tests',key,('estimate','lo','hi'),[a.mean(),*bounds[c]])
        for s,o in np.ndindex(6,4):
            compare('contrasts',key+(str(s),str(o)),['estimate'],[a[s,o]])
        for axis,vals in [('start',a.mean(1)),('order',a.mean(0)),('cell',a.ravel())]:
            if axis!='cell':
                for k,val in enumerate(vals):
                    compare('margins',key+(axis,str(k)),['estimate'],[val])
            # Values within rounding error of zero may change sign under regrouping.
            for sign,direction in [('positive',1),('negative',-1)]:
                count = int(row[sign+'_'+axis+'s'])
                assert (direction*vals>1e-12).sum()<=count<=(direction*vals>=-1e-12).sum()
    assert all(not left for left in refs.values())


def polar(c,q,s,loss,rows):
    """An orthogonal polar factor must give a symmetric positive definite Q^T C."""
    d = len(q)
    assert c.shape==q.shape==(d,d) and s.shape==(d,)
    close(q @ q.T,np.eye(d),1e-11)
    h = q.T @ c
    scale = np.linalg.norm(c)
    assert np.linalg.norm(h-h.T)<=scale*1e-10
    lam = np.linalg.eigvalsh((h+h.T)/2)
    assert lam[0]>0 and s[-1]>d*np.finfo(float).eps*s[0]
    assert np.linalg.norm(lam[::-1]-s)<=scale*1e-10
    expected = 2*(np.trace(h)-np.trace(c))/(rows*d)
    close(loss[0]-loss[1],expected,1e-10)
    assert expected>=-1e-10


def geometry_controls(g):
    # replay.verified authenticates the files before this second pass.
    rng = np.random.Generator(np.random.PCG64(50817))
    while True:
        perm = rng.permutation(512)
        if not (perm==np.arange(512)).any():break
    for i in range(96):
        with np.load(Path('receipts')/f'align-{i}.npz',allow_pickle=False) as r:
            np.testing.assert_array_equal(r['permutation'],perm)
            np.testing.assert_array_equal(r['geometry'],g[i%6,i%24//6,i//48,i%48//24])
            for j in range(2):
                polar(*(r[k][j] for k in ('cross','rotation','spectrum','fit_loss')),512*150)
            # Permuting rows preserves the sum of the two squared Frobenius norms.
            norms = r['fit_loss'][:,0] + 2*np.trace(r['cross'],axis1=1,axis2=2)/(512*150*int(WIDTH[i//48]))
            close(norms[0],norms[1],1e-10)


def self_test():
    # infer is used only to manufacture synthetic reference tables.
    import infer
    rng = np.random.default_rng(71)
    x = rng.random((6,4,2,2,2,4,9,2))
    x[...,0]+=2
    g = rng.random((6,4,2,2,3,512))
    tables = dict(**infer.tables(x,257),**infer.geometry(g))
    check_tables(x,g,tables,257)
    for table,field in [('tests','lo'),('geometry_cells','sham')]:
        row=tables[table][0]
        orig=row[field]
        row[field]+=0.01
        try:check_tables(x,g,tables,257)
        except AssertionError:pass
        else:raise AssertionError('Corruption missed')
        row[field]=orig
    a = rng.standard_normal((75,9))
    q = np.eye(9)[::-1]
    b = a@q
    c = a.T @ b
    s = np.linalg.svd(c,compute_uv=False)
    loss = [np.square(b-a).mean(),0.]
    polar(c,q,s,loss,len(a))
    try:polar(c,-q,s,loss,len(a))
    except AssertionError:pass
    else:raise AssertionError('Wrong orientation accepted')
    print('Synthetic tables, 88 independent bootstrap intervals, polar check and corruption tests passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Run without arguments after infer.py, or use --self-test.')
    else:
        from replay import verified
        x,g=verified()
        assert x.shape==(6,4,2,2,2,4,1024,2)
        geometry_controls(g)
        tables={}
        for name in ('tests','scores','cells','contrasts','margins','geometry','geometry_cells'):
            with open(name+'.csv',newline='') as f:
                tables[name]=list(csv.DictReader(f))
        check_tables(x,g,tables)
        print('Verified 88 effects and simultaneous intervals, 32 score summaries, all cells,'
              ' margins, 192 polar fits, common sham and development geometry tables.')
