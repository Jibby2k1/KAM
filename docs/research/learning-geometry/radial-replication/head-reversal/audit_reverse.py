"""Independent mirror, finite-difference, product bootstrap and decision audit. --self-test touches synthetic arrays only.
After infer.py, run without arguments from this directory. No writes.
Stored diagnostics bound post-cast errors, but per-query vectors are not archived.
"""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions.')

def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=False)

def permutation():
    return np.arange(192),np.full(192,-1,dtype=np.int64)

def projection_fixture():
    import torch
    from headmatch import match,signed_permutation
    rng=np.random.default_rng(1513)
    p,s=permutation()
    pm,sm=signed_permutation(192)
    np.testing.assert_array_equal(pm,p)
    np.testing.assert_array_equal(sm,s)
    matrix=np.eye(192)[:,p]*s
    close(matrix.T@matrix,np.eye(192),0)
    # Different residual coordinates, unequal lengths, zeros, ties and opposite directions.
    own=rng.normal(size=(4,150,192)).astype('f')
    donors=(own+rng.normal(size=(2,*own.shape))*np.array([.08,.03])[:,None,None,None]).astype('f')
    donors[:,:,:3]=own[:,:3]
    donors[0,:,3]=own[:,3]
    donors[1,:,4]=own[:,4]
    donors[0,:,5]=donors[1,:,5]
    own[:,6:8]=0
    donors[0,:,6]=-donors[1,:,6]
    donors[:,:,7]*=1e-12
    base=own.astype(float)
    d=donors.astype(float)-base
    norm=np.sqrt(np.sum(d*d,axis=-1))
    r=np.minimum(*norm)
    factors=np.divide(r,norm,out=np.zeros_like(norm),where=norm!=0)
    v=d*factors[...,None]
    reverse=-v
    close(v@matrix,reverse,0)
    close((v[0]*v[1]).sum(-1),(reverse[0]*reverse[1]).sum(-1))
    unit=np.divide(d,norm[...,None],out=np.zeros_like(d),where=norm[...,None]!=0)
    active=r>1e-10
    g=np.stack([*norm,r,*factors,active,active*(unit[0]*unit[1]).sum(-1)]).mean(-1)
    z=base+np.concatenate([v,reverse])
    close((z[:2]+z[2:])/2,np.broadcast_to(base,z[:2].shape))
    cast=z.astype('f')
    err=abs(np.linalg.norm(cast-base,axis=-1)-r)
    rounded=np.linalg.norm(cast-z,axis=-1)
    margin=err-rounded-1e-12*(1+r)
    assert err.max()>0 and margin.max()<=0
    edits,geo,check=match(list(map(torch.tensor,[own,*donors])),torch.tensor(pm),torch.tensor(sm))
    close(edits.numpy(),cast,1e-7)
    realized=edits.numpy().astype(float)-base
    assert np.all(np.linalg.norm(realized[:2]+realized[2:],axis=-1)<=2*float(check[1])+1e-12)
    close(realized[:,:,:5],np.zeros_like(realized[:,:,:5]),0)
    close(geo.numpy(),g)
    close(check.numpy(),[err.max(),rounded.max(),margin.max()],1e-13)

def effects(rows):
    # rows ends in scorer, layer, condition, metric. Derive contrasts after resampling.
    labels=[]
    values=[]
    for i,name in enumerate(('dot','radial')):
        layers=[]
        for j in (0,1):
            v=rows[...,i,j,:,:]
            d={}
            for k,kind in enumerate(('raw','matched','reverse','suppress')):
                a,b=v[...,2*k+1,:],v[...,2*k+2,:]
                d[kind+'-least']=a-v[...,0,:]
                d[kind+'-most']=b-v[...,0,:]
            d['suppress-all']=v[...,9,:]-v[...,0,:]
            # Compute even terms around the baseline and recover odd by subtraction.
            for head,fwd,rev in [('least',3,5),('most',4,6)]:
                even=(v[...,fwd,:]+v[...,rev,:])*.5-v[...,0,:]
                d['even-'+head]=even
                d['odd-'+head]=d['matched-'+head]-even
                close(even-d['odd-'+head],d['reverse-'+head])
            for kind in ('odd','even'):
                d[kind+'-gap']=d[kind+'-least']-d[kind+'-most']
            close(d['odd-gap']+d['even-gap'],v[...,3,:]-v[...,4,:])
            close(d['even-gap']-d['odd-gap'],v[...,5,:]-v[...,6,:])
            layers.append(d)
        layers.append({k:layers[1][k]-layers[0][k] for k in
                       ('odd-gap','even-gap','odd-least','even-least')})
        for tag,dd in zip(('1','2','layer'),layers):
            for effect,value in dd.items():
                for k,metric in enumerate(('cal','logrank')):
                    labels.append((f'{name}-{tag}-{effect}',metric))
                    values.append(value[...,k])
    return labels,np.stack(values,-1)

def bootstrap(main,n):
    # Average adjacent directions. Center all ten conditions by the same baseline
    # to minimize cancellation. First resample primitive scores, then contrast.
    x=(main[...,::2,:]+main[...,1::2,:])*.5
    x=x-x[...,:1,:,:]
    pairs=x.shape[-2]
    primitive=np.moveaxis(x,-2,0).copy()
    labels,fit=effects(primitive.mean(0))
    g=np.random.default_rng(51479)
    starts=g.integers(0,6,(n,6),dtype=np.int64)
    orders=g.integers(0,4,(n,4),dtype=np.int64)
    ws=np.eye(6)[starts].mean(1)
    wo=np.eye(4)[orders].mean(1)
    matrix=primitive.reshape(pairs,-1)
    draws=[]
    for i in range(0,n,257):
        b=min(n-i,257)
        docs=g.integers(0,pairs,(b,pairs),dtype=np.int64)
        count=np.zeros((b,pairs))
        np.add.at(count,(np.arange(b)[:,None],docs),1)
        val=(count@matrix).reshape(b,6,4,80)/pairs
        by_order=(ws[i:i+b,None,:]@val.reshape(b,6,-1)).reshape(b,4,80)
        means=(wo[i:i+b,None,:]@by_order).reshape(b,2,2,10,2)
        draws.append(effects(means)[1])
    sorted_draws=np.sort(np.concatenate(draws),axis=0)
    q=(n-1)*.025/136
    k=int(q)
    limits=np.stack([(1-(q-k))*v[k]+(q-k)*v[k+1] for v in (sorted_draws,sorted_draws[::-1])])
    return labels,fit,limits

def index(rows,keys,n):
    lut={tuple(str(row[k]) for k in keys):row for row in rows}
    assert len(lut)==len(rows)==n
    return lut

def estimates(main,n,rows):
    labels,fit,bounds=bootstrap(main,n)
    names=['contrast','metric']
    tests=index(rows['tests'],names,136)
    margins=index(rows['margins'],names+['axis','index'],1360)
    cells=index(rows['contrasts'],names+['start','order'],3264)
    for i,key in enumerate(labels):
        row=tests[key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[fit[:,:,i].mean(),*bounds[:,i]])
        for s,o in np.ndindex(6,4):
            close(float(cells[key+(str(s),str(o))]['estimate']),fit[s,o,i])
        for axis,vals in [('start',fit[:,:,i].mean(1)),('order',fit[:,:,i].mean(0))]:
            close([float(margins[key+(axis,str(j))]['estimate']) for j in range(len(vals))],vals)
    # Independently apply both metrics together, requiring the same starts.
    import decision
    out,shared=decision.decide(rows['tests'],rows['margins'])
    expected={}
    for name in {k[0] for k in labels}:
        ix=[labels.index((name,m)) for m in ('cal','logrank')]
        f=fit[:,:,ix]
        sign=0
        for direction in (-1,1):
            signed=f*direction
            if (signed[:,:,0].mean()>=.001 and (direction*bounds[:,ix]>0).all()
                and (signed.mean(0)>0).all() and (signed.mean(1)>0).all(1).sum()>=5):
                sign=direction
        expected[name]=sign
    assert expected==out
    expected_shared={}
    for layer in (1,2,'layer'):
        for kind in ('even','odd'):
            for which in ('least','gap'):
                key=f'{layer}-{kind}-{which}'
                a,b=expected['dot-'+key],expected['radial-'+key]
                expected_shared[key]=a if a==b else 0
    assert expected_shared==shared
    return fit

def geometry(g,rows):
    assert (g[...,5,:]<=147/150+1e-12).all()
    # At least one scale is unity whenever both edits have nonzero norm.
    assert (g[...,3,:]+g[...,4,:]+1e-12>=g[...,5,:]).all()
    close(150*g[...,5,:],np.rint(150*g[...,5,:]))
    for table,keys,n in [('geometry',['arch','layer'],4),('geometry_cells',['arch','layer','start','order'],96)]:
        for key,row in index(rows[table],keys,n).items():
            x=g[:,:,('dot','radial').index(key[0]),int(key[1])-1]
            if n==96:x=x[int(key[2]),int(key[3])]
            a,b,c,u,v,f,h=np.moveaxis(x,-2,0).reshape(7,-1).mean(1)
            for k,z in zip(('raw_least','raw_most','common','scale_least','scale_most','active'),(a,b,c,u,v,f)):
                close(float(row[k]),z)
            for k,num,den in [('retained_least',c,a),('retained_most',c,b),('cosine_active',h,f)]:
                if den>1e-10:close(float(row[k]),num/den)
                else:assert row[k] in ('',None)

def prior_controls(main):
    import hashlib,io
    from pathlib import Path
    data=Path('../xpieceheadmatch-v1/cells.csv').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='bc91a8f65db56cdb7ede4a13956bc18c77917ba34eddac36434ade98b982fc34'
    rows=list(csv.DictReader(io.StringIO(data.decode())))
    controls=index(rows,['start','order','arch','layer','intervention'],960)
    means=main.mean(-2)
    n=0
    for s,o,a,l in np.ndindex(6,4,2,2):
        for j,v in enumerate(('own','raw-least','raw-most','matched-least','matched-most',
                              None,None,'suppress-least','suppress-most','suppress-all')):
            if v is None:continue
            row=controls[str(s),str(o),('dot','radial')[a],str(l+1),v]
            assert int(row['seed'])==50111+s
            close(means[s,o,a,l,j],[float(row[m]) for m in ['cal','logrank']],1e-10)
            n+=1
    assert n==768
    print('Reproduced all eight unchanged conditions across 768 prior cells.')

def receipts(sizes):
    import replay
    p,s=permutation()
    diagnostics=[]
    for i in range(48):
        with replay.read(replay.root/f'headmatch-{i}.npz') as z:
            np.testing.assert_array_equal(z['permutation'],p)
            np.testing.assert_array_equal(z['sign'],s)
            checks=z['cast_check']
            error,rounding,excess=checks
            assert 0<=error and 0<=rounding and excess<=0
            # Each individual minimum is bounded by its report sum.
            upper=150*sizes[i%6,(i//6)%4,i//24,:,2].max()
            assert error<=rounding+1e-12*(1+upper)
            diagnostics.append(checks)
    print('Worst per-fit absolute norm deviation, rounding norm, excess',np.max(diagnostics,axis=0))

def selftest():
    import infer
    projection_fixture()
    rng=np.random.default_rng(555)
    x=rng.uniform(0,.04,size=(6,4,2,2,10,18,2))+[3.,2.]
    x[:,:,:,1,0]=x[:,:,:,0,0]
    n=799
    # Known signed components, layer and baseline offsets. Reversing labels
    # negates odd effects and leaves all even effects invariant.
    x[:,:,:,1,3,:]+=.08
    x[:,:,:,1,5,:]-=.02
    before=x.mean(-2)
    after=before.copy()
    after[...,3:7,:]=before[...,[5,6,3,4],:]
    labels,values=effects(before)
    names,mirror=effects(after)
    assert names==labels
    for k,(label,metric) in enumerate(names):
        if '-odd-' in label:close(values[...,k],-mirror[...,k])
        if '-even-' in label:close(values[...,k],mirror[...,k])
    tables=infer.tables(x,n)
    estimates(x,n,tables)
    assert next(v for v in tables['tests'] if v['contrast']=='dot-2-odd-gap' and v['metric']=='cal')['lo']>0
    tables['tests'][0]['lo']+=.001
    try:estimates(x,n,tables)
    except AssertionError:pass
    else:raise AssertionError('Interval corruption went undetected')
    g=np.broadcast_to(np.array([2.,1.,.9,.5,.8,.8,-.4])[:,None],(6,4,2,2,7,18))
    geometry(g,infer.geometry(g))
    print('Synthetic mirrors, odd/even parity, rounding, geometry, 136 intervals, decision gates and corruption detection passed.')

def main():
    import replay
    main,sizes=replay.verified()
    prior_controls(main)
    receipts(sizes)
    rows={}
    for name in ('tests','contrasts','margins','geometry','geometry_cells'):
        with open(name+'.csv',newline='') as stream:rows[name]=list(csv.DictReader(stream))
    geometry(sizes,rows)
    estimates(main,50000,rows)
    print('Verified geometry, 3264 fit effects, 1360 margins and 136 adjusted intervals plus 68 decisions and 12 shared directions.')

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:selftest()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Use --self-test or no arguments.')
