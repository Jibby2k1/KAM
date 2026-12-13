"""Independent arithmetic audit. --self-test touches synthetic arrays only.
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
    rng=np.random.default_rng(51171)
    p=rng.permutation(192)
    s=np.where(rng.integers(0,2,192,dtype=np.int64),1,-1)
    return p,s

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
    sham=v@matrix
    close((v[0]*v[1]).sum(-1),(sham[0]*sham[1]).sum(-1))
    unit=np.divide(d,norm[...,None],out=np.zeros_like(d),where=norm[...,None]!=0)
    active=r>1e-10
    g=np.stack([*norm,r,*factors,active,active*(unit[0]*unit[1]).sum(-1)]).mean(-1)
    z=base+np.concatenate([v,sham])
    cast=z.astype('f')
    err=abs(np.linalg.norm(cast-base,axis=-1)-r)
    rounded=np.linalg.norm(cast-z,axis=-1)
    margin=err-rounded-1e-12*(1+r)
    assert err.max()>0 and margin.max()<=0
    edits,geo,check=match(list(map(torch.tensor,[own,*donors])),torch.tensor(pm),torch.tensor(sm))
    close(edits.numpy(),cast,1e-7)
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
            for k,kind in enumerate(('raw','matched','sham','suppress')):
                a,b=v[...,2*k+1,:],v[...,2*k+2,:]
                d[kind+'-least']=a-v[...,0,:]
                d[kind+'-most']=b-v[...,0,:]
                d[kind+'-gap']=a-b
            d['suppress-all']=v[...,9,:]-v[...,0,:]
            d['specificity']=d['matched-gap']-d['sham-gap']
            d['attenuation']=d['raw-gap']-d['matched-gap']
            layers.append(d)
        layers.append({k:layers[1][k]-layers[0][k] for k in
                       ('raw-gap','matched-gap','specificity','suppress-gap')})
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
    g=np.random.default_rng(51377)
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
    tables=infer.tables(x,n)
    estimates(x,n,tables)
    tables['tests'][0]['lo']+=.001
    try:estimates(x,n,tables)
    except AssertionError:pass
    else:raise AssertionError('Interval corruption went undetected')
    g=np.broadcast_to(np.array([2.,1.,.9,.5,.8,.8,-.4])[:,None],(6,4,2,2,7,18))
    geometry(g,infer.geometry(g))
    print('Synthetic projected edits, rounding, geometry, 136 intervals and corruption detection passed.')

def main():
    import replay
    main,sizes=replay.verified()
    receipts(sizes)
    rows={}
    for name in ('tests','contrasts','margins','geometry','geometry_cells'):
        with open(name+'.csv',newline='') as stream:rows[name]=list(csv.DictReader(stream))
    geometry(sizes,rows)
    estimates(main,50000,rows)
    print('Verified geometry, 3264 fit effects, 1360 margins and 136 adjusted intervals.')

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:selftest()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Use --self-test or no arguments.')
