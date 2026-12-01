"""One prospective CPU exact-information conditioning comparison on fixed four-coordinate PCA features."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / 'receipts'
E173 = ROOT.parent / 'decoder_matched_rank_e173'
EARLIER = ROOT.parent / 'decoder_conditioning_e179'
PUBLISHED = ROOT.parent.parent / 'kam-dec01-public.qux912/scripts/replay_inputs/decoder_matched_rank'
sys.path.insert(0, str(E173))
import run_e173 as parent
old, prior = parent.old, parent.prior
PLAN = json.loads((ROOT / 'design.json').read_bytes())
R = PLAN['rank']
SEEDS = parent.SEEDS
BRANCHES = parent.BRANCHES
EARLY, LATE = parent.EARLY, parent.LATE
CORE = ('PROTOCOL.md', 'design.json', 'run_e181.py')
GTOL = PLAN['maximum_geometry_error']
TTOL = PLAN['maximum_trajectory_error']


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def receipt(name, record):
    path = RECEIPTS / name
    prior.outfile(path, record)
    return digest(path)


def inputs():
    sources = {f: digest(ROOT / f) for f in CORE}
    need(sources == load(RECEIPTS / 'design-lock.json')['source_sha256'], 'E181 code differs from preregistration')
    need(digest(PUBLISHED / 'SHA256SUMS') == PLAN['e173_public_manifest_sha256'], 'published E173 manifest changed')
    for line in (PUBLISHED / 'SHA256SUMS').read_text().splitlines():
        expected, path = line.split(maxsplit=1)
        need(digest(PUBLISHED / path) == expected, 'published E173 source differs')
    held = PUBLISHED / 'receipts/held-outcome.json'
    map_path = E173 / 'receipts/private-maps.json'
    need(digest(held) == PLAN['e173_public_hold_receipt_sha256'] and digest(E173 / 'run_e173.py') == PLAN['e173_runner_sha256']
         and digest(E173 / 'design.json') == PLAN['e173_original_design_sha256'], 'E173 progenitor pins differ')
    policy = load(held)
    need(digest(map_path) == policy['projection_seal_sha256'] and policy['scalar_budgets']['reduced8'] == 64,
         'E173 original PCA map or budget differs')
    prior_stop = EARLIER / 'receipts/development-qualification.json'
    prior_package = EARLIER / 'public-e179'
    need(digest(prior_stop) == PLAN['e179_development_qualification_sha256']
         and digest(prior_package/'SHA256SUMS') == PLAN['e179_public_manifest_sha256']
         and digest(EARLIER/'run_e179.py') == PLAN['e179_source_sha256'], 'sealed E179 source stop differs')
    for line in (prior_package/'SHA256SUMS').read_text().splitlines():
        expected, path = line.split(maxsplit=1)
        need(digest(prior_package/path) == expected, 'E179 public package changed')
    return {'current': sources, 'e173_public': digest(PUBLISHED / 'SHA256SUMS'), 'e173_pca_sources': digest(map_path),
            'e179_source_stop': digest(prior_stop), 'e179_public':digest(prior_package/'SHA256SUMS'),
            'inherited': parent.commitments()}, load(map_path)['pca']


def reserved():
    earlier = parent.old_episode_ids()
    e173_seed = [parent.PLAN[key] for key in ('fixture_seed', 'random_subspace_seed', 'bootstrap_seed')]
    for k in ('dev', 'held'):
        spec = parent.PLAN[k]
        e173_seed.append(spec['seed'])
        earlier['E173-' + k] = prior.ids(old.episode(spec))
    inherited = {row['seed'] for row in parent.prior_panel_specs().values()}
    inherited.update(e173_seed)
    e169 = load(ROOT.parent / 'decoder_whitening_e169/design.json')
    inherited.update([e169['held']['seed'], e169['fixture_seed'], e169['bootstrap_seed'], old.SETUP['projection_seed'],
                      old.SETUP['exact_layout_fixture_seed'], old.SETUP['exact_layout_fixture_seed'] + 1])
    prior_plan = load(EARLIER / 'design.json')
    committed_prior_dev = load(EARLIER / 'receipts/development-qualification.json')
    need(not committed_prior_dev['held_generated'], 'prior E179 held scope changed')
    earlier['E179-dev'] = committed_prior_dev['development_identities_private']
    inherited.update([prior_plan['dev']['seed'],prior_plan['held']['seed'],prior_plan['fixture_seed'],prior_plan['bootstrap_seed']])
    fresh = {PLAN[s]['seed'] for s in ('dev', 'held')} | {PLAN['fixture_seed'], PLAN['bootstrap_seed']}
    need(len(fresh) == 4 and not (fresh & inherited), 'E181 generated domain is already reserved')
    return set().union(*map(set, earlier.values())), {name: len(ids) for name, ids in earlier.items()}


def maxabs(x):
    return float(np.max(np.abs(x)))


def summarize(x):
    rows = x.reshape(-1, R)
    S = rows.T @ rows / len(rows)
    eig, V = np.linalg.eigh(S)
    svd = np.linalg.svd(rows, compute_uv=False)[::-1] ** 2 / len(rows)
    top = eig[-1]
    need(np.isfinite(rows).all() and top > 0 and eig[0] >= -1e-12 * top, 'invalid projected covariance spectrum')
    rank = int(np.sum(eig > PLAN['rank_relative_cutoff'] * top))
    svd_rank = int(np.sum(svd > PLAN['rank_relative_cutoff'] * svd[-1]))
    norms = np.sum(rows ** 2, axis=-1)
    quality = {'rank': rank, 'svd_rank': svd_rank, 'eigenvalues_increasing': eig.tolist(),
               'participation_ratio': float(eig.sum() ** 2 / np.sum(eig ** 2)),
               'moment_condition': float(top / eig[0]) if eig[0] > 0 else None,
               'ridge_unit': float(np.trace(S) / R), 'min_row_norm2': float(norms.min()),
               'max_row_norm2': float(norms.max()), 'eig_svd_relative_max_abs': maxabs(eig-svd) / top}
    return S, eig, V, quality


def check_transform(z, A, native_S, native):
    u = z @ A
    S_u, _, _, transformed = summarize(u)
    inverse = np.linalg.inv(A)
    singular = np.linalg.svd(A, compute_uv=False)
    map_condition = float(singular[0] / singular[-1])
    covariance_error = maxabs(S_u - A.T @ native_S @ A)
    roundtrip = maxabs(u @ inverse - z)
    inverse_error = maxabs(A @ inverse - np.eye(R))
    ratio = None
    if native['moment_condition'] is not None and transformed['moment_condition'] is not None:
        ratio = float(native['moment_condition'] / transformed['moment_condition'])
    tests = {'native_rank': native['rank'] == native['svd_rank'] == R,
             'conditioned_rank': transformed['rank'] == transformed['svd_rank'] == R,
             'invertible_map_condition': np.linalg.matrix_rank(A) == R and map_condition <= PLAN['maximum_map_condition'],
             'spectral_separation': all(x['eigenvalues_increasing'][0] / x['eigenvalues_increasing'][-1]
                                         >= PLAN['minimum_rank_separation'] for x in (native, transformed)),
             'denominator': min(native['min_row_norm2'], transformed['min_row_norm2']) > PLAN['minimum_feature_norm_squared'],
             'covariance_and_inverse': max(covariance_error, roundtrip, inverse_error,
                  native['eig_svd_relative_max_abs'], transformed['eig_svd_relative_max_abs']) <= GTOL}
    checks = {'native': native, 'conditioned': transformed, 'condition_improvement': ratio,
              'map_condition': map_condition, 'covariance_max_abs': covariance_error, 'feature_roundtrip_max_abs': roundtrip,
              'inverse_max_abs': inverse_error, 'gates': tests}
    return u, checks


def project(panel, projections):
    encoded = parent.encode(panel)
    rows = {}
    for seed, item in encoded.items():
        rows[seed] = {'stock': item['logits']}
        for branch in BRANCHES:
            Q = np.asarray(projections[seed][branch])
            need(Q.shape == (32, 8) and maxabs(Q.T@Q-np.eye(8)) <= 1e-12, 'frozen E173 basis lost orthogonality')
            rows[seed][branch] = parent.project(item[branch],Q[:,:R])[2]
            rows[seed]['pca8-'+branch] = parent.project(item[branch],Q)[2]
    return rows


def online(stock, features, labels, metric=None):
    n, t, choices = stock.shape
    width = features.shape[-1]
    need(choices == old.N == 8 and width in (R,8) and features.shape == (n,t,width)
         and labels.shape == (n,t), 'online width or target layout differs')
    weights = np.zeros((n,choices,width), dtype=np.float64)
    need(weights.size == n*choices*width, 'online scalar count differs')
    prob = np.empty_like(stock, dtype=np.float64)
    step_features = features if metric is None else features @ metric
    denom = np.sum(features * step_features, axis=-1)
    need(np.isfinite(denom).all() and (denom > PLAN['minimum_feature_norm_squared']).all(), 'online norm gate failed')
    directions = step_features / denom[...,None]
    for i in range(t):
        x = features[:,i]
        p = old.softmax(stock[:,i] + np.einsum('ncd,nd->nc', weights, x))
        prob[:,i] = p
        grad = old.EYE[labels[:,i]]-p
        weights *= PLAN['decay']
        weights += PLAN['rate'] * grad[...,None] * directions[:,i,None,:]
    return prob, weights


def unit_feature_reference(stock,z,labels):
    need(maxabs(np.sum(z*z,axis=-1)-1)<=TTOL,'PCA4 native row norm changed')
    weights=np.zeros((len(z),old.N,R),dtype=np.float64)
    values=[]
    for t in range(z.shape[1]):
        x=z[:,t]
        p=old.softmax(stock[:,t]+np.sum(weights*x[:,None,:],axis=-1))
        values.append(p)
        weights=PLAN['decay']*weights+PLAN['rate']*(old.EYE[labels[:,t]]-p)[...,None]*x[:,None,:]
    return np.stack(values,axis=1)


def compare_trajectory(reference, transformed, A):
    p,zhead = reference
    q,uhead = transformed
    errors = {'probability_max_abs': maxabs(p-q), 'head_max_abs': maxabs(zhead-uhead@A.T)}
    need(max(errors.values()) <= TTOL, 'coordinate transport trajectory differs')
    return errors


def fixture(projections):
    start = perf_counter()
    spec = {**PLAN['dev'],'seed':PLAN['fixture_seed'],'episodes':PLAN['profile_episodes']}
    panel = old.episode(spec)
    # E173’s generated fixture is a separate, already registered causality and enumeration reference.
    # Fresh pending-label and exact-count checks below use only E181’s disposable fixture.
    small = old.episode({**spec,'episodes':2,'switches':[2,4,5]},8)
    exact = old.exact_bayes(small)
    count = maxabs(exact-old.enumeration_reference(small))
    altered = small.states.copy()
    altered[:,4:] = (altered[:,4:]+1)%old.N
    pending = type(small)(altered,small.first_map,small.second_map,small.switches,small.spec)
    need(count<=1e-12 and np.array_equal(exact[:,:4],old.exact_bayes(pending)[:,:4]), 'count fixture or online clock failed')
    old.exact_bayes(panel)
    rng = np.random.default_rng(PLAN['fixture_seed'])
    Q = parent.orthogonal(PLAN['fixture_seed'],R,R)
    features = rng.normal(size=(len(panel.states),old.STEPS,R))
    labels=panel.states[:,1:]
    fake_stock=rng.normal(size=(*features.shape[:2],old.N))
    reference=online(fake_stock,features,labels)
    scale=-2.0*np.eye(R)
    transport={'scalar':compare_trajectory(reference,online(fake_stock,features@scale,labels),scale),
               'orthogonal':compare_trajectory(reference,online(fake_stock,features@Q,labels),Q)}
    mutated=labels.copy()
    j=21
    mutated[:,j]=(mutated[:,j]+1)%old.N
    check,_=online(fake_stock,features,mutated)
    need(np.array_equal(reference[0][:,:j+1],check[:,:j+1])
         and not np.array_equal(reference[0][:,j+1],check[:,j+1]),'prediction leaked pending label')
    visible=np.column_stack((np.full(len(panel.states),old.TASK_MARKER),panel.states[:,:-1]))
    altered_ids,pad_ids=visible.copy(),visible.copy()
    altered_ids[:,j:]=(altered_ids[:,j:]+1)%old.N
    pad_ids[:,j:]=old.PAD_MARKER
    for seed in SEEDS:
        net=old.load_decoder(seed,'K1',digest)
        full=old.one_forward(net,visible)
        changed=old.one_forward(net,altered_ids)
        padded=old.one_forward(net,pad_ids)
        short=old.one_forward(net,visible[:,:j])
        need(all(np.array_equal(full[b][:,:j],changed[b][:,:j]) and np.array_equal(full[b][:,:j],padded[b][:,:j])
                 and maxabs(full[b][:,:j]-short[b])<=3e-5 for b in full),'stock, route or dense saw future or padding')
    rows=project(panel,projections)
    for item in rows.values():
        for branch in BRANCHES:
            z=item[branch]
            S,e,V,quality=summarize(z)
            A=(V / np.sqrt(np.maximum(e,0)+PLAN['ridge_trace_fraction']*quality['ridge_unit'])) @ V.T
            online(item['stock'],z,labels)
            online(item['stock'],z@A,labels)
            online(item['stock'],item['pca8-'+branch],labels)
    return {'count_independent_enumerator_max_abs':count,'count_pending_label_exact':True,'head_pending_label_exact':True,
            'frozen_suffix_and_padding_exact':True,'transport':transport},perf_counter()-start


def qualify(rows, maps=None):
    processed, geometry, outgoing = {}, {}, {}
    failures=[]
    for seed,item in rows.items():
        processed[seed]={key: item[key] for key in ('stock','pca8-route','pca8-dense')}
        geometry[seed]={}
        outgoing[seed]={}
        for branch in BRANCHES:
            z=item[branch]
            S,e,V,quality=summarize(z)
            ridge=PLAN['ridge_trace_fraction']*quality['ridge_unit'] if maps is None else maps[seed][branch]['ridge']
            A=(V / np.sqrt(np.maximum(e,0)+ridge)) @ V.T if maps is None else np.asarray(maps[seed][branch]['matrix'])
            need(np.isfinite(A).all() and maxabs(A-A.T)<=GTOL and np.linalg.eigvalsh(A)[0]>0,'conditioner is not SPD')
            u, diag=check_transform(z,A,S,quality)
            if maps is None:
                transformed=np.array(diag['conditioned']['eigenvalues_increasing'])
                predicted=np.maximum(e,0)/(np.maximum(e,0)+ridge)
                residual=maxabs(transformed-predicted)
                diag['fitted_spectrum_max_abs']=residual
                diag['gates']['analytical_development_spectrum']=residual <= GTOL
                improvement=diag['condition_improvement']
                diag['gates']['meaningful_concentration_change']=improvement is not None and improvement>=PLAN['minimum_development_spectral_ratio_improvement']
            failures.extend({'seed':seed,'branch':branch,'gate':g} for g,passed in diag['gates'].items() if not passed)
            outgoing[seed][branch]={'matrix':A.tolist(),'ridge':ridge}
            processed[seed][branch]=(z,u,A)
            geometry[seed][branch]=diag
    return processed,geometry,outgoing,failures


def develop():
    start=perf_counter()
    pins,projections=inputs()
    known,prior_counts=reserved()
    checks,profile=fixture(projections)
    panel=old.episode(PLAN['dev'])
    ids=prior.ids(panel)
    need(not (set(ids)&known),'development source collides with prior study')
    _,geometry,maps,failures=qualify(project(panel,projections))
    projected=PLAN['profile_slack']*profile*PLAN['held']['episodes']/PLAN['profile_episodes']
    if projected>PLAN['profile_limit_sec']:
        failures.append({'gate':'projected_held_runtime'})
    elapsed=perf_counter()-start
    if elapsed>=PLAN['hard_limit_sec']:
        failures.append({'gate':'hard_runtime'})
    need(inputs()[0]==pins,'frozen dependencies changed during development')
    map_pin=receipt('private-conditioning-maps.json',maps) if not failures else None
    work={'primary_scored_arms_per_checkpoint':4,'primary_episode_weights_per_arm':32,'descriptive_native_pca8_arms_per_checkpoint':2,
          'descriptive_native_pca8_weights':64,'frozen_feature_capture_per_checkpoint':1,
          'conditioner_multiply_extra_arms_per_checkpoint':2,'same_predict_then_update_events_per_arm_per_episode':old.STEPS}
    result={'input_pins':pins,'runtime':prior.runtime(),'fixture':checks,'development_geometry':geometry,
            'development_identities_private':ids,'prior_reserved_counts':prior_counts,'planned_work':work,
            'development_count':len(ids),'failures':failures,'status':'held_authorized' if not failures else 'development_source_stop',
            'held_generated':False,'map_sha256':map_pin,'elapsed_seconds':elapsed,'projected_held_seconds':projected}
    fp=receipt('development-qualification.json',result)
    print(json.dumps({'development_sha256':fp,'status':result['status'],'failures':failures,'held_generated':False,
                      'projected_held_seconds':projected}))


def statistics(table):
    rng=np.random.default_rng(PLAN['bootstrap_seed'])
    metrics=list(table['frozen'])
    draws={}
    for m in metrics:
        n=table['frozen'][m].shape[1]
        draws[m]=rng.integers(n,size=(PLAN['bootstrap_draws'],n))
    contrasts={}
    def contrast(name,terms):
        contrasts[name]={}
        for metric in metrics:
            grid=sum(c*table[arm][metric] for c,arm in terms)
            means=grid.mean(axis=-1)
            reps=grid.mean(axis=0)[draws[metric]].mean(axis=1)
            contrasts[name][metric]={'delta':float(means.mean()),'ci95':np.quantile(reps,[.025,.975]).tolist(),
                                     'seed_deltas':means.tolist(),'positive':int(np.sum(means>0)),'negative':int(np.sum(means<0))}
    contrast('native route-dense',((1,'native-route'),(-1,'native-dense')))
    contrast('conditioned route-dense',((1,'conditioned-route'),(-1,'conditioned-dense')))
    contrast('route-dense interaction',((1,'conditioned-route'),(-1,'conditioned-dense'),(-1,'native-route'),(1,'native-dense')))
    for b in BRANCHES:
        contrast(b+' conditioned-native',((1,'conditioned-'+b),(-1,'native-'+b)))
        contrast(b+' native PCA4-PCA8',((1,'native-'+b),(-1,'pca8-'+b)))
    for arm in table:
        if arm!='exact-count': contrast(arm+' minus exact-count',((1,arm),(-1,'exact-count')))
        if arm not in ('frozen','exact-count'): contrast(arm+' minus frozen',((1,arm),(-1,'frozen')))
    return contrasts


def decide(contrasts):
    margin,cap,k=PLAN['minimum_early_effect_nats'],PLAN['upper_noninferiority_nats'],PLAN['minimum_between_checkpoint_directions']
    def lower(name):
        x=contrasts[name][EARLY]
        return x['delta']<=-margin and x['ci95'][1]<0 and x['negative']>=k
    base=contrasts['native route-dense'][EARLY]
    arms=contrasts['conditioned route-dense']
    gates={'native_gap':base['delta']>=margin and base['ci95'][0]>0 and base['positive']>=k,
           'absolute_route_early_improves':lower('route conditioned-native'),
           'early_gap_interaction':lower('route-dense interaction'),
           'conditioned_route_early_noninferiority':arms[EARLY]['ci95'][1]<=cap,
           'conditioned_route_retained_noninferiority':arms[LATE]['ci95'][1]<=cap,
           'absolute_route_retained_noninferiority':contrasts['route conditioned-native'][LATE]['ci95'][1]<=cap}
    return {'criteria':gates,'recovery':all(gates.values())}


def held():
    start=perf_counter()
    dev_file=RECEIPTS/'development-qualification.json'
    dev=load(dev_file)
    need(dev['status']=='held_authorized' and not dev['held_generated'],'held gate closed before generation')
    pins,projections=inputs()
    need(pins==dev['input_pins'] and prior.runtime()==dev['runtime'],'frozen runtime or inputs changed')
    maps_file=RECEIPTS/'private-conditioning-maps.json'
    need(digest(maps_file)==dev['map_sha256'],'conditioning map seal changed')
    maps=load(maps_file)
    panel=old.episode(PLAN['held'])
    ids=prior.ids(panel)
    known,_=reserved()
    need(not (set(ids)&(known|set(dev['development_identities_private']))),'held source collides with development or another registered roster')
    prepared,geometry,_,failures=qualify(project(panel,projections),maps)
    held_pin=sha256(''.join(ids).encode()).hexdigest()
    if failures:
        sha=receipt('held-geometry-stop.json',{'development_sha256':digest(dev_file),'held_set_sha256':held_pin,'failures':failures,
                                              'geometry':geometry,'held_generated':True,'held_scores_opened':False})
        print(json.dumps({'held_geometry_stop_sha256':sha,'failures':failures}))
        return
    labels=panel.states[:,1:]
    truth=panel.emissions()
    raw_count=prior_metrics(old.exact_bayes(panel),truth,panel)
    score_times={}
    prepared_times=perf_counter()-start
    results={}
    original_errors={}
    for seed,item in prepared.items():
        stock=item['stock']
        frozen=old.softmax(stock.astype(np.float64))
        results.setdefault('frozen',[]).append(prior_metrics(frozen,truth,panel))
        original_errors[seed]={}
        for b in BRANCHES:
            z,u,A=item[b]
            trajectory={}
            for style,feature in (('native',z),('conditioned',u)):
                arm=style+'-'+b
                t0=perf_counter()
                trajectory[style]=online(stock,feature,labels)
                score_times[f'{seed}-{arm}']=perf_counter()-t0
                probability,_=trajectory[style]
                need(np.array_equal(probability[:,0],frozen[:,0]),'initial probability differs from frozen')
                results.setdefault(arm,[]).append(prior_metrics(probability,truth,panel))
            legacy=unit_feature_reference(stock,z,labels)
            error=maxabs(legacy-trajectory['native'][0])
            need(error<=TTOL,'normalized near-unit native update differs from independent PCA4 formula')
            t0=perf_counter()
            p8,_=online(stock,item['pca8-'+b],labels)
            score_times[f'{seed}-pca8-{b}']=perf_counter()-t0
            need(np.array_equal(p8[:,0],frozen[:,0]),'PCA8 initial probability differs from frozen')
            results.setdefault('pca8-'+b,[]).append(prior_metrics(p8,truth,panel))
            raw8=item['pca8-'+b].reshape(-1,8)
            s8=np.linalg.svd(raw8,compute_uv=False)**2
            geometry[seed][b]['descriptive_native_pca8_rank']=int(np.sum(s8>s8[0]*PLAN['rank_relative_cutoff']))
            original_errors[seed][b]=error
            diag=compare_trajectory(online(stock,z,labels,metric=A@A.T),trajectory['conditioned'],A)
            geometry[seed][b]['actual_induced_metric_trajectory']=diag
    results['exact-count']=[raw_count]*len(SEEDS)
    table={arm:{m:np.stack([x[m] for x in v]) for m in v[0]} for arm,v in results.items()}
    contrast=statistics(table)
    total=dev['elapsed_seconds']+perf_counter()-start
    need(total<=PLAN['hard_limit_sec'] and inputs()[0]==pins and digest(maps_file)==dev['map_sha256'],'held time or frozen source gate failed')
    outcome={'development_sha256':digest(dev_file),'map_sha256':digest(maps_file),'input_pins':pins,
             'held_set_sha256':held_pin,'held_overlap_count':0,'held_source':prior.panel_summary(panel),'held_geometry':geometry,
             'native_pca4_unit_rule_max_abs_difference':original_errors,'first_prediction_exact_stock':True,
             'aggregate_means':{arm:{m:float(x.mean()) for m,x in v.items()} for arm,v in table.items()},
             'contrasts':contrast,'decision':decide(contrast),'matched_work':{**dev['planned_work'],
                 'held_total_online_updates_per_arm_per_checkpoint':len(panel.states)*old.STEPS,
                 'held_geometry_and_preparation_cpu_seconds':prepared_times,'online_update_cpu_seconds':score_times,
                 'end_to_end_dev_plus_held_cpu_seconds':total}}
    fp=receipt('held-outcome.json',outcome)
    print(json.dumps({'held_outcome_sha256':fp,'decision':outcome['decision'],'held_episodes':len(ids)}))


prior_metrics=parent.metrics

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('dev','held'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (develop if args.stage=='dev' else held)()
