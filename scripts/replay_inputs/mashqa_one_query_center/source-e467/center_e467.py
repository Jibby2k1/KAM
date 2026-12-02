"""Pure source core for single-query inventory-center scoring and train-only tune gates."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

PROTOCOL = '3dab6949d8d9477b41bf7cf35efe5a1bf3c2adc9d391c4e87a369674d06da345'
PENALTIES = (.0001, .001, .01, .10, 1.)
SCALES = (0., .125, .25, .50, .75, 1.)
ARM_NAMES = ('global', 'conditional', 'donor')
DIMENSION = 384


def require(test, code):
    if not test:
        raise ValueError(code)


def hashed(tag, value):
    wire = json.dumps([PROTOCOL,tag,value], ensure_ascii=True, separators=(',',':')).encode()
    return sha256(wire).hexdigest()


def finite_matrix(array, dimensions):
    return (type(array) is np.ndarray and array.dtype == np.float32 and array.ndim == 2
            and array.shape[1] == dimensions and len(array)>0 and np.isfinite(array).all())


def readonly(array):
    value = np.array(array,copy=True)
    require(np.isfinite(value).all(),'e467_finite_fitted_array')
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class InventoryMeans:
    role: str
    handles: tuple
    query_counts: np.ndarray
    inputs: np.ndarray
    targets: np.ndarray


def collect_inventory_means(*, role, handles, query_vectors, key_vectors, qref, kref, offsets, dimension=DIMENSION):
    """The fit and tune mean API never receives relevance labels or held fields."""
    require(role in ('fit','tuning'),'e467_only_original_train_roles')
    require(finite_matrix(query_vectors,dimension) and finite_matrix(key_vectors,dimension),
            'e467_exact_frozen_vector_schema')
    require(type(qref) is np.ndarray and type(kref) is np.ndarray and type(offsets) is np.ndarray
            and qref.dtype==kref.dtype==np.int32 and offsets.dtype==np.int64
            and qref.ndim==kref.ndim==offsets.ndim==1 and len(qref)==len(handles)>0
            and len(offsets)==len(qref)+1 and offsets[0]==0 and offsets[-1]==len(kref)
            and (np.diff(offsets)>0).all() and ((0<=qref)&(qref<len(query_vectors))).all()
            and ((0<=kref)&(kref<len(key_vectors))).all(),'e467_exact_E419_occurrence_schema')
    groups = {}
    for ordinal, handle in enumerate(handles):
        require(isinstance(handle,str) and len(handle)==64 and all(c in '0123456789abcdef' for c in handle),
                'e467_owner_inventory_handle_format')
        lo,hi = offsets[ordinal:ordinal+2]
        refs = kref[lo:hi]
        reference, query_refs = groups.setdefault(handle, (refs, []))
        require(np.array_equal(refs,reference),'e467_same_inventory_handle_differs_in_ordered_candidate_refs')
        query_refs.append(qref[ordinal])
    ordered = tuple(sorted(groups))
    x,y,loads = [],[],[]
    for handle in ordered:
        refs,query_refs = groups[handle]
        x.append(np.mean(key_vectors[refs],axis=0,dtype=np.float64))
        y.append(np.mean(query_vectors[query_refs],axis=0,dtype=np.float64))
        loads.append(len(query_refs))
    return InventoryMeans(role,ordered,readonly(np.asarray(loads,dtype=np.int64)),readonly(x),readonly(y))


@dataclass(frozen=True)
class Center:
    name: str
    origin: np.ndarray
    intercept: np.ndarray
    coefficient: np.ndarray

    def estimate(self, complete_keys):
        require(finite_matrix(complete_keys,len(self.intercept)), 'e467_one_exact_complete_inventory')
        mean = np.mean(complete_keys,axis=0,dtype=np.float64)
        result = self.intercept + (mean-self.origin) @ self.coefficient
        require(np.isfinite(result).all(),'e467_finite_center_prediction')
        return result


def center_fingerprint(estimate):
    digest=sha256(estimate.name.encode('ascii'))
    for member in (estimate.origin,estimate.intercept,estimate.coefficient):
        a=np.asarray(member,dtype='<f8',order='C')
        digest.update(json.dumps(a.shape,separators=(',',':')).encode('ascii'))
        digest.update(a.tobytes())
    return digest.hexdigest()


def donors(fit):
    """Preserve the exact admitted question count assigned to each feature row."""
    by_load = {}
    for index, count in enumerate(fit.query_counts):
        by_load.setdefault(int(count),[]).append(index)
    assigned = np.arange(len(fit.handles),dtype=np.int64)
    for same in by_load.values():
        order = sorted(same,key=lambda index:(hashed('equal-load-donor-order',fit.handles[index]),fit.handles[index]))
        if len(order)>1:
            assigned[order] = order[1:]+order[:1]
    fixed = sum(len(indices)==1 for indices in by_load.values())
    require(np.array_equal(np.sort(assigned),np.arange(len(assigned))) and
            np.array_equal(fit.query_counts,fit.query_counts[assigned]) and
            np.count_nonzero(assigned==np.arange(len(assigned)))==fixed,
            'e467_exact_donor_capacity_and_fixed_points')
    return assigned,fixed


def fit_centers(fit, tuning, *, minimum_fit_multiple=400, minimum_tune_multiple=100):
    require(type(fit) is InventoryMeans and type(tuning) is InventoryMeans and
            fit.role=='fit' and tuning.role=='tuning' and set(fit.handles).isdisjoint(tuning.handles),
            'e467_exact_fit_and_tuning_inventory_disjointness')
    multiple = (int((fit.query_counts>=2).sum()), int((tuning.query_counts>=2).sum()))
    require(multiple[0]>=minimum_fit_multiple and multiple[1]>=minimum_tune_multiple,
            'e467_original_role_multiple_query_capacity_floor')
    x,y = fit.inputs,fit.targets
    tune = tuning.inputs
    origin,intercept = x.mean(axis=0),y.mean(axis=0)
    dx=x-origin
    Gram=dx.T @ dx/len(x)
    permutation,unshuffled=donors(fit)
    reference=dx.T @ (y-intercept)/len(x)
    shuffled=dx.T @ (y[permutation]-intercept)/len(x)
    ident=np.eye(dx.shape[1],dtype=np.float64)
    models,measurements={},[]
    for strength in PENALTIES:
        gram=Gram+strength*ident
        joint=np.linalg.solve(gram,np.concatenate([reference,shuffled],axis=1))
        condition=joint[:,:dx.shape[1]]
        control=joint[:,dx.shape[1]:]
        delta=gram@joint-np.concatenate([reference,shuffled],axis=1)
        verification=float(np.max(np.abs(delta)))
        require(np.isfinite(joint).all() and verification<=1e-12,'e467_FP64_ridge_normal_equations')
        models[strength]=(condition,control)
        estimates=intercept+(tune-origin)@condition
        target=tuning.targets
        measurements.append({'penalty':strength,
            'conditional_equal_inventory_squared_error':float(np.mean(np.sum((estimates-target)**2,axis=1))),
            'normal_equation_maximum_absolute_residual':verification})
    chosen=min(measurements,key=lambda m:(m['conditional_equal_inventory_squared_error'],m['penalty']))['penalty']
    conditional,control=models[chosen]
    estimates={name:Center(name,readonly(origin),readonly(intercept),readonly(matrix))
               for name,matrix in zip(ARM_NAMES,(np.zeros_like(conditional),conditional,control),strict=True)}
    note={'source_fit_inventory_count':len(fit.handles),'source_tune_inventory_count':len(tuning.handles),
          'source_fit_inventories_with_multiple_questions':multiple[0],
          'source_tune_inventories_with_multiple_questions':multiple[1],
          'fit_endpoint_count':int(fit.query_counts.sum()),'tune_endpoint_count':int(tuning.query_counts.sum()),
          'donor_unshuffled_in_singleton_load_strata':int(unshuffled),
          'donor_fixed_pairing_sha256':hashed('fit-donor-index-order',permutation.tolist()),
          'chosen_shared_penalty':chosen,'feature_only_grid':measurements,'fit_uses_support_labels':False,
          'sealed_estimator_payload_checksums':{k:center_fingerprint(v) for k,v in estimates.items()},
          'selection_uses_fit_disjoint_tuning_query_means':True}
    for name,model in estimates.items():
        residual=model.intercept+(tune-model.origin) @ model.coefficient-tuning.targets
        note[f'{name}_tune_equal_inventory_squared_error']=float(np.mean(np.sum(residual**2,axis=1)))
    return estimates,note


def center_bias_once(ranker, estimator, keys, kinds):
    """One inventory-only prediction using the original E451 native scorer and exact width."""
    import torch

    require(ranker.arm=='true' and not ranker.training and finite_matrix(keys,len(estimator.intercept)),
            'e467_fixed_E451_ranker_and_one_complete_inventory')
    require(type(kinds) is np.ndarray and kinds.dtype==np.uint8 and kinds.shape==(len(keys),)
            and not np.any(kinds),'e467_exact_text_candidate_kinds')
    d = next(ranker.parameters()).device
    center = estimator.estimate(keys).astype(np.float32)
    require(np.isfinite(center).all(),'e467_estimated_center_FP32_conversion')
    with torch.no_grad():
        q = torch.as_tensor(center,device=d).unsqueeze(0)
        k = torch.as_tensor(np.ascontiguousarray(keys),device=d).unsqueeze(0)
        roles = torch.as_tensor(kinds,device=d).unsqueeze(0)
        values = ranker(q,k,roles).detach().cpu().numpy()[0]
    require(values.dtype==np.float32 and values.shape==(len(keys),) and np.isfinite(values).all(),
            'e467_full_finite_E451_bias_field')
    return values


def score_inventory_fields(*, ranker, estimators, key_vectors, candidate_reference, kinds, offsets):
    """Flat logical requests. No current query, paired row, source group or support enters."""
    require(set(estimators)==set(ARM_NAMES) and finite_matrix(key_vectors,len(estimators['global'].intercept))
            and candidate_reference.dtype==np.int32 and kinds.dtype==np.uint8 and offsets.dtype==np.int64
            and candidate_reference.ndim==kinds.ndim==offsets.ndim==1 and len(offsets)>=2
            and offsets[0]==0 and offsets[-1]==len(candidate_reference)==len(kinds)
            and (np.diff(offsets)>0).all() and ((0<=candidate_reference)&(candidate_reference<len(key_vectors))).all()
            and not np.any(kinds),'e467_full_blind_inventory_occurrence_carrier')
    scores={name:np.empty(len(candidate_reference),dtype=np.float32) for name in ARM_NAMES}
    for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
        keys=key_vectors[candidate_reference[lo:hi]]
        for arm in ARM_NAMES:
            scores[arm][lo:hi]=center_bias_once(ranker,estimators[arm],keys,kinds[lo:hi])
    return scores


def original_score_archive(datum):
    require(type(datum) is np.ndarray and datum.dtype in (np.float32,np.float64) and datum.ndim==1
            and len(datum)>0 and np.isfinite(datum).all(),'e467_finite_original_stock_score_field')
    widened = datum.astype(np.float64,copy=True)
    require(np.array_equal(widened,np.asarray(datum,dtype=np.float32).astype(np.float64)),
            'e467_original_stock_scores_are_frozen_FP32')
    return widened


def apply_stored_bias(stock, field, alpha):
    require(alpha in SCALES,'e467_unregistered_scale')
    base = original_score_archive(stock)
    if alpha==0.:
        return base, np.argsort(-base,kind='stable').astype(np.int32)
    require(type(field) is np.ndarray and field.dtype==np.float32 and field.shape==base.shape
            and np.isfinite(field).all(),'e467_full_exact_frozen_bias_field')
    corrected = base - np.float64(alpha)*field.astype(np.float64)
    require(np.isfinite(corrected).all(),'e467_corrected_finite_complete_inventory')
    return corrected,np.argsort(-corrected,kind='stable').astype(np.int32)


def correct_one(*, ranker, estimator, stock_scores, keys, kinds, alpha):
    """One scoring request. It accepts no query coalition, support or role identifiers."""
    require(len(stock_scores)==len(keys)==len(kinds),'e467_one_same_stock_and_key_inventory')
    if alpha==0.:
        return apply_stored_bias(stock_scores,None,alpha)
    return apply_stored_bias(stock_scores,center_bias_once(ranker,estimator,keys,kinds),alpha)


def apply_flat_stored_bias(stock, field, alpha, offsets):
    """The archived complete flat scores and stable query-local ranks (E451 shapes)."""
    require(type(offsets) is np.ndarray and offsets.ndim==1 and offsets.dtype==np.int64
            and len(offsets)>=2 and offsets[0]==0 and offsets[-1]==len(stock) and (np.diff(offsets)>0).all(),
            'e467_exact_assessment_occurrence_offsets')
    require(alpha in SCALES,'e467_unregistered_scale')
    values=original_score_archive(stock)
    if alpha!=0.:
        require(type(field) is np.ndarray and field.dtype==np.float32 and field.shape==values.shape
                and np.isfinite(field).all(),'e467_full_finite_flat_bias_field')
        values-=np.float64(alpha)*field.astype(np.float64)
    require(np.isfinite(values).all(),'e467_full_finite_score_archive')
    ranks=np.empty(len(values),dtype=np.int32)
    for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
        ranks[lo:hi]=np.argsort(-values[lo:hi],kind='stable')
    return values,ranks


def tune_measures(seed_scores,offsets,supports,twins):
    dtype=seed_scores.dtype
    require(dtype==np.float64 and seed_scores.ndim==2 and np.isfinite(seed_scores).all()
            and seed_scores.shape[1]==offsets[-1] and len(supports)==len(offsets)-1,
            'e467_exact_tuning_score_geometry')
    complete,strict=[],[]
    for scores in seed_scores:
        rows=[scores[a:b] for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
        full_done=0
        for row,support in zip(rows,supports,strict=True):
            require(len(support)>0 and 0<=min(support)<=max(support)<len(row),'e467_tune_support_schema')
            top=np.argsort(-row,kind='stable')[:5]
            full_done+=set(support).issubset(top)
        strict_done=0
        for a,b in twins:
            require(0<=a<len(rows) and 0<=b<len(rows) and a!=b and rows[a].shape==rows[b].shape,
                    'e467_tune_paired_inventory_geometry')
            left=sorted(set(supports[a])-set(supports[b]))
            right=sorted(set(supports[b])-set(supports[a]))
            require(left and right,'e467_tune_twins_have_both_exclusive_roles')
            strict_done+=(rows[a][left].min()>rows[a][right].max() and
                          rows[b][right].min()>rows[b][left].max())
        complete.append(int(full_done))
        strict.append(int(strict_done))
    return complete,strict


def choose_scales(*, role, stock_scores, bias_scores, offsets, supports, tune_twins, expected_seed_count=5):
    """Owner-only selection, using original TRAIN-derived tuning support and no assessment data."""
    require(role=='tuning' and set(bias_scores)==set(ARM_NAMES) and stock_scores.ndim==2
            and isinstance(tune_twins,(list,tuple)) and stock_scores.shape[0]==expected_seed_count
            and type(offsets) is np.ndarray and offsets.dtype==np.int64 and offsets[0]==0 and (np.diff(offsets)>0).all(),
            'e467_no_held_scale_selection')
    require(len(set(a for pair in tune_twins for a in pair))==2*len(tune_twins),
            'e467_no_reused_tuning_twin_endpoints')
    for a,b in tune_twins:
        require(0<=a<len(offsets)-1 and 0<=b<len(offsets)-1 and a!=b,'e467_exact_tuning_twin_ordinals')
    for field in bias_scores.values():
        require(field.shape==stock_scores.shape and field.dtype==np.float32 and np.isfinite(field).all(),
                'e467_tuning_bias_fields_exact_roster')
        for a,b in tune_twins:
            la,ha=offsets[a:a+2]; lb,hb=offsets[b:b+2]
            require(np.array_equal(field[:,la:ha].view(np.uint32),field[:,lb:hb].view(np.uint32)),
                    'e467_tune_same_exact_inventory_bias_must_be_bitwise_shared')
    n=expected_seed_count*len(supports)
    stock=np.stack([original_score_archive(row) for row in stock_scores])
    base_complete,base_strict=tune_measures(stock,offsets,supports,tune_twins)
    summary={}
    for arm in ARM_NAMES:
        field=bias_scores[arm]
        grid=[]
        for alpha in SCALES:
            corrected=stock if alpha==0. else stock-np.float64(alpha)*field.astype(np.float64)
            complete,strict=tune_measures(corrected,offsets,supports,tune_twins)
            meets=100*(sum(complete)-sum(base_complete))>=-3*n
            grid.append({'alpha':alpha,'per_seed_complete_at_5':complete,'per_seed_strict_twins':strict,
                         'complete_at_5_guardrail_passed':meets})
        valid=[row for row in grid if row['complete_at_5_guardrail_passed']]
        require(valid and valid[0]['alpha']==0.,'e467_stock_tune_guardrail_parity')
        chosen=valid[0] if not tune_twins else min(valid,key=lambda row:(-sum(row['per_seed_strict_twins']),
                                                                      -sum(row['per_seed_complete_at_5']),row['alpha']))
        summary[arm]={'alpha':chosen['alpha'],'grid':grid}
    return {'selection_stage':'original_train_tuning_only','fit_support_labels_used':False,
            'scale_selection_support_labels_used':True,'tuning_rows_per_seed':len(supports),
            'tuning_twins_per_seed':len(tune_twins),'tuning_twins_unavailable_returned_alpha_zero':not tune_twins,
            'original_complete_at_5_per_seed':base_complete,'original_strict_per_seed':base_strict,'arms':summary}
