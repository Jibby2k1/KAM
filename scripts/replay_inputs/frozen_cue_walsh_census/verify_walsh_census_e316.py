"""Check the frozen cue census using only public-safe source and aggregate receipts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum, hypot, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PINS = {
    'HPG_E316_STAGE.sha256':'d8848e629cd951cafd72417cce7035e4843ae9abc9d87b98ba635593592da1c3',
    'checkpoint-roster.json':'2e374a4b418708815697e7b4a2177ff029f6ea6be2727565e0afcf4238a0918e',
    'aggregate.json':'3d48a9ad8e37fcede81de3f09d327355e27b23ed9ca11caf404bac95192d8a9c',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def close(a,b,*,abs_tol=1e-13):
    if a is None or b is None:
        return a is b
    return isclose(a,b,rel_tol=1e-12,abs_tol=abs_tol)


def compare(a,b,scope='stored aggregate statistic differs'):
    if type(a) is dict:
        require(type(b) is dict and set(a)==set(b),scope)
        for key,value in a.items():
            compare(value,b[key],scope+'/'+key)
    elif type(a) in (tuple,list):
        require(isinstance(b,(tuple,list)) and len(a)==len(b),scope)
        for p,q in zip(a,b):
            compare(p,q,scope)
    elif type(a) is float:
        require(close(a,b),scope)
    else:
        require(a==b,scope)


def entries(path):
    return {name:h for h,name in (x.split(maxsplit=1) for x in path.read_text().splitlines())}


def moment(record,cfg):
    mask=record['mask_energy']
    require(len(mask)==16 and min(mask)>=0 and all(isfinite(x) for x in mask),'Invalid Walsh mask energies')
    cue=fsum(mask[1:])
    a,b=cfg['teacher_masks']
    target=mask[a]+mask[b]
    total=cue+record['cue_mean_covariance_trace']
    share=None if cue==0 else target/cue
    compare({'within_tuple_cue_energy':cue,'teacher_mask_energy':target,'teacher_share_of_cue_energy':share,
             'teacher_share_of_all_centered_energy':None if total==0 else target/total},
            {k:record[k] for k in ('within_tuple_cue_energy','teacher_mask_energy',
                                    'teacher_share_of_cue_energy','teacher_share_of_all_centered_energy')})
    compare(record['degree_energy'],{str(d):fsum(v for i,v in enumerate(mask) if bin(i).count('1')==d)
                                      for d in range(5)})
    cross=hypot(*record['teacher_cross_covariance_block_frobenius'])
    denom=sqrt(total*record['teacher_reference_energy'])
    require(close(cross,record['teacher_cross_covariance_frobenius']) and
            close(None if denom==0 else cross/denom,record['teacher_dimensionless_covariance']),
            'Teacher covariance reduction differs')
    if 'covariance_spectra' in record:
        spectra=record['covariance_spectra']
        require(set(spectra['cue_modes'])==set(map(str,range(1,16))) and
                close(spectra['mean_across_tuples']['trace'],record['cue_mean_covariance_trace']) and
                close(spectra['total_centered']['trace'],total),'Covariance totals inconsistent with the decomposition')
        for key,value in spectra['cue_modes'].items():
            require(close(value['trace'],mask[int(key)]),'Covariance trace differs from mask energy')
        for c in (spectra['total_centered'],spectra['mean_across_tuples'],*spectra['cue_modes'].values()):
            v=c['ascending_eigenvalues']
            require(v==sorted(v) and min(v)>=0 and close(fsum(v),c['trace']) and
                    c['relative_rank']==sum(a>cfg['covariance_relative_rank']*v[-1] for a in v),
                    'Recorded covariance spectrum sum or rank changed')
        require(all(0<=x<=cfg['maximum_scaled_moment_identity_error']
                    for x in record['direct_check_errors'].values()),'A moment identity did not meet its lock')
        require(set(record['sign_flip'])==set(map(str,cfg['flip_masks'])),'Wrong controlled flip repertoire')
        for flip in cfg['flip_masks']:
            actual=record['sign_flip'][str(flip)]
            expected=4*fsum(v for idx,v in enumerate(mask) if bin(idx & flip).count('1')%2)
            require(close(expected,actual['from_walsh_modes']) and
                    isclose(expected,actual['direct_mean_squared_change'],
                            rel_tol=cfg['maximum_scaled_moment_identity_error'],
                            abs_tol=cfg['maximum_scaled_moment_identity_error']) and
                    actual['scaled_identity_error']<=cfg['maximum_scaled_moment_identity_error'],
                    'A sign-flip energy identity fails')
    return share


def contrast(seeds,delta,rule=None):
    leave=[fsum(v for j,v in enumerate(delta) if j!=i)/(len(seeds)-1) for i in range(len(seeds))]
    record = {'by_seed':dict(zip(map(str,seeds),delta)),'mean':fsum(delta)/len(seeds),
              'median':median(delta),'range':[min(delta),max(delta)],
              'positive_seeds':sum(x>0 for x in delta),'negative_seeds':sum(x<0 for x in delta),
              'leave_one_seed_out_range':[min(leave),max(leave)]}
    if rule:
        record['practical_drop']=(record['mean']>rule['mean_adaptive_share_drop_strictly_greater_than']
                                  and record['positive_seeds']>=rule['minimum_positive_paired_seed_count']
                                  and min(leave)>0)
    return record


def verify(e290,e308):
    for f,digest in PINS.items():
        require(sha(HERE/f)==digest,'E316 source or physical aggregate changed: '+f)
    sources=entries(HERE/'HPG_E316_STAGE.sha256')
    for f in ('LOCK_E316.json','PROSPECTIVE_E316.md','RUNNER_HANDOFF_E316.md','bare_e316.py',
              'e316_l4.sbatch','fixture_e316.py','generated-cpu-safe.json','generated-runner-safe.json',
              'moments_e316.py','run_e316.py'):
        require(sha(HERE/f)==sources[f],'Curated original source mismatch: '+f)
    lock, roster, a, cpu=[load(HERE/f) for f in (
        'LOCK_E316.json','checkpoint-roster.json','aggregate.json','generated-cpu-safe.json')]
    require(a['lock_sha256']==roster['lock_sha256']==sha(HERE/'LOCK_E316.json') and
            a['checkpoint_roster_sha256']==PINS['checkpoint-roster.json'],
            'Physical census does not bind original lock and roster')
    for f,digest in lock['source_sha256'].items():
        require(sources[f]==digest,'CPU fixture/source no longer matches prospective lock')
    require(a['study']==roster['study']==lock['study'] and a['status']=='sealed_response_free_frozen_cue_census' and
            a['probe_fits']==a['checkpoint_parameter_updates']==0 and
            a['raw_rows_or_feature_arrays_exported'] is False and
            a['response_labels_generated_or_read'] is roster['response_labels_generated_or_read'] is False and
            a['original_held_read'] is roster['original_held_read'] is False,
            'Frozen original held/response/census scope differs')
    bind=lock['e290_source_bindings']
    e290_preflight='generated-L4-admission.json'
    for f,key in (('development-seal.json','development_seal_sha256'),(e290_preflight,'cuda_canary_sha256')):
        require(sha(e290/f)==bind[key],'Wrong E290 safe ancestor: '+f)
    old=load(e290/'development-seal.json')
    canary=load(e290/e290_preflight)
    require(old['lock_sha256']==canary['lock_sha256']==bind['plan_sha256'] and
            old['canary_sha256']==bind['cuda_canary_sha256'] and old['complete_fits']==20 and
            old['competence']['passed'] is False and old['held_roles_opened'] is False and
            canary['held_targets_constructed'] is False and canary['admitted'] is True,
            'Original E290 development/held scope differs')
    require(sha(e308/'HPG_E308_STAGE.sha256')==lock['e308_manifest_sha256'],'Wrong E308 source ancestor')
    for f,digest in lock['e308_safe_receipt_sha256'].items():
        require(sha(e308/f)==digest,'Wrong E308 safe ancestor: '+f)
    anchor=load(e308/'endpoint-replay.json')
    outcome=load(e308/'aggregate.json')
    calibration=load(e308/'calibration-seal.json')
    require(roster['inherited_e308_receipts']==lock['e308_safe_receipt_sha256'] and
            old['terminal_pins']==anchor['e290_terminal_pins']==roster['original_attested_sealed_terminals'] and
            len(roster['original_attested_sealed_terminals'])==20 and
            outcome['endpoint_replay_sha256']==calibration['endpoint_replay_sha256']==sha(e308/'endpoint-replay.json') and
            outcome['original_e290_held_constructed'] is False and outcome['frozen_encoder_parameters_changed'] is False and
            anchor['e290_original_held_opened'] is False and
            outcome['runtime']==anchor['runtime']==canary['runtime']==roster['runtime']==a['runtime'],
            'Inherited runtime, checkpoint or no-held ancestry changed')
    geometry=lock['geometry']
    obs=cpu['source']
    require(obs==roster['all_bare_observations']==a['finite_bare_census'] and
            obs['logical_rows']==obs['rows_seen_unique']==104976 and obs['scalar_tuples']==6561 and
            obs['worlds_per_tuple']==16 and obs['physical_batch_rows']==288 and obs['physical_batches']==365 and
            obs['physical_pad_rows_excluded']==144 and obs['physical_rows']==365*288 and
            obs['no_responses_generated_or_loaded'] is True and
            a['observation_counts']=={'checkpoint_census_panels':30,'main_forward_batches':10950,
                                      'bare_model_row_pairs':104976*30},
            'Wrong bare census, padding or physical batch scope')

    seeds=bind['paired_seeds']
    final,initial=bind['terminal_checkpoint_age'],bind['initial_checkpoint_age']
    panel_keys={f'{s}-{z}-{i}' for s in seeds for kinds,i in
                ((bind['terminal_arms'],final),(bind['initialization_arms'],initial)) for z in kinds}
    twins={'T1-static':'T1-adaptive','K1-static':'K4-adaptive'}
    require(set(roster['registered_30_snapshots'])==set(a['by_checkpoint'])==panel_keys and
            set(roster['verified_adaptive_age_zero_twins_cpu_only'])==
            {f'{s}-{z}-{initial}' for s in seeds for z in twins.values()},
            'Registered final and initial checkpoint sets changed')
    filters=lock['reference_and_checks']
    shares={}
    for key, frozen in a['by_checkpoint'].items():
        s,arm,age=frozen['seed'],frozen['arm'],frozen['age']
        require(key==f'{s}-{arm}-{age}','Wrong checkpoint cell binding')
        ref=roster['registered_30_snapshots'][key]
        require(ref['sha256']==frozen['file_sha256'] and ref['tensor_sha256']==frozen['tensor_sha256'] and
                ref['bytes']>0,'Frozen checkpoint file/tensor binding changed')
        if age==final:
            nm=f'{s}-{arm}'
            require(ref['sha256']==anchor['e290_checkpoint_files_sha256'][nm] and
                    ref['tensor_sha256']==anchor['initialization_and_endpoint_checks'][nm]['model_tensor_sha256']==
                    calibration['checkpoint_tensors_sha256'][nm],'Final frozen tensor differs from ancestor')
        else:
            twin=twins[arm]
            twin_note=roster['verified_adaptive_age_zero_twins_cpu_only'][f'{s}-{twin}-{age}']
            signed=canary['initial_audits'][str(s)]['initial_tensor_sha256']
            require(ref['tensor_sha256']==twin_note['tensor_sha256']==signed[arm]==signed[twin],
                    'Shared initial adaptive/static tensor evidence differs')
        c=frozen['capture_canary']
        require(c['first_and_last_native_post4_exact'] is c['first_batch_replay_bitwise'] is True and
                frozen['timing']['physical_forward_batches']==365 and
                set(frozen['feature_locations'])==set(geometry['head_locations']),'Original capture or locations differ')
        require(all(0<=o['scaled_max_difference']<=filters['max_scaled_rebatched_or_pad_drift']
                    for variants in c['comparisons'].values() for o in variants.values()),
                'Registered reshape/pad fidelity gate missed')
        bridge=frozen['raw_head_walsh_bridge']
        require(len(bridge['maskwise_max_scaled_error'])==16 and
                bridge['largest_mask_error']==max(bridge['maskwise_max_scaled_error'])<=
                filters['max_scaled_linear_head_bridge_error'],'Bridge gate missed')
        for loc,data in frozen['feature_locations'].items():
            all_values=data['all_tuples']
            require(all_values['tuples']==6561 and all_values['balanced_worlds']==104976 and
                    data['nonzero_tuples']['tuples']==6560,'Incorrect location denominator')
            shares[s,arm,age,loc]=moment(all_values,filters)
            moment(data['nonzero_tuples'],filters)
            for q,z in data['radius_strata'].items():
                require(z['tuples']==obs['scalar_q_upper_bin_counts'][q],'Wrong squared-radius stratum count')
                moment(z,filters)
            for key in ('row_norm_walsh','unit_direction_walsh'):
                moment(data[key],filters)
    for kind,observed in a['analytic_reference'].items():
        moment(observed['all_tuples'],filters)
    require(a['analytic_reference']['raw_no_cue']['all_tuples']['within_tuple_cue_energy']==0. and
            close(a['analytic_reference']['normalized_teacher']['all_tuples']['teacher_mask_energy'],6560/6561),
            'Analytic cue baseline changed')
    primary={}
    rule=lock['primary_post_projection_localization']
    for arm in twins.values():
        d=[shares[s,arm,final,'pre32']-shares[s,arm,final,'post4'] for s in seeds]
        primary[arm]=contrast(seeds,d,rule)
    compare(primary,a['frozen_paired_comparisons']['primary_pre32_minus_post4_target_share'],'primary practical drop')

    pairs={'KAM_adaptive_minus_static':('K4-adaptive','K1-static',final,final),
           'dot_adaptive_minus_static':('T1-adaptive','T1-static',final,final),
           'KAM_minus_dot_adaptive':('K4-adaptive','T1-adaptive',final,final),
           'KAM_minus_dot_static':('K1-static','T1-static',final,final)}
    for owner,twin in twins.items():
        for arm in (owner,twin):
            pairs[f'{arm}_final_minus_family_initial']=(arm,owner,final,initial)
    second={}
    for name,(left,right,u,v) in pairs.items():
        second[name]={loc:contrast(seeds,[shares[s,left,u,loc]-shares[s,right,v,loc] for s in seeds])
                      for loc in geometry['head_locations']}
    compare(second,a['frozen_paired_comparisons']['secondary_same_location_target_share'],'secondary paired summaries')

    strongest=290047
    key=f'{strongest}-K4-adaptive-{final}'
    diagnostic={}
    for loc in geometry['head_locations']:
        d=a['by_checkpoint'][key]['feature_locations'][loc]['all_tuples']
        m3,m12=(d['mask_energy'][m] for m in filters['teacher_masks'])
        f1,f2=d['teacher_cross_covariance_block_frobenius']
        diagnostic[loc]={'teacher_mask_energy_share_among_all_cue_modes':shares[strongest,'K4-adaptive',final,loc],
                         'first_teacher_mask_energy':m3,'second_teacher_mask_energy':m12,
                         'first_block_covariance':f1,'second_block_covariance':f2,
                         'first_to_second_covariance_ratio':f1/f2,
                         'teacher_dimensionless_covariance':d['teacher_dimensionless_covariance']}
        require(strongest==max(seeds,key=lambda s: a['by_checkpoint'][f'{s}-K4-adaptive-{final}']
                    ['feature_locations'][loc]['all_tuples']['teacher_dimensionless_covariance']),
                'Designated strong-seed description not reproduced')
    for loc in ('pre32','post4'):
        by=outcome['results']['probe_prefix_and_control_metrics']['K4/'+loc]['selected']['teacher_reconstruction']
        require(strongest==max(seeds,key=lambda s:by[str(s)]['teacher_r2_against_zero']),
                'E308 strongest seed no longer matches the E316 diagnostic')
        diagnostic[loc]['E308_selected_teacher_r2']=by[str(strongest)]['teacher_r2_against_zero']
    require(a['wall_seconds']<=lock['run']['max_application_seconds'] and
            a['peak_allocator']['reserved_bytes']<=lock['run']['max_cuda_reserved_bytes'],
            'Physical resource limit exceeded')
    return {'verified_final_models':20,'verified_initial_models':10,'verified_extra_CPU_initial_twins':10,
            'verified_three_location_summaries':len(shares),'observations_per_model':104976,
            'max_linear_head_bridge_relative_error':max(r['raw_head_walsh_bridge']['largest_mask_error']
                                                        for r in a['by_checkpoint'].values()),
            'registered_primary_recomputed':primary,'verified_secondary_seed_paired_contrasts':len(pairs)*3,
            'strongest_adaptive_K4_seed':strongest,'strongest_seed_diagnostic':diagnostic,
            'old_held_or_response_labels_read':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e290',type=Path,default=HERE.parent/'joint_prefix_ridge_development')
    p.add_argument('--e308',type=Path,default=HERE.parent/'frozen_teacher_feature_recovery')
    args=p.parse_args()
    print(json.dumps(verify(args.e290,args.e308),sort_keys=True,indent=2,allow_nan=False))
