"""Owner-local E583 authentication and aggregate-only entry point."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module, util
from pathlib import Path
from fractions import Fraction
from time import perf_counter
import math
import re
import resource
import sys
import zipfile

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import capacity_e583 as work


ROOT=Path(__file__).resolve().parent
STUDY='kam-conditionalqa-label-conditioned-capacity-e583-v1'
E581='e9705d9ff444a83ec85cad1c187d897993b8a12ca719d07920d46764da770be9'
E501='5745c875e6fe9730bac29a844fbb976f59d830cbc38aa25fa9b50e24e32eb47d'
E506='5a3aa288f93a10abbf006c83fdf72e8d21a90967bc856f93f84a0b4359b2cfd4'
E510='022f754d2871e54d24a4a3925076dc1916e8515a07c30526f33b439727b36296'
STAGE_FILES={'PROSPECTIVE_E583.md','README.md','capacity_e583.py','owner_e583.py','fixture_e583.py','GENERATED.safe.json'}
GRADE={'handoff','handoff_sha256','materializer_stage_sha256','rank','rank_sha256','gold','calibration','calibration_sha256'}
CONFIG=GRADE|{'e581_stage','e581_aggregate','e581_aggregate_sha256','blind','encoding','encoding_sha256',
              'e501_source','e506_source','e510_source'}


def manifest(root,name,pin,roster=None):
    work.need(root.is_absolute() and root.is_dir() and root.resolve(strict=True)==root,'canonical_source_stage')
    source=root/name
    work.need(source.resolve(strict=True)==source and 0<source.stat().st_size<=16384,'bounded_source_manifest')
    raw=source.read_bytes()
    work.need(sha256(raw).hexdigest()==pin,'authenticated_ancestor_manifest')
    result={}
    for line in raw.decode('ascii').splitlines():
        digest,key=line.split('  ',1)
        work.need(re.fullmatch(r'[A-Za-z0-9_.-]+',key) is not None and key not in result,'exact_unique_manifest_paths')
        leaf=root/key
        work.need(leaf.resolve(strict=True)==leaf and leaf.is_file() and 0<leaf.stat().st_size<=1048576 and
                  sha256(leaf.read_bytes()).hexdigest()==digest,'exact_bound_ancestor_source_bytes')
        result[key]=digest
    work.need(roster is None or set(result)==roster,'exact_own_source_roster')
    return result


def predictive(root):
    folder=Path(root)
    manifest(folder,'E580_E581_STAGE.sha256',E581)
    sys.path.insert(0,str(folder))
    try:
        c,s,g=(import_module(x) for x in ('common_e580','score_e580','grade_e581'))
        work.need(all(Path(m.__file__).resolve()==folder/(m.__name__+'.py') for m in (c,s,g)),
                  'verified_eb580_581_module_path')
    finally:
        sys.path.remove(str(folder))
    return c,s,g,c.stage(E581)


def load_exact(root,file,name,expected_hash):
    source=root/file
    work.need(sha256(source.read_bytes()).hexdigest()==expected_hash,'exact_numerical_module_pin')
    spec=util.spec_from_file_location(name,source)
    prior=sys.modules.get(name)
    work.need(prior is None or Path(prior.__file__).resolve()==source,'unique_inherited_numerical_module_path')
    module=util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def libs(e501,e506,e510):
    dirs=tuple(map(Path,(e501,e506,e510)))
    for folder,mid,pin in zip(dirs,('E501_STAGE.sha256','E506_STAGE.sha256','E510_STAGE.sha256'),(E501,E506,E510),strict=True):
        manifest(folder,mid,pin)
    signatures=(
        ('joint_e501','92d80f21f3c671065c01d0eb0e048dc28c3bf22908db5c2d6520f6601a9fbd92'),
        ('raw_e506','63354b009d92145cb133166958b3c41b72d56a23471c7df11b9800a5f47410a1'),
        ('capacity_e510','24a6fffccd7a075e73826a8cb058553662b269c1ceb40143ccd5a8f1be59d388'))
    return tuple(load_exact(d,n+'.py',n,pin) for d,(n,pin) in zip(dirs,signatures,strict=True))


def authenticate_grade(c,g,scope,config):
    grade=c.record(config['e581_aggregate'],config['e581_aggregate_sha256'],private=True)
    c.check(grade,{**scope,'study':c.GRADE,'role':c.HELD,'phase':'held','status':'complete',
                   'source_safe_sha256':c.E570,'handoff_sha256':config['handoff_sha256'],'rank_sha256':config['rank_sha256'],
                   'pairs':401,'endpoints':802,'strong_pairs':374,
                   'fit_sha256':c.FIT,'matrix_sha256':c.MATRICES,'calibration_sha256':config['calibration_sha256'],
                   'gold_opened_only_after_complete_rank_authentication':True,'rank_native_exact_dyadic_stored_score_direction':True,
                   'original_publisher_test_opened':False,'owner_rows_emitted':False,'no_label_conditioned_capacity_oracles':True},
            'e583_complete_actual_predictive_held_grade_before_any_support_key')
    non_gold={k:config[k] for k in sorted(GRADE-{'gold'})}
    src,rank,arr=g.rank_auth(non_gold,scope,c.HELD)
    c.check(grade,{'ranking_sha256':rank['ranking_sha256']},'e583_parent_score_hash_exact')
    report=grade['aggregate']
    c.check(report,{'pairs':401,'endpoints':802,'paired_interval_draws':20_000,'paired_interval_seed':574097},
            'e583_fixed_predictive_result_denominator')
    c.require(set(report['arms'])==set(c.ARMS[c.HELD]),'e583_exact_frozen_predictive_arm_roster')
    frozen={}
    for arm in c.MODEL:
        frozen[arm]={}
        for metric in work.METRICS:
            val=report['arms'][arm][metric]
            c.require(type(val) is float and math.isfinite(val) and 0<=val<=1,'e583_finite_held_baseline_metric')
            n=round(val*401)
            c.require(float(Fraction(n,401))==val,'e583_exact_fixed_cohort_metric_count')
            frozen[arm][metric]=n
    c.require(type(report['overall_practical_transfer_gate_passed']) is bool,'e583_known_held_gate')
    return src,rank,arr,frozen,report['overall_practical_transfer_gate_passed']


def features(c,s,config,source,rank,rank_data):
    blind=Path(config['blind'])
    pins=rank['source_pins']
    c.check(pins,{'encoding_receipt_sha256':config['encoding_sha256']},'e583_exact_original_encoding_receipt')
    token=c.record(blind/'token-receipt.safe.json',source['blind_receipt_sha256'],private=True)
    c.check(token,{'study':c.SOURCE_STUDY,'role':c.HELD,'source_safe_sha256':c.E570,'questions':802,
                   'candidate_instances':rank['candidate_occurrences'],'tokenizer_sha256':c.TOKENIZER,
                   'long_input_policy_sha256':c.LONG,'encoder_revision':c.E5,'tokens_sha256':source['tokens_sha256'],
                   'request_index_sha256':source['request_index_sha256'],'no_truncation':True,
                   'gold_or_model_scores_opened':False,'table_rows':0},'e583_exact_e572_blind_token_role')
    token_arrays=c.npz(c.read(blind/'tokens.private.npz',source['tokens_sha256'],c.CAP,private=True),s.TOKEN_FIELDS)
    ptr,qref,kref,denoms=s.checked_tokens(token_arrays,token)
    ids=c.npz(c.read(blind/'request-index.private.npz',source['request_index_sha256'],c.MIB,private=True),{'request_ids'})
    c.require(np.array_equal(ptr,rank_data['candidate_indptr']) and np.array_equal(kref,rank_data['candidate_reference']) and
              ids['request_ids'].dtype==np.uint8 and np.array_equal(ids['request_ids'],rank_data['request_ids']),
              'e583_original_rank_and_feature_order_and_opaque_ids')
    loc=Path(config['encoding'])
    enc=s.encoding_header(loc,config['encoding_sha256'],c.HELD,source,denoms)
    c.check(enc,{'features_sha256':pins['features_sha256']},'e583_exact_stored_feature_bytes_from_sealed_rank')
    vectors=c.npz(c.read(loc/'features.private.npz',enc['features_sha256'],c.CAP,private=True),{'query','passage'})
    for role,v in vectors.items():
        c.require(v.dtype==np.float32 and v.shape==(denoms[role],384) and np.isfinite(v).all() and
                  np.max(np.abs(np.linalg.norm(v,axis=1)-1.))<2e-6,'e583_exact_normalized_stored_fp32_features')
    return ptr,qref,kref,vectors


def input_stage(c,s,g,scope,config):
    src,rank,arr,frozen,gate=authenticate_grade(c,g,scope,config)
    ptr,qref,kref,vec=features(c,s,config,src,rank,arr)
    gold=c.record(config['gold'],src['owner_gold_key_sha256'],private=True,cap=3*c.MIB)
    joins=g.owner_pairs(gold,src,arr)
    del gold,arr
    rows=[]
    for (i,j),(a,b),_,_ in joins:
        lo,hi=ptr[i:i+2]
        rows.append(work.Twin(vec['query'][qref[[i,j]]],vec['passage'][kref[lo:hi]],(a,b)))
    work.need(len(rows)==401 and 2*sum(len(t.keys) for t in rows)==rank['candidate_occurrences'],
              'complete_original_held_banks_rejoined')
    return tuple(rows),frozen,gate,rank['source_pins']


def execute(a):
    begin=perf_counter()
    self_source=manifest(ROOT,'E583_STAGE.sha256',a.stage_sha256,STAGE_FILES)
    # Read only the private path/commitment configuration, then authenticate all executable ancestors.
    import json
    cfg_path=a.config
    work.need(cfg_path.is_absolute() and cfg_path.resolve(strict=True)==cfg_path and cfg_path.is_file() and
              not cfg_path.stat().st_mode & 0o077 and 0<cfg_path.stat().st_size<=16384,'owner_canonical_small_config')
    hint=json.loads(cfg_path.read_bytes())
    work.need(set(hint)==CONFIG,'exact_owner_config_roster')
    c,s,g,scope=predictive(hint['e581_stage'])
    cfg=c.record(a.config,None,private=True,cap=16384)
    work.need(cfg==hint,'immutable_owner_config_match')
    modules=libs(cfg['e501_source'],cfg['e506_source'],cfg['e510_source'])
    with threadpool_limits(limits=2):
        thread_report=threadpool_info()
        work.need(thread_report and all(0<x['num_threads']<=2 for x in thread_report),
                  'bounded_two_cpu_threads_for_all_exact_and_numerical_work')
        rows,frozen,baseline_gate,pins=input_stage(c,s,g,scope,cfg)
        try:
            outcome=work.run(rows,frozen,modules)
        except ValueError as problem:
            if str(problem) not in {'e583-bounded_width','e583-bounded_original_candidate_occurrences',
                                    'e583-bounded_original_raw_constraints'}:
                raise
            outcome={'status':'resource_cap_unresolved','cap':str(problem).removeprefix('e583-'),
                     'pairs':len(rows),'endpoints':2*len(rows)}
    elapsed=perf_counter()-begin
    work.need(elapsed<900,'whole_application_time_cap')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss=int(rss*(1 if sys.platform=='darwin' else 1024))
    receipt={'study':STUDY,'stage_sha256':a.stage_sha256,'protocol_sha256':self_source['PROSPECTIVE_E583.md'],
             'role':c.HELD,'e581_stage_sha256':E581,'e581_aggregate_sha256':cfg['e581_aggregate_sha256'],
             'e580_rank_sha256':cfg['rank_sha256'],'e572_role_source_pins':pins,
             'all_target_labels_used_after_sealed_predictive_grade':True,'prior_predictive_gate_passed':baseline_gate,
             'e501_stage_sha256':E501,'e506_stage_sha256':E506,'e510_stage_sha256':E510,
             'owner_local_only':True,'no_rows_ranks_scores_weights_winners_or_coordinates_emitted':True,
             'transductive_constructive_scope':True,'raw_or_capacity_prediction_claim':False,'no_official_test_opened':True,
             'result':outcome,'wall_sec':elapsed,'cpu_threads_max':max(x['num_threads'] for x in thread_report),
             'peak_resident_bytes':rss}
    work.need(rss<=4*1024**3,'whole_application_resident_cap')
    return c.release(a.output,'capacity.safe.json',receipt)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--stage-sha256',required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    try:
        print(execute(p.parse_args()))
    except (ValueError,KeyError,OverflowError,TypeError,RuntimeError,OSError,ImportError,zipfile.BadZipFile):
        raise SystemExit('e583-exact-source-or-capacity-admission-stop') from None


if __name__=='__main__':
    main()
