"""Independently verify E315 aggregate evidence. No model, network or held inputs."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT_PINS = {
    'aggregate.json':'297651dbba29c308ad8cba624b65155d7fc543dfa8303fc98100129ff1c1a933',
    'flash-replay.json':'90684720d808cf93ad7305c0b7a0c4f2a9ea7e8c503f1dad8ba17917476153db',
    'neutral-shadow.json':'b6868f0fa35efab60f221ddf1dfbcb9b0da983ea854496872ee02b9f8eeb18f9',
    'development-source.json':'3862e70f249f9c6613e37058a1dff9888b4ae189f4263d57fa5444f2b07af1e0',
    'generated-hook-canary.json':'fcebaccd2d943ec74dc4b0efda045c3882a82b52d9dd44a985eb8c48e5267080',
    'HPG_E315_STAGE.sha256':'83178fb124a0232286d7aa503d3458f729a610525f900c9f34505fac7f2c1493',
}
SEEDS = (301037,301051,301067,301079,301093)
ARMS = ('bank-affine','bank-q-silu','bank-qk-silu','wide-affine','wide-q-silu','wide-qk-silu')
WIDTHS = ('48','80')
TASK_PREFIX = {'equality':'equality','first_alias':'first'}
COLUMNS = {'strict':'strict','single_view_accuracy':'accuracy','nll':'nll'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def near(a,b):
    return isclose(a,b,rel_tol=1e-12,abs_tol=1e-13)


def manifest(p):
    return {k:v for v,k in (r.split(maxsplit=1) for r in p.read_text().splitlines())}


def unit_count(fraction,n):
    number=round(fraction*n)
    require(0<=number<=n and near(fraction,number/n),'Invalid integer accuracy count')
    return number


def run(e301):
    for f,digest in OUTPUT_PINS.items():
        require(pin(HERE/f)==digest,'Changed E315 source or result commitment: '+f)
    published=manifest(HERE/'HPG_E315_STAGE.sha256')
    for name in ('HANDOFF_E315.md','LOCK_E315.json','PROSPECTIVE_E315.md','attention_e315.py',
                 'e315_l4.sbatch','fixture_e315.py','generated-checks.json','run_e315.py'):
        require(pin(HERE/name)==published[name],'Released E315 source differs: '+name)
    cfg, result, neutral, replay, source, hook = [load(HERE/f) for f in (
        'LOCK_E315.json','aggregate.json','neutral-shadow.json','flash-replay.json',
        'development-source.json','generated-hook-canary.json')]
    require(pin(HERE/'LOCK_E315.json')==result['plan_sha256'] and
            pin(HERE/'PROSPECTIVE_E315.md')==cfg['prospective_sha256']==result['prospective_sha256'],
            'The prospective protocol was replaced')
    safe_ancestors={'development-release.json':'e301_development_sha256',
                    'generated-l4-canary.json':'e301_l4_canary_sha256',
                    'HPG_E301_STAGE.sha256':'e301_manifest_sha256'}
    for f,k in safe_ancestors.items():
        require(pin(e301/f)==cfg[k],'Wrong published E301 development ancestor: '+f)
    e301_manifest=manifest(e301/'HPG_E301_STAGE.sha256')
    require(e301_manifest['LOCK_E301.json']==cfg['e301_plan_sha256'],
            'E301 plan digest does not match its public stage manifest')
    dev=load(e301/'development-release.json')
    parent_canary=load(e301/'generated-l4-canary.json')
    require(dev['canary_sha256']==cfg['e301_l4_canary_sha256'] and
            dev['plan_sha256']==parent_canary['plan_sha256']==cfg['e301_plan_sha256'] and
            dev['held_scores_or_wire_opened'] is False and dev['decision']['held_release'] is False and
            dev['decision']['same_paired_seeds_passing']==0 and dev['decision']['frozen_endpoint']==2048 and
            parent_canary['fit_admission'] is True and parent_canary['held_opened'] is False,
            'E301 original closed development outcome differs')

    for f,field in {
        'flash-replay.json':'native_replay_sha256','neutral-shadow.json':'neutral_shadow_sha256',
        'development-source.json':'source_sha256','generated-hook-canary.json':'generated_hook_canary_sha256',
    }.items():
        require(result[field]==OUTPUT_PINS[f],'E315 aggregate does not bind '+f)
    require(all(x['study']==cfg['study'] and x['held_opened'] is False
                for x in (result,neutral,replay,source,hook)) and
            result['development_only'] is True and result['frozen_states_reauthenticated'] is True and
            result['target_sham_outcomes_executed'] is True and result['terminal_status']=='complete' and
            replay['original_development_sha256']==result['original_development_sha256']==cfg['e301_development_sha256'] and
            replay['status']=='all-native-flash-replays-exact' and neutral['status']=='shadow-ready' and
            neutral['target_sham_outcomes_executed'] is False and hook['native_development_opened'] is False,
            'E315 timeline or source boundary changed')
    expected={f'{seed}:{arm}' for seed in SEEDS for arm in ARMS}
    for d in (replay['development_metrics'],neutral['conditions'],result['conditions'],dev['development_trajectory'],
              replay['terminal_receipts_sha256'],result['frozen_checkpoint_files_and_tensors_sha256']):
        require(set(d)==expected,'E315 30 paired fit cells changed')
    require(dev['terminal_receipts_sha256']==replay['terminal_receipts_sha256'] and
            hook['weights_sha256']==result['frozen_checkpoint_files_and_tensors_sha256'],
            'E301 terminal or E315 frozen weight pins do not match')
    canary_source=parent_canary['source']['development']
    for w in WIDTHS:
        s=source['source'][w]
        require(s['wire']==canary_source[w] and s['wire']['wire_rows']==3072 and
                s['wire']['groups']==384 and s['wire']['width']==int(w),'Exact generated development wire differed')
        typed=s['direct_typed_extraction']
        require(typed['context_groups']==384 and typed['scored_equality']==typed['scored_first_alias']==1536 and
                all(typed[k]==1. for k in ('equality_accuracy','equality_strict','first_alias_accuracy','first_alias_strict')),
                'The independent typed oracle did not match both registered quartets')

    max_mismatch=max_nll=max_logit=0.
    bit_drift_cells=0
    for key in expected:
        require(set(replay['development_metrics'][key])==set(neutral['conditions'][key])==
                set(result['conditions'][key])==set(WIDTHS),'Wrong development widths per model')
        endpoint=dev['development_trajectory'][key][-1]
        require(endpoint['age']==2048,'Wrong original E301 endpoint')
        for w in WIDTHS:
            old=replay['development_metrics'][key][w]
            require(old==endpoint['modes'][w]['full'] and old['quartets_per_task']==384,
                    'Native exact endpoint not equal to original E301 development')
            n=neutral['conditions'][key][w]['placements']['both']
            drift=n['difference_from_exact_native_flash']
            h=drift['prediction_mismatch_fraction']
            t=max(i['mean_absolute_nll_drift'] for i in drift['tasks'].values())
            require(set(drift['tasks'])==set(TASK_PREFIX) and h<=cfg['shadow']['prediction_mismatch_must_be_at_most'] and
                    t<cfg['shadow']['per_task_mean_abs_nll_drift_must_be_below'] and
                    n['within_registered_tolerance'] is True and drift['logical_logits']==6144,
                    'A registered all-layer neutral cell missed')
            max_mismatch=max(max_mismatch,h)
            max_nll=max(max_nll,t)
            max_logit=max(max_logit,drift['max_abs_logit_drift'])
            bit_drift_cells+=int(not drift['raw_logits_bit_identical'])
    require(replay['checkpoint_width_cells']==neutral['all_layer_cells_checked']==60 and
            neutral['all_layer_cells_failed']==result['shadow_failed_checkpoint_width_cells']==0 and
            neutral['thresholds']==cfg['shadow'],'Wrong numerical gate receipt')

    def values(seed,arm,w,placement,mode,metric):
        panel=result['conditions'][f'{seed}:{arm}'][w][placement][mode]
        return tuple(panel[lane]['score'][metric] for lane in ('target','sham'))

    comparisons=0
    for mode in cfg['modes']:
        for placement in cfg['placements']:
            for w in WIDTHS:
                for arm in ARMS:
                    row=result['paired_mean_differences_by_architecture_and_qk'][mode][placement][w][arm]
                    for task,prefix in TASK_PREFIX.items():
                        for field,column in COLUMNS.items():
                            d=[]
                            for seed in SEEDS:
                                a,b=values(seed,arm,w,placement,mode,prefix+'_'+column)
                                if field!='nll':
                                    unit_count(a,384 if field=='strict' else 1536)
                                    unit_count(b,384 if field=='strict' else 1536)
                                else:
                                    require(isfinite(a) and isfinite(b) and min(a,b)>=0.,'Invalid held-closed development NLL')
                                d.append(a-b)
                            point=row[task][field]
                            require(len(point['by_seed'])==5 and all(near(a,b) for a,b in zip(d,point['by_seed']))
                                    and near(fsum(d)/5,point['target_minus_sham']),'Wrong published E315 reduction')
                            comparisons+=1
    primary=cfg['primary']
    effects={}
    scores={}
    for w in WIDTHS:
        buckets={'target':0,'sham':0,'stock':0,'neutral':0}
        by_seed={}
        for seed in SEEDS:
            numerator=0
            for arm in ARMS:
                item=f'{seed}:{arm}'
                a,b=values(seed,arm,w,primary['placement'],primary['mode'],'equality_strict')
                aa,bb=unit_count(a,384),unit_count(b,384)
                numerator+=aa-bb
                buckets['target']+=aa
                buckets['sham']+=bb
                buckets['stock']+=unit_count(replay['development_metrics'][item][w]['equality_strict'],384)
                buckets['neutral']+=unit_count(neutral['conditions'][item][w]['placements']['both']['score']['equality_strict'],384)
            by_seed[str(seed)]=Fraction(numerator,384*len(ARMS))
        effects[w]=by_seed
        scores[w]={'strict_quartet_counts':buckets,'matched_denominator':384*len(ARMS)*len(SEEDS),
                   'mean_target_minus_sham':float(sum(by_seed.values())/len(SEEDS))}
    w=str(primary['width'])
    empirical=scores[w]['mean_target_minus_sham']
    signs=sum(e>0 for e in effects[w].values())
    saved=result['registered_primary']
    lower,upper=saved['paired_crossed_95']
    achieved=empirical>=primary['minimum_gain'] and lower>0. and signs>=primary['minimum_favorable_seeds']
    require(saved['width']==int(w) and saved['mode']==primary['mode'] and saved['placement']==primary['placement'] and
            saved['paired_seed_groups']==5 and saved['equal_weight_per_seed_arm_count']==6 and
            saved['paired_context_groups']==384 and set(saved['by_seed'])==set(effects[w]) and
            all(near(float(v),saved['by_seed'][s]) for s,v in effects[w].items()) and
            near(empirical,saved['paired_equality_strict_target_minus_sham']) and signs==saved['favorable_seed_count'] and
            -1<=lower<=upper<=1 and saved['registered_access_gain_passed'] is achieved,
            'E315 primary estimate or frozen decision differs')
    return {
        'verified_e301_native_exact_checkpoint_widths':60,'verified_eligible_neutral_checkpoint_widths':60,
        'all_layer_neutral_not_bit_exact_checkpoint_widths':bit_drift_cells,
        'max_neutral_prediction_mismatch_fraction':max_mismatch,'max_neutral_mean_absolute_task_nll_drift':max_nll,
        'max_neutral_raw_logit_drift':max_logit,'verified_seed_arm_task_reductions':comparisons,
        'strict_equality_both_plus6':scores,'primary_favorable_seed_count':signs,
        'primary_saved_crossed95_only_receipt_verified':[lower,upper],'primary_gate_passed':achieved,
        'old_held_opened':False,
    }


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e301',type=Path,default=HERE.parent/'contextual_qk_bank_development')
    a=p.parse_args()
    print(json.dumps(run(a.e301),sort_keys=True,indent=2,allow_nan=False))
