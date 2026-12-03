"""Owner-local E634 fit geometry and rank-six witness, retaining only private factor words."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import monotonic
import io
import json
import os
import re
import stat
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import construct_e640 as c


HERE=Path(__file__).resolve().parent
STUDY='kam-e640-fit-joint-null-constructive-v1'
E634='1eca0477a0db0fc3db25f6c2c0197df5808de73f6fdaa8eebd0dcc90b9827a24'
E634_STAGE='e100a07f0762f106a7dd47d1ccb0c91da885c38a8d074be55c83c03b21f5c1e0'
E634_PROTOCOL='0dbbf9716e061f345cf5b02d27c49ad3d62c112867133d0f406336a484b75a93'
E620='e02fff96999a3cc278a33206a81f9fdea13564da0e034b2c01b75306f4d36966'
E620_STAGE='ddae0fd17e509a4dbd144f2c61b47ccd5a58b151cbb5eb6857e73db9cb3c2f67'
E615='a652dee9916dd3b21edbfb141707a56bcecc85b7511c82d49b1915e9b6755997'
PROTOCOL='1977b7dfef4ef3900cbb342a4f43214b6975631d0a110e857c12b3faf64bc88a'
LIMIT=re.compile(r'[0-9a-f]{64}\Z')
FILES={'PROSPECTIVE_E640.md','README.md','construct_e640.py','owner_e640.py','fixture_e640.py',
       'interval_e620.py','outward.py','guard_e640.py','generated.safe.json'}
need=c.need


def pin(value):
    return type(value) is str and LIMIT.fullmatch(value) is not None


def digest(raw):
    return sha256(raw).hexdigest()


def wire(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')


def parse(raw):
    def unique(pairs):
        out=dict(pairs)
        need(len(out)==len(pairs),'exact-unique-safe-json-fields')
        return out
    def stop(_):
        need(False,'finite-safe-document')
    return json.loads(raw,object_pairs_hook=unique,parse_constant=stop)


def read(path,expected,cap):
    need(path.is_absolute() and path.resolve(strict=True)==path and pin(expected),'exact-pinned-canonical-local-file')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as source:
        meta=os.fstat(source.fileno())
        need(stat.S_ISREG(meta.st_mode) and 0<meta.st_size<=cap,'bounded-local-source-file')
        raw=source.read(cap+1)
    need(len(raw)==meta.st_size and digest(raw)==expected,'exact-complete-local-artifact')
    return raw


def manifest(root,file,sha,required=None):
    text=read(root/file,sha,32_768).decode('ascii')
    found={}
    for entry in text.splitlines():
        stamp,name=entry.split('  ',1)
        relative=Path(name)
        need(relative.name==name and name not in found and pin(stamp) and (required is None or name in required),
             'closed-source-manifest-members')
        read(root/name,stamp,2*1024**2)
        found[name]=stamp
    if required is not None:
        need(set(found)==required,'complete-stage-roster')
    return found


def equal(value,expected,scope):
    need(type(value) is dict and all(key in value and wire(value[key])==wire(want) for key,want in expected.items()),scope)


def e634_geometry_safe(path):
    card=parse(read(path,E634,32_768))
    equal(card,{'study':'kam-e634-fit-joint-nullity-v1','status':'geometry-count-verified','stage_sha256':E634_STAGE,
                'protocol_sha256':E634_PROTOCOL,'e620_fit_admission_sha256':E620,'e615_reference_sha256':E615,
                'certified_both_marginal_ranks':[384,384],'fit_components':235,'endpoint_occurrences':470,
                'complete_bank_rows':11794,'first_constructively_certified_rank_upper':6,
                'labels_tune_held_model_or_fitted_matrices_opened':False,'source_vectors_width_sequence_or_scores_emitted':False},
          'exact-parent-geometry-only-634-scope')
    row=next(item for item in card['width_certificates'] if item['rank_at_most']==6)
    equal(row,{'rank_at_most':6,'fixed_coefficient_space_dimension':2304,'endpoints_annihilated_by_left_subspace':378,
               'remaining_joint_equations_upper':2244,'kernel_dimension_lower':60},'exact-rank-six-634-geometric-certificate')
    return card


def replay_widths(card,query,banks):
    need(query.shape==(470,384) and len(banks)==235 and sum(map(len,banks))==11794,'exact-native-fit-shapes-and-roster-counts')
    costs=sorted(min(len(bank)-1,384) for bank in banks for _ in range(2))
    need(sum(costs)==card['within_bank_observation_dimension_upper'] and
         384**2-sum(costs)==card['unrestricted_joint_nullity_lower'],'independent-exact-unrestricted-constraint-census')
    for row in card['width_certificates']:
        rank=row['rank_at_most']
        excluded=384-rank
        constraints=sum(costs[:len(costs)-excluded])
        equal(row,{'fixed_coefficient_space_dimension':384*rank,'endpoints_annihilated_by_left_subspace':excluded,
                   'remaining_joint_equations_upper':constraints,'kernel_dimension_lower':max(0,384*rank-constraints)},
              'independent-frozen-width-derived-certificate')
    excluded, retained, raw=c.row_plan(banks,384,6)
    need(len(excluded)==378 and len(retained)==92 and raw==2244,'exact-usable-uncompressed-reference-difference-map')


def load_e620(stage):
    names=manifest(stage,'E620_STAGE.sha256',E620_STAGE)
    need({'owner_e620.py','train_e620.py','interval_e620.py','outward.py'}<=set(names)
         and 'fit-admission.safe.json' not in names,'exact-e620-source-only-method')
    check=tuple((path,digest(path.read_bytes())) for path in (HERE/'interval_e620.py',HERE/'outward.py'))
    need(all(names[path.name]==stamp for path,stamp in check),'immutable-inherited-e620-numerical-methods')
    need('owner_e620' not in sys.modules,'no-prior-e620-module-shadow')
    sys.path.insert(0,str(stage))
    module=import_module('owner_e620')
    need(Path(module.__file__).resolve()==stage/'owner_e620.py' and module.t.RHO.hex()==c.RHO.hex(),
         'exact-parent-source-and-rms-dose')
    return module


def authorize_numeric_source(args):
    geometry=e634_geometry_safe(args.e634_safe)
    e620=load_e620(args.e620_source)
    e620_safe=parse(read(args.e620_safe,E620,65_536))
    equal(e620_safe,{'status':'all_matched_fit_arms_certified','stage_sha256':E620_STAGE,
                    'tune_or_held_payload_opened':False},'exact-source-dose-and-full-marginal-admission')
    reference=e620_safe['reference']
    need(reference['rho_hex']==c.RHO.hex() and reference['full_original_dimensions_certified']==384
         and reference['query_chart_gram_eigen_bounds'][0]>0
         and reference['contrast_chart_gram_eigen_bounds'][0]>0,'independent-certified-full-reference-product-support')
    old=e620.verified_e615(args.e615_source)
    core,owner=old.bind_e495(args.e495_source)
    # Call only the fit reference/numeric loaders. This path never calls original_labels or fit_pipeline.
    aggregate,fit,proof=e620.authenticate(args,core,owner,old)
    _,_,_,_,query,banks=e620.numeric_source(args,core,owner,old,fit,proof,aggregate)
    replay_widths(geometry,query,banks)
    return query,banks


def private_write(path,raw):
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),'wb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(raw)


def factor_bytes(factors):
    stream=io.BytesIO()
    np.savez(stream,left=factors[0],right=factors[1])
    raw=stream.getvalue()
    need(0<len(raw)<=64*1024,'bounded-two-factor-private-archive')
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        need(set(data.files)=={'left','right'} and all(
            data[name].dtype.str=='<f8' and data[name].shape==factors[i].shape
            and np.array_equal(data[name].view('<u8'),factors[i].view('<u8')) for i,name in enumerate(('left','right'))),
            'exact-private-binary64-factor-words-replay')
    return raw


def fresh_output(output):
    need(output.is_absolute() and output.parent.resolve(strict=True)==output.parent and not output.exists()
         and not output.is_symlink(),'fresh-canonical-local-owner-output')
    base=output.parent.stat()
    need(stat.S_ISDIR(base.st_mode) and base.st_uid==os.geteuid() and stat.S_IMODE(base.st_mode)==0o700,
         'mode0700-current-owner-output-parent')


def publish(output,envelope,factors):
    fresh_output(output)
    raw=factor_bytes(factors) if factors is not None else None
    shape=envelope.get('result',{}).get('stored_factor_shapes')
    need((raw is not None)==bool(envelope.get('result',{}).get('admitted',False)),
         'release-private-factors-only-after-complete-certificate')
    output.mkdir(mode=0o700)
    touched=[]
    try:
        info=None
        if raw is not None:
            factor_path=output/'factors.private.npz'
            touched.append(factor_path)
            stamp=private_write(factor_path,raw)
            info={'file':'factors.private.npz','bytes':len(raw),'sha256':stamp,'dtype':'<f8','factor_shapes':shape,
                  'owner_local_only':True}
        safe=output/'constructive-null.safe.json'
        touched.append(safe)
        return private_write(safe,wire(envelope|{'private_factor_archive':info,'factor_entries_or_coordinates_emitted':False}))
    except BaseException:
        for path in reversed(touched):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise


def run(args):
    begun=monotonic()
    deadline=begun+c.WALL
    stage=manifest(HERE,'E640_STAGE.sha256',args.stage_sha256,FILES)
    need(stage['PROSPECTIVE_E640.md']==PROTOCOL,'exact-frozen-registered-prospect')
    fresh_output(args.output)
    common={'study':STUDY,'stage_sha256':args.stage_sha256,'protocol_sha256':PROTOCOL,
            'e634_safe_sha256':E634,'e620_safe_sha256':E620,'e615_safe_sha256':E615,
            'fit_labels_fitted_matrices_tune_held_or_model_opened':False,'gpu_or_network_used':False}
    phase='exact-blind-old-fit-source-admission'
    try:
        with threadpool_limits(limits=2):
            query,banks=authorize_numeric_source(args)
            with threadpool_limits(limits=2):
                actual=threadpool_info()
                need(bool(actual) and all(0<row['num_threads']<=2 for row in actual),'two-bounded-cpu-threadpools')
                phase='deterministic-qr-and-independent-outward-certificate'
                factors,report=c.constructive_replay(query,banks,deadline)
        result=common|{'status':'stored-rank-at-most-six-certificate-pass' if factors is not None else 'quantitative-certificate-stop',
                       'old_fit_source_widths_exactly_replayed':True,'result':report,
                       'cpu_threads_max':max(row['num_threads'] for row in actual),'peak_rss_bytes':c.memory_peak(),
                       'wall_seconds':monotonic()-begun}
        c.guard(deadline)
        return publish(args.output,result,factors)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError,np.linalg.LinAlgError,ImportError) as error:
        reason=str(error)
        reason=reason if re.fullmatch(r'(?:e640|e620|e615|fractional-dual)-[a-z0-9_-]+',reason) else 'e640-exact-source-or-numerical-stop'
        return publish(args.output,common|{'status':'bounded-source-or-numerical-stop','phase':phase,'reason':reason},None)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--stage-sha256',required=True)
    for name in ('e634-safe','e620-source','e620-safe','e615-source','e615-aggregate','e495-source','e495-proof',
                 'e495-fit','parents','e450-handoff','fit-tokens','fit-features','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    try:
        print(run(args))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError,ImportError):
        raise SystemExit('e640-stage-or-output-custody-stop') from None


if __name__=='__main__':
    main()
