"""Owner-local diagnostic for an existing authenticated E668 fit only."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import stat
import sys

ROOT=Path(__file__).resolve().parent
STUDY='kam-e670-imtqa-fit-direction-v1'
PROTOCOL='6715d442cd49f395f2293d054e2849098f2f152897f01b722a8d15954e4e7265'
E668_FIT_LOCK='65855363c108ce51270a01f8e642005c9640da2b45850ca83a72d7b30c426880'
E668_RANKER='054a2ddce433cb8fa34a371bb814d405143a5d062d7ac52ed92af9a4677ac7cd'
E668_SOURCE='33375de13057ec97062ee7eefccc0e2b52e7a138dac4d8a3ae13c32a96801e6c'
E668_PROTOCOL='84bedd690112f1233bcbc0731832fe1da28f7cd6ca10bb41e73c720957d3ef55'


def need(result,reason):
    if not result:
        raise ValueError('e670-'+reason)


def pin(value):
    return type(value) is str and re.fullmatch(r'[0-9a-f]{64}',value) is not None


def read(path,digest,cap,*,private=False):
    need(pin(digest) and path.is_absolute() and path.parent.resolve(strict=True)==path.parent,
         'exact-canonical-bounded-artifact')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
        a=os.fstat(stream.fileno())
        need(stat.S_ISREG(a.st_mode) and 0<a.st_size<=cap and
             (not private or (stat.S_IMODE(a.st_mode)==0o600 and a.st_uid==os.geteuid())),
             'readable-owner-mode-safe-or-source-file')
        data=stream.read(cap+1)
        b=os.fstat(stream.fileno())
    need(len(data)==a.st_size==b.st_size and a.st_mtime_ns==b.st_mtime_ns
         and sha256(data).hexdigest()==digest,'unchanged-durable-input-pin')
    return data


def files(root,filename,pinstr):
    raw=read(root/filename,pinstr,16384)
    content={}
    for row in raw.decode('ascii').splitlines():
        digest,name=row.split('  ',1)
        p=Path(name)
        need(len(p.parts)==1 and not p.is_absolute() and p.as_posix()==name
             and '..' not in p.parts and name not in content,'exact-simple-manifest-roster')
        read(root/p,digest,524288)
        content[name]=digest
    return content


def authorized(args):
    need(args.protocol_sha256==PROTOCOL and args.fit_lock_sha256==E668_FIT_LOCK,
         'exact-preregistered-protocol-and-existing-fit-lock')
    doc=read(args.protocol,args.protocol_sha256,131072)
    stage=files(ROOT,'E670_STAGE.sha256',args.stage_sha256)
    need({'diagnose_e670.py','run_e670.py','fixture_e670.py','PROSPECTIVE_E670.md'}<=stage.keys()
         and stage['PROSPECTIVE_E670.md']==args.protocol_sha256 and bool(doc),
         'exact-frozen-fit-only-protocol-stage')
    expected={'study':STUDY,'status':'approved-owner-local-fit-direction-only','protocol_sha256':args.protocol_sha256,
              'stage_sha256':args.stage_sha256,'e668_ranker_stage_sha256':E668_RANKER,
              'fit_lock_sha256':args.fit_lock_sha256,'fit_role_receipt_sha256':args.fit_role_receipt_sha256,
              'fit_worker_encoding_allowed':True,'optimizer_allowed':False,'tune_or_assessment_access_allowed':False}
    data=json.loads(read(args.authorization,args.authorization_sha256,8192,private=True))
    need(data==expected and data['fit_worker_encoding_allowed'] is True and data['optimizer_allowed'] is False
         and data['tune_or_assessment_access_allowed'] is False and pin(args.fit_lock_sha256)
         and pin(args.fit_role_receipt_sha256),'explicit-exact-fit-only-owner-authorization')


def bind_parent(args):
    d=args.e668_ranker
    entries=files(d,'E668_RANKER_STAGE.sha256',E668_RANKER)
    need({'run_e668.py','ranker_e668.py','interval_e668.py','PROSPECTIVE_E668.md'}<=entries.keys()
         and entries['PROSPECTIVE_E668.md']==E668_PROTOCOL,'unchanged-admitted-estimator-stage')
    sys.path.insert(0,str(d))
    module=import_module('run_e668')
    need(Path(module.__file__).resolve()==d/'run_e668.py' and module.PROTOCOL==E668_PROTOCOL
         and module.SOURCE==E668_SOURCE,'exact-e668-source-module-and-protocol')
    module.validate_stage(E668_RANKER)
    return module


def compute(args,runner,source,engine_factory,lock):
    """No fit, tuning, scoring held, or owner-key operations are exposed."""
    import diagnose_e670 as logic
    prior,selected=runner.read_fit(args.fit_dir,args.fit_lock_sha256,E668_RANKER)
    need(prior['role_receipt_sha256']['fit']==args.fit_role_receipt_sha256
         and selected.chart.basis.shape==(384,64) and selected.u.shape==(3,64),
         'same-admitted-fit-role-receipt-and-whitened-chart')
    receipt,packet,truth=runner.check_role(source,args.fit_worker,args.fit_role_receipt_sha256,'fit')
    need(truth is not None and receipt['candidates']['sha256']==prior['role_candidates_sha256']['fit'],
         'same-admitted-fit-candidate-packet')
    edges,_=runner.rank.expansion(packet,truth)
    runner.same_edges(source,packet,truth,edges)
    actual=engine_factory(args.assets,lock)
    frozen=logic.PreserveNumericalWitness(actual)
    fin,features=runner.encode_role(packet,frozen,lock,actual.canary())
    need(features==prior['feature_receipts']['fit'],'exact-frozen-fit-feature-receipt-replay')
    witness=frozen.witnesses(packet)
    need(selected.chart.basis.shape==(384,64) and selected.u.shape==(3,64),
         'exact-archived-three-arm-chart-width')
    diagnostics=logic.diagnose(fin,selected,witness,edges)
    need((diagnostics['fit_gadgets'],diagnostics['fit_questions'],diagnostics['candidate_occurrences'])==
         (124,248,10082),'complete-registered-fit-only-geometry')
    need((diagnostics['fit_gadgets'],diagnostics['fit_questions'],diagnostics['candidate_occurrences'])==
         (124,248,10082),'exact-prospect-fit-role-dimensions')
    return {'study':STUDY,'status':'complete-fit-only-direction-diagnostic',
            'stage_sha256':args.stage_sha256,'protocol_sha256':args.protocol_sha256,
            'authorization_sha256':args.authorization_sha256,'parent_e668_ranker_stage_sha256':E668_RANKER,
            'fit_lock_sha256':args.fit_lock_sha256,'fit_role_receipt_sha256':args.fit_role_receipt_sha256,
            'fit_candidates_sha256':receipt['candidates']['sha256'],
            'fit_features_sha256':features['numeric_features_sha256'],
            'same_frozen_fit_feature_receipt':True,'fit_encoder_replayed':True,
            'optimizer_steps':0,'tune_role_opened':False,'assessment_role_opened':False,
            'owner_key_opened':False,'row_or_parameter_arrays_emitted':False,'diagnostic':diagnostics}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('protocol','authorization','e668-ranker','source-stage','e665-stage','fit-dir','fit-worker','assets','output'):
        p.add_argument('--'+field,type=Path,required=True)
    for field in ('protocol-sha256','authorization-sha256','stage-sha256','fit-lock-sha256','fit-role-receipt-sha256'):
        p.add_argument('--'+field,required=True)
    args=p.parse_args()
    try:
        authorized(args)
        parent=args.output.parent
        need(args.output.is_absolute() and parent.resolve(strict=True)==parent and not args.output.exists()
             and not args.output.is_symlink() and stat.S_IMODE(parent.stat().st_mode)==0o700 and
             parent.stat().st_uid==os.geteuid(),'fresh-private-safe-receipt-destination')
        runner=bind_parent(args)
        source,module,lock=runner.import_inputs(args.source_stage,args.e665_stage)
        result=compute(args,runner,source,module.FrozenE5,lock)
        out=runner.write(args.output,runner.wire(result))
        print(out['sha256'])
    except Exception as error:
        reason=str(error)
        if re.fullmatch(r'e(?:668|670)-[a-z0-9-]+',reason) is None:
            reason='e670-typed-fit-only-diagnostic-stop'
        raise SystemExit(reason) from None


if __name__=='__main__':
    main()
