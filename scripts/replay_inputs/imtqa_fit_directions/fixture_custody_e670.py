"""Generated fit-only authorization checks with metadata, without roles or assets."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import run_e670 as run


def reject(args,reason):
    try:
        run.authorized(args)
    except ValueError as exc:
        assert str(exc)=='e670-'+reason
    else:
        raise AssertionError('unauthorized fit diagnostic')


def main(directory):
    stage=sha256((directory/'E670_STAGE.sha256').read_bytes()).hexdigest()
    with TemporaryDirectory(prefix='e670-auth-generated-') as folder:
        token=Path(folder).resolve()/'fit-only.json'
        stamp={'study':run.STUDY,'status':'approved-owner-local-fit-direction-only',
               'protocol_sha256':run.PROTOCOL,'stage_sha256':stage,
               'e668_ranker_stage_sha256':run.E668_RANKER,'fit_lock_sha256':run.E668_FIT_LOCK,
               'fit_role_receipt_sha256':'9'*64,'fit_worker_encoding_allowed':True,
               'optimizer_allowed':False,'tune_or_assessment_access_allowed':False}
        args=SimpleNamespace(protocol=directory/'PROSPECTIVE_E670.md',protocol_sha256=run.PROTOCOL,
                             stage_sha256=stage,fit_lock_sha256=run.E668_FIT_LOCK,
                             fit_role_receipt_sha256='9'*64,authorization=token)
        def put(data):
            serialized=json.dumps(data,sort_keys=True).encode('ascii')
            token.write_bytes(serialized)
            token.chmod(0o600)
            args.authorization_sha256=sha256(serialized).hexdigest()
        put(stamp)
        run.authorized(args)
        for lied in ('optimizer_allowed','tune_or_assessment_access_allowed'):
            put(stamp|{lied:True})
            reject(args,'explicit-exact-fit-only-owner-authorization')
        put(stamp)
        args.fit_lock_sha256='1'*64
        reject(args,'exact-preregistered-protocol-and-existing-fit-lock')
        args.fit_lock_sha256=run.E668_FIT_LOCK
        args.authorization_sha256='0'*64
        reject(args,'unchanged-durable-input-pin')
    return {'generated_authorization_cases':5,'fit_prospect_and_lock_pinned_before_any_role':True,
            'actual_owner_roles_or_model_assets_opened':0}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    print(json.dumps(main(a.directory),sort_keys=True,separators=(',',':')))
