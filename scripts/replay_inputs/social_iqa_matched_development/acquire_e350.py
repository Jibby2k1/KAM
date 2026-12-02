"""Authenticate one original Social IQa archive and open only its dev prompt member."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import signal
import ssl

from source_boundary import AUTHOR, SourceStop, require, sealed_reader_bundle


HERE = Path(__file__).resolve().parent
HOST = 'storage.googleapis.com'
PATH = '/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip'
STUDY = 'kam-e350-social-iqa-author-validation-v1'
STAGE = '9091d2ed3aa19fbc540356e242f3952e69d1e9c1da33d2d2af4a0a889686c092'
AUTH = 'owner-approved-one-exact-original-social-iqa-archive-dev-prompts-only'


def enc(doc):
    return (json.dumps(doc,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')


def digest(raw):
    return sha256(raw).hexdigest()


def seal(path,data):
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return digest(data)


def lock():
    manifest = (HERE/'STAGE.sha256').read_bytes()
    require(digest(manifest) == STAGE,'immutable_social_iqa_stage_changed')
    for entry in manifest.decode('utf-8').splitlines():
        pin, filename = entry.split(maxsplit=1)
        p = HERE/filename
        require(p.is_file() and p.resolve().parent == HERE and digest(p.read_bytes()) == pin,
                'published_source_files_changed')
    doc = json.loads((HERE/'SOCIAL_IQA_SOURCE_LOCK.json').read_bytes())['selected']
    require(doc['object_url'] == 'https://' + HOST + PATH and doc['length'] == AUTHOR.length
            and doc['sha256'] == AUTHOR.sha256 and doc['published_dev_row_count'] == AUTHOR.validation_rows,
            'approved_publisher_object_or_release_pin_changed')
    return doc


def connect(host):
    return HTTPSConnection(host,443,timeout=15,context=ssl.create_default_context())


def get_exact(*,factory=connect):
    def fail(_signum,_frame):
        raise SourceStop('exact_publisher_transport_deadline_elapsed')
    require(signal.getitimer(signal.ITIMER_REAL) == (0.,0.),'registered_local_timeout_unavailable')
    previous = signal.signal(signal.SIGALRM,fail)
    signal.setitimer(signal.ITIMER_REAL,15.)
    try:
        with closing(factory(HOST)) as conn:
            conn.request('GET',PATH,headers={'Accept-Encoding':'identity','User-Agent':'KAM-SocialIQa-Validation/1.0',
                                             'Connection':'close'})
            with closing(conn.getresponse()) as resp:
                require(resp.status == 200 and not resp.headers.get_all('Location',[]) and
                        not resp.headers.get_all('Content-Range',[]) and
                        resp.headers.get_all('Content-Encoding',[]) in ([],['identity']) and
                        resp.headers.get_all('Content-Length',[]) in ([],[str(AUTHOR.length)]),
                        'unregistered_publisher_wire_status_length_or_encoding')
                raw = resp.read(AUTHOR.length+1)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
        signal.signal(signal.SIGALRM,previous)
    require(len(raw) == AUTHOR.length and digest(raw) == AUTHOR.sha256,'published_opaque_archive_pin_mismatch')
    return raw


def acquire(out,*,factory=connect):
    cfg = lock()
    out.mkdir(mode=0o700)
    try:
        raw = get_exact(factory=factory)
        rows, groups, safe = sealed_reader_bundle(raw)
        safe.update({'study':STUDY,'status':'official_validation_prompt_source_qualified',
                     'source_stage_sha256':STAGE,'author_release_revision':cfg['metadata_revision'],
                     'author_release_version':cfg['release_version'],
                     'opaque_archive_bytes':len(raw),'dataset_official_test_opened':False,
                     'archive_requests':1,'redirects_followed':0,'raw_fields_printed_or_shared':False})
        safe['owner_opaque_archive_bundled_sha256'] = seal(out/'original-bundle.owner.zip',raw)
        cooked = [{'ordinal':r.ordinal,'context':r.context,'question':r.question,'options':list(r.options)} for r in rows]
        safe['owner_prompt_only_sha256'] = seal(out/'validation-prompts.owner.json',enc(cooked))
        safe['owner_groups_sha256'] = seal(out/'validation-context-groups.owner.json',enc(list(groups)))
    except (SourceStop,ValueError,OSError,HTTPException) as failure:
        safe = {'study':STUDY,'status':'official_validation_prompt_source_stopped','source_stage_sha256':STAGE,
                'reason':str(failure) if isinstance(failure,SourceStop) else 'transport_or_owner_file_unavailable',
                'validation_key_members_decompressed':0,'training_members_decompressed':0,
                'dataset_official_test_opened':False,'raw_fields_printed_or_shared':False}
    return seal(out/'source.safe.json',enc(safe)),safe['status']


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--authorization',required=True)
    args=p.parse_args()
    if args.authorization != AUTH:
        raise SystemExit('This operation requires approval for the exact original Social IQa archive in owner-only custody.')
    pin,status=acquire(args.output)
    print(pin)
    raise SystemExit(0 if status=='official_validation_prompt_source_qualified' else 2)
