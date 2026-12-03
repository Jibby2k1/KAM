"""Small owner-local binary/receipt helpers for ConditionalQA transfer."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import os
import re
import stat
import tempfile
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
E574 = '1a3b1ced400e72138a56033e08dbad8e7e4b6b132100eab4a6289a40f217a6a2'
E572 = 'c1931b64099a48917592f8afa0d21efbc07c64895060609f8faf94b8aad0f388'
E570 = '7362c59bfd2971bea30dbba6cd28832036fdf238612556f60ac29f5a2726e88d'
E566 = '49d90b6ca4173e614304070d6cc0e8d7c6315075ca1f13399f596e47d2e8aca8'
E5 = 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
TOKENIZER = 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
LONG = '38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4'
E495 = '831df44082a362ac3db7890ebc88ff66f6cdd9a9d0b8298c75827f40651b6146'
FIT = '5a31d150eb9266c57a3946071caf9644c1986c4a73bedfb4a817977cf380e2c0'
MATRICES = '6357f46238f992bc244acbdb59672267bd53ac4d48676be6a7ac0786e377fd78'
PIPE = '23e23e49957dd4a36d2b117828b9bd932bf321809705a49f789af9a086315b3e'
DEV, HELD = 'official-development', 'project-held-original-author-train'
SCOPES = {DEV: (49,45,E566), HELD: (401,374,E570)}
SOURCE_STUDY = 'kam-conditionalqa-blind-materialization-e572-v1'
GOLD = 'kam-conditionalqa-owner-gold-e572-v1'
RANK = 'kam-conditionalqa-frozen-transfer-rank-e580-v1'
GRADE = 'kam-conditionalqa-frozen-transfer-grade-e581-v1'
MIB = 1024**2
CAP = 390*MIB
MAX_ROWS = 500_000
MAX_WIDTH = 1200
MODEL = ('zero','ordinary','directional','swapped','directional_svd16')
ARMS = {DEV: ('zero','bm25'),HELD: (*MODEL,'bm25','hybrid_mash_0p95','hybrid_dev')}
WEIGHTS = (.05,.10,.20,.35,.50,.65,.80,.90,.95)
HEX = re.compile('[0-9a-f]{64}')


def require(ok, code):
    if not ok:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def is_pin(value):
    return isinstance(value,str) and HEX.fullmatch(value) is not None


def wire(obj):
    return (json.dumps(obj, ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')


def strict(raw):
    def no_duplicate(pairs):
        values = dict(pairs)
        require(len(values) == len(pairs),'duplicate_json_keys')
        return values
    def constant(_):
        raise ValueError('nonfinite_json')
    return json.loads(raw, object_pairs_hook=no_duplicate,parse_constant=constant)


def check(record, fields, code):
    require(type(record) is dict and all(k in record and type(record[k]) is type(v) and record[k] == v
                                        for k,v in fields.items()),code)


def read(path, pin, cap, *, private=False):
    path = Path(path)
    require(path.is_absolute() and path.resolve(strict=True)==path and (pin is None or is_pin(pin)),'canonical_pinned_input')
    with os.fdopen(os.open(path,os.O_RDONLY | os.O_NOFOLLOW),'rb') as src:
        info = os.fstat(src.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= cap,'bounded_input')
        require(not private or info.st_uid==os.getuid() and not info.st_mode&0o077,'owner_only_input')
        raw = src.read(cap+1)
    require(len(raw)==info.st_size and (pin is None or digest(raw)==pin),'exact_sha256_input')
    return raw


def record(path,pin,*,private=False,cap=MIB):
    return strict(read(path,pin,cap,private=private))


def npz(raw, names, *, cap=CAP):
    with zipfile.ZipFile(BytesIO(raw)) as packed:
        members = packed.infolist()
        require(len(members)==len(names) and {x.filename for x in members}=={n+'.npy' for n in names} and
                sum(x.file_size for x in members)<=cap,'bounded_exact_archive_members')
    with np.load(BytesIO(raw),allow_pickle=False) as table:
        return {n:table[n] for n in names}


def archive(**arrays):
    data = BytesIO()
    np.savez(data,**arrays)
    return data.getvalue()


def release(output, info_name, info, **files):
    output = Path(output)
    require(output.is_absolute() and output.parent.resolve(strict=True)==output.parent and not output.exists() and not output.is_symlink(),
            'fresh_canonical_output')
    parent = output.parent.stat()
    require(parent.st_uid == os.getuid() and not parent.st_mode & 0o077,'owner_only_output_parent')
    raw = wire(info)
    with tempfile.TemporaryDirectory(prefix='.e580-tmp-',dir=output.parent) as temp:
        staging = Path(temp)/'complete'
        staging.mkdir(mode=0o700)
        for name, data in {**files,info_name:raw}.items():
            with os.fdopen(os.open(staging/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        require(not output.exists() and not output.is_symlink(),'fresh_canonical_output')
        staging.rename(output)
    return digest(raw)


def stage(pin):
    raw = read(ROOT/'E580_E581_STAGE.sha256',pin,16384)
    listed = [row.split('  ',1) for row in raw.decode('ascii').splitlines()]
    expected = {'PROSPECTIVE_E580_E581.md','common_e580.py','score_e580.py','grade_e581.py','fixture_e580_e581.py',
                'GENERATED.safe.json','README.md'}
    require(len(listed)==len(expected) and {f for _,f in listed}==expected,'exact_stage_roster')
    for value,name in listed:
        read(ROOT/name,value,MIB)
    return {'stage_sha256':pin,'protocol_sha256':digest((ROOT/'PROSPECTIVE_E580_E581.md').read_bytes()),'e574_prospect_sha256':E574}
