"""Capture precisely the two preregistered author GAP Git blobs."""
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parent
META=ROOT/'publisher-meta-private'
SOURCE=ROOT/'author-source-private'
RCP=ROOT/'receipts'
PLAN=json.loads((ROOT/'gap-design.json').read_bytes())


def need(condition,reason):
    if not condition: raise ValueError(reason)


def read(path): return json.loads(path.read_bytes())


def digest(path): return sha256(path.read_bytes()).hexdigest()


def blob_id(data): return sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def save(path,record):
    data=(json.dumps(record,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()
    with path.open('xb') as handle: handle.write(data)
    return sha256(data).hexdigest()


def check_plan():
    stage=read(RCP/'pre-source-lock.json')
    for name,h in stage['source_sha256'].items():
        need(digest(ROOT/name)==h,'pre-source commitment changed')
    b=read(META/'branch.json'); t=read(META/'tree.json')
    need(b['commit']['sha']==PLAN['publisher_commit'] and b['commit']['commit']['tree']['sha']==t['sha']==PLAN['git_tree'], 'publisher revision differs')
    need(digest(META/'README.md')==PLAN['publisher_readme_sha256'] and digest(META/'LICENSE')==PLAN['publisher_licence_sha256'], 'publisher terms differ')
    inventory={s['path']:s for s in t['tree']}
    for role in PLAN['roles'].values():
        official=inventory[role['file']]
        need(official['type']=='blob' and official['size']==role['bytes'] and official['sha']==role['git_blob_sha1'], 'registered Git blob differs')
    return stage


def acquire():
    plan=check_plan()
    need(not SOURCE.exists() and not (RCP/'native-capture.json').exists(),'source acquisition destination exists')
    SOURCE.mkdir(mode=0o700)
    total=sum((META/k).stat().st_size for k in ('branch.json','tree.json','README.md','LICENSE'))
    metadata=total
    objects={}
    for name,item in PLAN['roles'].items():
        url=f"https://raw.githubusercontent.com/{PLAN['repository']}/{PLAN['publisher_commit']}/{item['file']}"
        req=Request(url,headers={'User-Agent':'KAM public dataset qualification','Accept-Encoding':'identity'})
        allowance=PLAN['cumulative_publisher_body_cap_bytes']-total
        need(item['bytes']+1<=allowance,'publisher body cap insufficient')
        with urlopen(req,timeout=20) as handle:
            need(handle.status==200 and handle.geturl()==url and handle.headers.get('Content-Encoding','identity')=='identity','publisher transport differs')
            data=handle.read(item['bytes']+1)
        total+=len(data)
        need(len(data)==item['bytes'] and blob_id(data)==item['git_blob_sha1'],'exact author TSV blob differs')
        target=SOURCE/item['file']
        with target.open('xb') as dest: dest.write(data)
        objects[name]={'url':url,'file':item['file'],'bytes':len(data),'sha256':digest(target),'git_blob_sha1':blob_id(data)}
    h=save(RCP/'native-capture.json',{'scope':'exact original author validation and test only','metadata_bytes':metadata,
        'publisher_total_body_bytes':total,'objects':objects,'pre_source_lock_sha256':digest(RCP/'pre-source-lock.json'),
        'native_contents_printed':False,'license_sha256':PLAN['publisher_licence_sha256']})
    print('Official GAP blobs captured',h,total)


if __name__=='__main__': acquire()
