"""Optional narrow OpenBookQA count-and-hash projection in existing local source custody."""
from argparse import ArgumentParser
import importlib
import json
from pathlib import Path, PurePosixPath
import sys

from source_audit_e270 import normalize_hash
from transport_e270 import checked, need, pack, write


E267_MANIFEST='65c1224278aa6244e2f498f220224ca99f6ea77524d220d02e9b9391b3731636'
E252_SOURCE='20d84c6fb006858a4b498a3696bba6ac4cb980dbdf489818dd5608d0bc2bc84b'
E264_PACKET='825b7a74ebb756f27cc76bc82fb4837c5c4d856da3df0db1ee3c616f198c4b35'


def main():
    p=ArgumentParser(description=__doc__)
    for name in ('e267-code-stage','openbookqa-archive','old-source-safe','old-packet-safe','packet-a','packet-b','output'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    need(a.output.parent.stat().st_mode & 0o077==0 and not a.output.exists(),'fresh private OpenBookQA digest projection required')
    manifest=checked(a.e267_code_stage/'E267_SOURCE_STAGE.sha256',E267_MANIFEST,65536)
    for line in manifest.decode().splitlines():
        digest,name=line.split('  ',1)
        need(len(PurePosixPath(name).parts)==1 and not name.startswith(('.', '/')),'unexpected previously registered file path')
        checked(a.e267_code_stage/name,digest,1<<20)
    sys.path.insert(0,str(a.e267_code_stage.resolve()))
    stage=importlib.import_module('prepare_e267')
    need(Path(stage.__file__).resolve().parent==a.e267_code_stage.resolve(),'wrong exact E267 source package')
    cfg=stage.safe_json(a.e267_code_stage/'SOURCE_LOCK_E267.json',stage.LOCK_SHA)
    code=stage.safe_json(a.e267_code_stage/'E252_LOCK.json',cfg['e252_lock_sha256'])
    core,_=stage.original_apis(cfg)
    source=stage.safe_json(a.old_source_safe,E252_SOURCE)
    receipt=stage.safe_json(a.old_packet_safe,E264_PACKET)
    need(source['gold_fact_core_inventory_unique_matching_passed'] is True and receipt['groups']==48,'prior source/clue receipts invalid')
    raw=stage.read_archives(a.openbookqa_archive,code,source)
    all_stems,assigned=set(),set()
    dev=None
    for role in ('development','held'):
        rows,facts=stage.aligned(raw[role+'_main'],raw[role+'_additional'],code['labels'],500,core.canon)
        all_stems.update(normalize_hash(row[1]) for row in rows)
        values={core.canon(fact) for fact in facts.values()}
        if role=='development':
            dev=values
        assigned.update(values)
    reviewed_packets=[checked(getattr(a,'packet_'+role),receipt['reviewers'][role]['packet_sha256'],512<<10) for role in ('a','b')]
    reviewed,_,_=stage.review_exclusions(reviewed_packets,dev,48,core.canon)
    record={'scheme':'nfkc-casefold-word-sequence-sha256-v1','scope':'E252 official dev/test plus all E264 reviewer clues',
            'e252_source_safe_sha256':E252_SOURCE,'e264_packet_receipt_sha256':E264_PACKET,
            'question_stem_sha256':sorted(all_stems),'fact_sha256':sorted({normalize_hash(x) for x in reviewed|assigned}),
            'no_native_answer_values_decoded':True}
    digest=write(a.output,pack(record))
    print(pack({'projection_sha256':digest,'scoped_unique_stems':len(record['question_stem_sha256']),
                'scoped_unique_facts':len(record['fact_sha256']),'native_answer_values_decoded':0}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E270-external-source-projection-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
