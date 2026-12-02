"""Owner-only Social IQa key join after every frozen checkpoint seal matches."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from acquire_e350 import digest, enc, lock, seal
from common_e350 import DESIGN, ROWS, SOURCE, STUDY
from seal_e350 import STAT, options, qualify
from source_boundary import AUTHOR, KEY, KEY_SIZE_DECLARATION_CAP, SourceStop, directory, key_commitment, require, sealed_reader_bundle


AUTH='owner-Social-IQa-validation-key-only-after-all-seven-models-seal'


def binary_labels(raw,rows):
    values=raw.splitlines()
    require(type(raw) is bytes and 0<len(raw)<=KEY_SIZE_DECLARATION_CAP and len(values)==rows and
            all(x in (b'1',b'2',b'3') for x in values),'published_Social_IQa_key_has_wrong_rows_or_classes')
    return [int(v)-1 for v in values]


def open_key(raw,expected,release=AUTHOR):
    require(type(raw) is bytes and len(raw)==release.length and digest(raw)==release.sha256,
            'owner_archive_changed_before_key')
    try:
        with ZipFile(BytesIO(raw)) as zipped:
            _, info=directory(zipped)
            require(info.filename==KEY and key_commitment(info,release)==expected,'sealed_author_key_catalog_changed')
            with zipped.open(info,mode='r') as keys:
                labels=keys.read(KEY_SIZE_DECLARATION_CAP+1)
            require(len(labels)==info.file_size,'registered_key_member_byte_count_changed')
    except BadZipFile:
        raise SourceStop('exact_authored_key_archive_or_CRC_changed') from None
    return binary_labels(labels,release.validation_rows),digest(labels)


def score(args,*,decoder=open_key):
    pinned=lock()
    audit,results,chars,toks,confirmed=qualify(args)
    remote,seal_pin=audit.read_doc(args.qualification,64000,args.qualification_sha256)
    require(remote==confirmed and digest(enc(confirmed))==seal_pin and remote['validation_key_accessed'] is False and
            remote['fully_matched_readers']==7,'identical_HiPerGator_and_owner_seven_reader_proof_required')
    source,_=audit.read_doc(args.source/'source.safe.json',16000,SOURCE)
    require(source['status']=='official_validation_prompt_source_qualified' and source['validation_rows']==ROWS and
            source['validation_key_members_decompressed']==source['training_members_decompressed']==0 and
            source['dataset_official_test_opened'] is False and pinned['length']==AUTHOR.length,
            'original_prompt_source_or_key_custody_changed')
    raw=audit.read_owner(args.source/'original-bundle.owner.zip',AUTHOR.length,AUTHOR.sha256)
    prompts,groups,authority=sealed_reader_bundle(raw)
    require(all(source[k]==v for k,v in authority.items()) and len(prompts)==len(groups)==ROWS,
            'author_native_validation_source_order_changed')
    group_doc,_=audit.read_doc(args.source/'validation-context-groups.owner.json',64000,source['owner_groups_sha256'])
    require(group_doc==list(groups) and len(set(groups))==source['context_groups'],
            'precommitted_label_blind_group_assignments_changed')
    original_lengths=[[len(x) for x in row.options] for row in prompts]
    require(chars==original_lengths,'blind_scoring_lengths_differ_from_exact_author_options')

    labels,key_hash=decoder(raw,source['scorer_key_catalog_commitment_sha256'])
    from metrics_e350 import aggregate
    metrics=aggregate(results,labels,list(groups),chars,toks)
    summary={'study':STUDY,'protocol_sha256':DESIGN,'grouped_statistics_clarification_sha256':STAT,
             'status':'complete_owner_author_validation_Social_IQa_benchmark',
             'source':source,'all_seven_reader_seals_sha256':seal_pin,'reader_receipts':confirmed,
             'validation_keys_read_owner_only':len(labels),'exact_author_key_content_sha256':key_hash,
             'training_members_decompressed':0,'official_test_opened':False,
             'raw_rows_labels_or_logits_exported':False,'metrics':metrics}
    return seal(args.output,enc(summary))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    options(p)
    for name in ('source','qualification','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--qualification-sha256',required=True)
    p.add_argument('--authorization',required=True)
    a=p.parse_args()
    try:
        require(a.authorization==AUTH,'only_separately_admitted_validation_key_can_be_opened')
        print(score(a))
    except (SourceStop,ValueError,OSError,TypeError,KeyError,RuntimeError):
        raise SystemExit('Social IQa scoring stopped at a sealed owner boundary.') from None
