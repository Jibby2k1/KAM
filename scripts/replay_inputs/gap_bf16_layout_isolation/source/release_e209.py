"""Authentication and held release shared by label-free reader and custody tools."""
from math import isfinite

from common import HERE, HEX, checked, digest, key, plan, read, require
from grade import SEEDS, UNT


def design():
    cfg=plan()
    lock=read(HERE/'SCORE_LOCK_E209.json')
    q=checked(HERE/'independent-selection-receipt.json',lock['source_readback_sha256'])
    proposal=read(HERE/'SOURCE_LOCK_E209.json')['planned_reader_inference']
    require(q['source_receipt_sha256']==lock['source_qualification_sha256']
            and [q['role_counts'][role]['rows'] for role in ('calibration','held')]==[96,384]
            and lock['source_role_rows']=={'calibration':96,'held':384}
            and proposal['bootstrap_draws']==lock['bootstrap']['draws'] and proposal['bootstrap_seed']==lock['bootstrap']['seed']
            and proposal['strict_minimum_kam_minus_dot']==lock['strict_replication_minimum']
            and proposal['paired_equivalence_tolerance']==lock['practical_equality_margin'],
            'source qualification or frozen prospective analysis differs')
    raw=checked(HERE/'checkpoints.json',cfg['model']['checkpoint_roster_sha256'])
    require(digest(HERE/'selection.json')==cfg['model']['selection_sha256']==raw['selection_sha256']
            and set(raw['models'])=={key(a) for a in cfg['checkpoints']},'registered checkpoints changed')
    return cfg,lock,raw['models']


def pins():
    return {file.removesuffix('.json').removesuffix('.md')+'_sha256':digest(HERE/file)
            for file in ('SCORE_PROTOCOL_E209.md','SCORE_LOCK_E209.json','ANALYSIS_PROPOSAL_E209.md')}


def gate(offset_file,offset_pin,decision_file,decision_pin,lock):
    require(all(x is not None for x in (offset_file,offset_pin,decision_file,decision_pin)),
            'held is sealed until both calibration commitments are supplied')
    offsets=offset_record(offset_file,offset_pin,lock)
    data=checked(decision_file,decision_pin)
    require(data['study']==lock['study'] and data['role']=='calibration'
            and data['frozen_protocol_pins']==pins() and data['offsets_sha256']==offset_pin
            and data['score_seal_sha256']==offsets['calibration_score_seal_sha256']
            and data['source_receipt_sha256']==offsets['calibration_source_receipt_sha256']
            and data['rows']==lock['source_role_rows']['calibration']
            and data['untouched_full_pooled']>=lock['untouched_competence_min_pooled']
            and data['untouched_full_pooled']>data['nearest_reference']
            and data['untouched_pooled_minus_nearest']>lock['untouched_min_margin_over_nearest']
            and data['competence_passed'] is True and data['aggregate_only'] is True,
            'exact frozen calibration competence gate does not authorize held')
    return offsets,data


def offset_record(path,pin,lock):
    obj=checked(path,pin)
    expected={key(r) for r in plan()['checkpoints']}
    require(obj['study']==lock['study'] and obj['role']=='calibration'
            and obj['labels_opened'] is False and obj['method']=='mean raw two-order common center'
            and obj['frozen_protocol_pins']==pins() and obj['rows']==lock['source_role_rows']['calibration']
            and set(obj['offsets'])==expected and all(isfinite(x) for x in obj['offsets'].values())
            and all(HEX.fullmatch(obj[x]) for x in ('calibration_score_seal_sha256','calibration_source_receipt_sha256',
                                                    'calibration_blind_roster_sha256')),
            'calibration offsets are incomplete or out of custody')
    return obj


def verify_receipt(path,pin,role,cfg,lock):
    src=checked(path,pin)
    n=lock['source_role_rows'][role]
    control=(src['offsets_sha256'],src['calibration_decision_sha256'])
    control_ok=all(isinstance(x,str) and HEX.fullmatch(x) for x in control) if role=='held' else control==(None,None)
    require(src['study']==lock['study'] and src['role']==role and src['rows']==n and src['presentations']==2*n
            and src['frozen_protocol_pins']==pins() and src['source_qualification_sha256']==lock['source_qualification_sha256']
            and src['source_selection_readback_sha256']==lock['source_readback_sha256']
            and src['label_ids']==[362,426]
            and all(HEX.fullmatch(src[x]) for x in ('reader_wire_sha256','blind_roster_sha256',
                                                    'qualified_blind_source_sha256','qualified_scorer_sha256'))
            and sum(src['width_buckets'].values())==2*n
            and set(src['width_buckets'])<=set(map(str,cfg['bucket_ceilings']))
            and all(type(x) is int and x>0 for x in src['width_buckets'].values())
            and src['scorer_labels_opened'] is False
            and control_ok,
            'role score receipt is incomplete or differs from qualification')
    return src


def release_args(a,lock,src=None):
    items=(a.offset_file,a.offset_pin,a.dev_decision,a.dev_pin)
    if a.role=='held':
        gate(*items,lock)
        if src is not None:
            require(src['offsets_sha256']==a.offset_pin and src['calibration_decision_sha256']==a.dev_pin,
                    'held role receipt traces to a different authorized release')
    else:
        require(all(x is None for x in items),'calibration inputs cannot depend on a held release')


def add_release(parser):
    from pathlib import Path
    parser.add_argument('--offset-file',type=Path)
    parser.add_argument('--offset-pin')
    parser.add_argument('--dev-decision',type=Path)
    parser.add_argument('--dev-pin')
