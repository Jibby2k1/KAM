"""Read E245's already-authorized author-train development roles only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic
from zipfile import ZipFile


HERE=Path(__file__).resolve().parent
ANCHOR=HERE.parent/'native_evidence_source_e238'
sys.path.insert(0,str(ANCHOR))
from native_census import checked,historical_query_hash,loaded_public_refs,write
from source_geometry import digest_key,require
from source_identity import article_identity,scan
from source_transport import file_digest

from visibility import materialize


def main(a):
    from tokenizers import Tokenizer, __version__

    begin=monotonic()
    lock=checked(HERE/'E245_LOCK.json',a.lock_sha256)
    old=checked(ANCHOR/'SOURCE_LOCK.json',lock['e238_source_lock_sha256'])
    require(file_digest(ANCHOR/'public-e238/E238_RESULT_SHA256SUMS')==lock['e238_result_manifest_sha256'],
            'Wrong locked publication inventory')
    negative=checked(a.reference/'mechanical-dev-safe.json',lock['e238_safe_sha256'])
    require(negative['status']=='mechanical-development-floor-stop' and negative['mechanical_development']['independent_provisional_development_components']==0
        and not negative['held_labels_decoded'],'Parent source disposition changed')
    roster=checked(a.reference/'whole-candidate-roles-private.json',lock['e238_role_commitment_sha256'])
    groups=roster['groups']
    require(roster['role_records_only'] is True and roster['native_source_text_or_answer_values'] is False and
        digest_key('E238/private-roles-v1',groups)==negative['role_graph']['source_groups_private_commitment'],
        'Private source-role coordinates did not match original study')
    dev={j for family in groups['development'] for j in family}
    held={j for family in groups['held'] for j in family}
    require(not dev&held and len(dev)==negative['role_graph']['articles']['development'],'E245 source role collision')
    require(file_digest(a.tokenizer)==lock['tokenizer_sha256'] and
        file_digest(a.tokenizer.with_name('tokenizer_config.json'))==lock['tokenizer_config_sha256'],
        'Wrong pinned tokenizer')
    authority=checked(a.identity,lock['e238_identity_sha256'])
    reservoir,replayed=scan(a.archive,old)
    require(authority==replayed and replayed['training_member_sha256']==lock['member_sha256'] and
            replayed['source_archive_sha256']==lock['archive_sha256'] and dev|held==set(reservoir),
        'Wrong original training member or article role commitment')
    blocked,prior=loaded_public_refs(a.prior_reference)
    tok=Tokenizer.from_file(str(a.tokenizer))
    dev_rows={}
    with ZipFile(a.archive) as archive, archive.open(lock['member']) as stream:
        for wire in stream:
            pid,source,queries=article_identity(wire)
            if pid not in dev:
                continue
            require(pid not in held,'A held body attempted to enter development')
            r=json.loads(wire)
            require(r['idx']==pid and r['source']==source and len(r['qas'])==queries,'Source training index mismatch')
            dev_rows[pid]=r
    require(set(dev_rows)==dev,'Some fixed development roles failed to resolve')
    by_case=Counter(); by_article=Counter(); by_origin=Counter(); side=Counter(); pwidth=Counter()
    candidates=[]
    salt=old['roster']['within_role_salt']
    for g in sorted(groups['development'],key=lambda value:digest_key(salt,{'group':value})):
        chosen=None
        for pid in sorted(g,key=lambda value:digest_key(salt,{'article':value})):
            row=dev_rows[pid]
            has_case=False
            for q in sorted(row['qas'],key=lambda v:digest_key(salt,{'article':pid,'query':v['idx']})):
                status,c=(('prior_exact_normalized_question_match',None) if historical_query_hash(q['query']) in blocked
                  else materialize(row,q,tok,lock))
                by_case[status]+=1
                has_case |= (c is not None)
                if c is not None and chosen is None:
                    chosen={'private_article_id':pid,'private_query_id':q['idx'],'publisher':row['source'],
                            'private_family_sha256':digest_key('E245/development-case',g),**c}
            by_article['mechanically_eligible_development_articles']+=int(has_case)
        if chosen is not None:
            candidates.append(chosen)
            by_origin[chosen['publisher'].casefold()]+=1
            side['left' if chosen['left_cue'] else 'right']+=1
            pwidth[str((chosen['physical_prompt_tokens']+63)//64*64)]+=1
    eligible=len(candidates)
    require(sum(by_case.values())==negative['mechanical_development']['all_development_queries'],
            'Existing development query count changed')
    passed=eligible>=lock['minimum_development_components']
    a.out.mkdir(mode=0o700)
    protected_pin=None
    n=min(eligible,lock['maximum_development_review_cases']) if passed else 0
    if passed:
        protected_pin=write(a.out/'dev-source-custodian-private.json',{
            'study':lock['study'],'development_only':True,'held_rows':0,'semantic_status':'unreviewed',
            'rows':candidates[:n]})
    receipt={'study':lock['study'],'status':'mechanically-eligible-awaiting-two-blind-reviews' if passed else 'mechanical-development-floor-stop',
         'e245_lock_sha256':a.lock_sha256,'e238_safe_receipt_sha256':lock['e238_safe_sha256'],
         'exact_archive_sha256':lock['archive_sha256'],'exact_train_member_sha256':lock['member_sha256'],
         'source_files_sha256':{p:file_digest(HERE/p) for p in ('PROSPECTIVE.md','visibility.py','diagnose.py')},
         'source_groups_private_commitment':negative['role_graph']['source_groups_private_commitment'],
         'source_roles_opened':['development'],'development_articles':len(dev),'development_components':len(groups['development']),
         'held_labels_or_full_text_opened_for_e245':False,'publisher_validation_or_test_opened':False,
         'original_native_carrier_and_entity_decoded_from_pinned_source':True,'historical_exact_query_refs':len(blocked),
         'historical_public_reference_hashes':prior,'answer_key_or_source_text_in_safe_receipt':False,
         'physical_mask_width_each':lock['mask_width'],
         'equal_symmetric_mention_adjacent_unique_key_loci_independently_checked':True,
         'physical_context_and_query_tokens_unchanged_across_masks':True,
         'all_candidate_and_literal_gold_tokens_protected':True,
         'provisional_noop_layout_is_identical':True,'maximum_generation_position_budget':lock['max_prompt_with_answer'],
         'development_query_outcomes':dict(by_case),'development_queries_exact':sum(by_case.values()),**by_article,
         'mechanically_eligible_independent_components':eligible,
         'mechanically_eligible_components_by_publisher':dict(by_origin),
         'eligible_support_sides':dict(side),'eligible_physical_width_ceiling_histogram':dict(pwidth),
         'minimum_double_semantically_certified_development_components':lock['minimum_development_components'],
         'prospective_held_floor_if_authorized':lock['minimum_held_components'],
         'review_capsule_development_cases':n,'private_custodian_review_sha256':protected_pin,
         'source_semantics_reviewed':False,'model_or_hidden_states_opened':False,
         'secondary_position_gap_mode':'generated geometry only, deployment backend parity pending',
         'tokenizers_version':__version__,'elapsed_wall_s':round(monotonic()-begin,3)}
    print(write(a.out/'mechanical-safe.json',receipt))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('archive','reference','identity','tokenizer','prior-reference','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--lock-sha256',required=True)
    main(p.parse_args())
