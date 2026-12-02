"""Standard-library checks of the released E448 aggregate commitments and count arithmetic."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def get(path):
    return json.loads(path.read_bytes())


def verify():
    parent=ROOT.parent/'mashqa_full_source_e448'/'owner-phase-a-v1'/'aggregate.safe.json'
    stem=ROOT/'owner-audit-v2'
    source_path=stem/'source-before-annotation.safe.json'
    source=get(source_path)
    result=get(stem/'capacity.safe.json')
    envelope=get(parent)
    assert sha256(parent.read_bytes()).hexdigest()==source['parent_e448_stop_sha256']==result['parent_e448_stop_sha256']
    assert sha256(source_path.read_bytes()).hexdigest()==result['source_before_annotation_sha256']
    assert sha256((ROOT/'PROSPECTIVE_FILE_ROLES.md').read_bytes()).hexdigest()==source['protocol_sha256']==result['protocol_sha256']
    assert envelope['scientific_gate']=='stopped-paper-role-count-mismatch'
    assert envelope['truth_values_decoded']==source['truth_values_decoded']==0
    assert list(envelope['roles'][r]['questions'] for r in ('train','development','test'))==[27728,3587,3493]
    assert list(envelope['roles'][r]['paper_questions'] for r in ('train','development','test'))==[27728,3493,3587]
    sizes=source['graph']['component_role_counts']
    assert sum(sizes.values())==source['graph']['all_components']==5312
    assert sizes['test']==480
    assert result['annotation_alignment_and_scope_exact'] is True
    assert result['paper_split_performance_claim_admitted'] is False
    assert result['canonical_original_article_identity_attested'] is False
    for r in ('train','development','test'):
        shape=envelope['roles'][r]
        role=source['source_roles'][r]
        assert role['source_rows']==role['source_url_present']==role['source_url_valid_webmd']==role['exact_unique_normalized_valid_qa_urls']==shape['questions']
        assert role['source_contexts']==shape['contexts']
        assert sum(role[k] for k in ('entry_with_one_normalized_valid_url','entry_with_multiple_normalized_valid_urls','entry_with_no_normalized_valid_url'))==shape['contexts']
        grades=result['author_native_annotation_statuses'][r]
        assert sum(grades['label_statuses'].values())==shape['questions']
        assert grades['label_statuses']['mapped_answer']==grades['native_literal_mapping_statuses']['literal_join']
    test=result['strict_pair_stages_by_literal_role']['test']
    held=result['held_strict_clean_components']
    assert held==test['eligible_components_before_role_reservations']-test['eligible_components_touching_another_role']==411
    unions={int(k.removeprefix('union_')):v for k,v in result['held_support_union_profile'].items() if k.startswith('union_') and k.removeprefix('union_').isdigit()}
    assert sum(unions.values())==held
    for k in (3,5):
        assert sum(v for size,v in unions.items() if size<=k)==result['held_support_union_profile'][f'union_fits_at_{k}']
    assert result['capacity_passed'] is True and held>=result['capacity_floor']==80
    assert result['model_scores']==source['model_scores']==0 and result['actual_native_examples_or_ids_exported']==0
    print('E448 safe commitments and aggregate geometry: pass')


if __name__=='__main__':
    verify()
