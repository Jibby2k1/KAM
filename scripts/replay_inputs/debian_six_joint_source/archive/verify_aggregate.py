"""Check the sealed joint source decision and acquisition arithmetic without any catalog rows."""
import json

from acquire import PLAN_PIN, file_digest
from lock import ROOT, pinned


def verify():
    plan=pinned(ROOT/'plan.json',PLAN_PIN)
    receipt=json.loads((ROOT/'aggregate-receipt.json').read_bytes())
    assert receipt['plan_sha256']==PLAN_PIN
    assert receipt['audit_code_sha256']==file_digest(ROOT/'qualify.py')
    assert receipt['acquisition_code_sha256']==file_digest(ROOT/'acquire.py')
    assert receipt['transfer_ledger_sha256']==file_digest(ROOT/'transfer-ledger.json')
    ledger=pinned(ROOT/'transfer-ledger.json',receipt['transfer_ledger_sha256'])
    blocks=receipt['fixed_blocks_in_capture_order']
    assert blocks==['O01','O05','O07','P1','P2','R2']==plan['fixed_blocks_in_capture_order']
    assert receipt['sid_effective_import_count']==receipt['sid_distinct_signed_publication_date_count']==12
    used=set()
    for block in blocks:
        values=set(plan['alternate_provenance_identities_by_block'][block])
        assert len(values)==3 and not used&values
        used.update(values)
    assert receipt['alternate_control_envelope_and_index_ids_disjoint_cross_block']
    assert receipt['evaluation_examples_model_inputs_or_oracles_constructed']==0
    assert receipt['authoritative_exact_version_parse']['visible_synopsis_or_description_fields_read_into_records']==0
    all_pins=plan['source_index_objects_by_sha256']
    authorized={digest:pin['bytes'] for digest,pin in all_pins.items() if pin['location']=='authorized_new'}
    assert len(authorized)==receipt['verified_new_catalog_index_objects']==16
    assert len(all_pins)==receipt['verified_catalog_index_objects']==36
    assert sum(authorized.values())==receipt['new_verified_compressed_index_bytes']==174_979_840
    assert set(ledger['actual_request_ledger'])==set(authorized)==set(ledger['verified_new_index_objects'])
    counted=0
    for digest,size in authorized.items():
        a,b=ledger['actual_request_ledger'][digest]
        assert (a['method'],a['body_bytes'],a['exit_code'])==('HEAD',0,0)
        assert (b['method'],b['body_bytes'],b['exit_code'],b['status'])==('GET',size,0,200)
        assert ledger['verified_new_index_objects'][digest]=={'bytes':size,'exact_signed_checksum':True}
        counted+=a['header_bytes']+b['header_bytes']+size
    assert counted==ledger['actual_response_header_and_body_bytes']==receipt['actual_new_http_response_header_body_bytes']
    assert counted<=receipt['hard_actual_new_http_response_header_body_cap_bytes']==178_000_000
    geometry=receipt['per_block_source_candidate_counts']
    for block in blocks:
        c=geometry[block]
        assert c['stable_distinct_exact_control_with_same_source_family']<=c['changed_sid_keys_with_stable_exact_control']<=c['genuinely_changed_typed_sid_keys']
        assert c['local_exact_role_ceiling_before_auxiliary_assignment']==min(c['allowable_target_families'],c['allowable_sham_families']//2)
    outcome=receipt['qualification']
    registered=plan['decision']
    role=registered['required_role_pairs_each_block']
    aux=registered['required_unique_background_families_each_block']
    assert outcome['required_slot_count']==len(blocks)*(2*role+aux)
    hall=outcome['hall_certificate']
    assert hall['slot_subsets_checked']==(1<<len(receipt['slot_order']))-1==262143
    bound=outcome['exact_maximum_common_role_cases_each_block_at_fixed_background']
    capacity=hall['binding_family_union_size']
    binding_aux=hall['binding_auxiliary_demand']
    binding_roles=hall['binding_role_slot_count']
    if bound is None:
        assert hall['pure_auxiliary_hall_obstruction'] and binding_roles==0 and capacity<binding_aux
    else:
        assert bound==(capacity-binding_aux)//binding_roles
        realized=outcome['exact_balanced_witness']
        assert list(realized['role_pairs_by_block'].values())==[bound]*len(blocks)
        assert list(realized['stable_auxiliary_families_by_block'].values())==[aux]*len(blocks)
        assert realized['independent_max_flow_membership_uniqueness_and_slot_demands_verified']
        assert realized['aggregate_role_pair_witness_count']==bound*len(blocks)
        assert realized['distinct_global_role_and_auxiliary_family_count']==len(blocks)*(2*bound+aux)
        assert all(bound<=x['local_exact_role_ceiling_before_auxiliary_assignment'] for x in geometry.values())
        upper=outcome['aggregate_ceiling_diagnostics']
        assert upper['global_aggregate_role_case_upper_bound_under_fixed_banks']>=realized['aggregate_role_pair_witness_count']
    complete=outcome['required_slot_count']==outcome['independent_max_flow_at_required_role_and_auxiliary_demands']
    assert complete==(bound is not None and bound>=role)==outcome['prespecified_source_gate_passed']
    if complete:
        assert outcome['gate_size_witness']['aggregate_role_pair_witness_count']==258
    else:
        missing=outcome['deficiency_witness_at_registered_demands']
        slots=missing['slot_subset']
        assert sum(aux if job=='auxiliary' else role for _,job in slots)-missing['eligible_family_union']==missing['unavoidable_unfilled_slots']
        assert missing['unavoidable_unfilled_slots']==outcome['required_slot_count']-outcome['independent_max_flow_at_required_role_and_auxiliary_demands']
    print('Locked six-block decision arithmetic, public metadata scope and transport receipt verified.')


if __name__=='__main__':
    verify()
