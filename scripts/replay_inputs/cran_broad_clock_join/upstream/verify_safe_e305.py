"""Count-only verification for E305 authority, membership and cross-route controls."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HEAD='6f0ea3bfb1a9d8febc3f6ec0451d5f48c6783719cc3e03e13104a4502b7cd574'
RESULT='f055855fbdf9f1f586321b2d5eb803403eb15e5badf394d125ebd228e3663ba7'


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(path,wanted):
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==wanted,'immutable safe receipt identity disagrees')
    return json.loads(raw)


def verify(h,j):
    need(h['status']=='aggregate_header_scope_qualified' and len(h['requests'])==4 and
         h['body_requests']==h['body_bytes']==h['action_body_reads']==0 and
         j['head_receipt_sha256']==HEAD and h['protocol_sha256']==j['protocol_sha256'] and
         h['study']==j['study'],'two exact HEADs per bulk role are required')
    t=j['all_bulk_transport_receipts']
    need(len(t)==j['bulk_body_requests']==4 and
         all(x['status']==200 and x['method']=='GET' and x['exact_url'] is True for x in t),
         'bulk body scope did not conserve request count')
    for k,pin in h['pins'].items():
        heads=[x for x in h['requests'] if x['object_role']==k]
        gets=[x for x in t if x['object_role']==k]
        need(len(heads)==len(gets)==2 and all(x['projection']==pin for x in heads) and
             all(x['projection']==pin and x['body_bytes']==pin['length'] for x in gets) and
             gets[0]['sha256']==gets[1]['sha256'],'paired official representation not exact')
    need(sum(x['body_bytes'] for x in t)==j['bulk_body_bytes']==12196456,
         'bulk metadata byte conservation failed')
    xdr=j['bulk_inert_projection']
    attrs=j['native_typed_catalog_attributes']
    selection=j['membership_selection_aggregate']
    need(xdr['current']['frames']==1 and xdr['current']['raw_filename_rows']==attrs['active_packages_with_valid_current_row']==25898 and
         xdr['archive']['frames']==attrs['complete_typed_archive_groups']+attrs['archive_incomplete_or_invalid_typed_groups']==28664 and
         xdr['archive']['raw_filename_rows']==184421,'metadata filename shape or frame denominations changed')
    need(all(s['disallowed_column_values_decoded']==s['filesystem_timestamp_values_decoded_as_clock']==0 for s in xdr.values()) and
         sum(selection['eligibility_attrition'].values())==25898 and
         sum(selection['eligible_family_groups'].values())==564 and
         selection['eligible_family_groups']['development']>=32 and selection['eligible_family_groups']['held']>=32 and
         selection['preclock_selected_family_counts']=={'development':32,'held':32} and selection['whole_family_groups_reserved']==23 and
         j['registered_prior_packages_all_reserved']==27 and j['lower_family_floor_each_role']==32,
         'selection flow or prior name-group exclusion disagrees')
    past=j['earlier_frozen_direct_controls']
    fresh=j['fresh_direct_validation']
    need(past=={'archive_matches':8,'both_match':8,'cases':8,'current_matches':8} and
         fresh['requests']==16 and fresh['body_bytes']==30668 and fresh['transport_stop'] is None and
         all(x['archive_matches']==x['current_matches']==x['both_match']==2 for x in fresh['by_role'].values()),
         'bulk membership is missing independent direct agreement')
    need(j['official_publish_action_body_reads']==j['distribution_bytes']==j['model_runs']==
         j['cluster_transfers']==j['trained_or_held_eval_cases_qualified']==j['raw_or_identifying_rows_written']==0 and
         j['filesystem_or_mirror_time_used_as_publication'] is False and j['last_stage']=='complete' and
         j['status']=='aggregate_membership_roster_qualified','membership qualification scope expanded or failed')
    return {'status':'verified_safe_aggregate_membership_only','header_receipt_sha256':HEAD,
            'membership_result_sha256':RESULT,'qualified_name_groups_by_role':[32,32],
            'independent_direct_pair_checks':12,'total_metadata_requests_including_live_validation':24,
            'total_observed_metadata_body_bytes':j['bulk_body_bytes']+fresh['body_bytes'],
            'opened_native_bodies_or_identities_by_verifier':0}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--outcome',type=Path,required=True)
    a=p.parse_args()
    result=verify(read(a.head,HEAD),read(a.outcome,RESULT))
    print(json.dumps(result,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
