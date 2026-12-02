"""Check E299 transport and count relationships using only the published safe JSON."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

SAFE='7dabc17d59e6f1be8ee2bc50e32abff3f4e093f47531795e44bab602c54a62a6'
BODY='eec1f88d15243d29cbd52ce210106d025fffa2415f070b50d67d192cd5ab176e'


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def check(raw):
    require(sha256(raw).hexdigest()==SAFE,'fixed safe native outcome bytes changed')
    status=json.loads(raw)
    require(status['status']=='official_action_source_census_complete' and status['failure'] is None and
            status['two_exact_GET_bodies_match'] is True and status['network_GETs']==len(status['transport_receipts'])==2 and
            all(t['request_number']==i and t['body_bytes']==2340748 and t['sha256']==BODY and t['status']==200
                and t['head_identity_checks']['strong_validator_and_last_modified_equal'] is True
                for i,t in enumerate(status['transport_receipts'],1)) and status['received_bytes']==2*2340748,
            'official double transport receipt failed arithmetic or identity')
    for key in ('raw_or_decoded_native_payloads_written','distribution_bytes_opened','source_packages_executed',
                'typed_cutoff_pairs','test_or_model_runs','cluster_transfers'):
        require(status[key]==0,'out-of-scope disk, cluster, model or pair activity reported')
    p=status['native_projection']
    require(p['compression']=='gzip' and p['serialized_r_table_kind']=='data.frame' and
            p['native_columns_count']==6 and p['r_xdr_format_version']==3 and p['decoded_rds_bytes']==20860053 and
            p['user_column_present_and_skipped_without_decoding'] is True and
            p['unapproved_column_values_decoded']==p['source_cell_bytes_or_rows_materialized_to_disk']==0 and
            p['retained_current_or_archive_roster_reconciled'] is p['publisher_timezone_certified_for_civil_fields'] is False and
            p['qualified_cutoff_pairs']==0,'parser scope and retention status failed')
    rows=p['rows']
    ac=p['action_counts']
    pub=ac['publish']
    typed=p['publish_identity_counts']['direct_typed_identity_rows']
    rawkeys=p['distinct_raw_typed_publish_package_versions']
    repeated=p['typed_publish_rows_repeating_exact_usable_observation']
    despite_different_obs=p['typed_raw_versions_with_multiple_distinct_usable_clock_observations']
    require(sum(ac.values())==rows==sum(p['native_clock_states_all_rows'].values()) and
            p['native_clock_states_publish_rows']=={'civil_no_offset':pub} and
            p['native_clock_states_direct_typed_publish']=={'civil_no_offset':typed} and
            pub-typed==p['publish_identity_counts']['invalid_package_or_version_rows']==
                       p['publish_identity_counts']['invalid_version_rows'] and
            p['typed_raw_versions_all_clocks_missing_or_invalid']==0 and
            rawkeys==p['typed_raw_versions_with_any_usable_observed_clock']==
                     p['typed_raw_versions_with_one_distinct_usable_observation']+despite_different_obs and
            typed-rawkeys-repeated>=despite_different_obs,'action, identity or unique-clock counts fail conservation')
    cuts={}
    for name,buckets in p['eligible_event_clock_bounds_by_cutoff'].items():
        require(sum(buckets.values())==typed and p['event_clock_bounds_by_native_clock_type'][name]=={'civil_no_offset':buckets},
                'cutoff counts do not partition typed civil events')
        cuts[name]=buckets.get('intersects_uncertain_boundary',0)
    require(cuts=={'2025-01-01':5,'2025-07-01':34,'2026-01-01':0},'predeclared boundaries differ')
    for window,counts in p['publish_inside_2025_windows'].items():
        require(sum(counts['row_counts'].values())==typed and
                counts['typed_packages_with_any_definite_inside_row']<=counts['row_counts']['definitely_inside'],
                'fixed interval bounds or package counts fail conservation')
    require(p['typed_packages_with_three_or_more_numeric_versions']<=
            p['typed_packages_with_two_or_more_numeric_versions']<=p['distinct_typed_publish_packages']<=rawkeys and
            p['earliest_possible_civil_utc_offset_hours']==-12 and p['latest_possible_civil_utc_offset_hours']==14,
            'distinct keys or assumed UTC-offset bounds changed')
    return {'status':'verified_using_only_count_and_transport_receipts','safe_aggregate_sha256':SAFE,
            'publisher_body_sha256':BODY,'publication_rows':pub,'typed_publication_rows':typed,
            'cutoff_ambiguity_counts':cuts,'source_rows_or_bodies_opened_by_verifier':0}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--aggregate',type=Path,required=True)
    a=p.parse_args()
    receipt=check(a.aggregate.read_bytes())
    print(json.dumps(receipt,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
