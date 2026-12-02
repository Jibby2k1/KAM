"""Check E302 membership, timeline and registered source-stop arithmetic from two safe receipts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

MEMBER='b2f47a24e67df6f66747cf8f14bc70cb4a27e06cbfca9380dae2d7dadfd32071'
JOIN='402172f0d20f3fd32184213ca5832f6bbd469877171ab42c26bd241db19cc850'
ACTION='eec1f88d15243d29cbd52ce210106d025fffa2415f070b50d67d192cd5ab176e'


def expect(condition,proof):
    if not condition:
        raise ValueError(proof)


def read(path,wanted):
    raw=path.read_bytes()
    expect(sha256(raw).hexdigest()==wanted,'immutable aggregate digest changed')
    return json.loads(raw)


def verify(m,j):
    expect(m['status']=='retained_membership_qualified' and m['transport_stop'] is None and
           j['failure'] is None and j['source_membership_receipt_sha256']==MEMBER and
           j['protocol_sha256']==m['prospective_protocol_sha256'] and
           j['E299_action_aggregate_sha256']==m['native_action_anchor_aggregate_sha256'],
           'frozen membership or joined source custody differs')
    expect(m['candidate_fixed_roster_packages']==15 and m['reserved_previous_roster_packages']==12 and
           m['network_metadata_gets']==60 and
           m['get_gate_census']=={'archive_listing_HTTP200':30,'archive_listing_double_agreement':15,
                                  'description_HTTP200':30,'description_double_agreement':15} and
           m['metadata_response_bytes']<=8*(1<<20) and m['action_log_body_reads']==0,
           'membership transport counters do not conserve the prospective source lock')
    expect(j['source_rows_or_bodies_written']==j['user_values_decoded']==
           j['distribution_bytes']==m['distribution_bytes']==j['qualified_benchmark_or_model_eval_rows']==
           j['model_calls']==j['cluster_transfers']==m['published_package_identities_or_versions']==0,
           'raw or out-of-scope activity entered the aggregate')
    expect(len(j['action_transport_receipts'])==2 and
           all(t['sha256']==ACTION and t['status']==200 and t['body_bytes']==2340748 and t['request_number']==i
               for i,t in enumerate(j['action_transport_receipts'],1)),'exact prior official action body changed')
    observed=j['source_row_coverage']
    expect(observed['publish_rows_matching_exact_retained_raw_keys']+
           observed['selected_package_publish_rows_outside_reconciled_retained_raw_keys']==
           observed['publish_rows_for_selected_roster_packages']<=observed['all_native_publish_rows_walked'],
           'exact retained-action join count disagrees with census')
    gates={}
    for role,counts in j['family_role_results'].items():
        case=counts['case_statuses']
        arch=m['selected_archive_version_counts'][role]
        detail=counts['retained_clock_census']
        total=detail['retained_raw_versions']
        expect(counts['families']==m['complete_membership_families'][role]==sum(case.values())==4 and
               total==arch+4 and sum(detail.get(k,0) for k in ('retained_versions_without_publish_observation',
                   'retained_versions_one_typed_clock_observation','retained_versions_invalid_or_conflicting_clock_observations'))==total,
               'one-row-per-family or complete retained clock denominators disagree')
        yes=case.get('changed',0)
        no=case.get('stable_with_positively_later_higher_version',0)
        gate=yes>=2 and no>=2
        expect(gate is counts['passes_minimum'] and counts['certified_source_cases']==yes+no,
               'predeclared changed/stable threshold computation changed')
        gates[role]={'changes':yes,'controlled_stable':no,'pass':gate}
    good=all(x['pass'] for x in gates.values())
    expect(good is j['roster_floor_met_both_roles'] and j['status']==
           ('source_family_cutoff_roster_qualified' if good else 'source_family_cutoff_roster_stop'),
           'registered roster gate inconsistent')
    return {'status':'verified_aggregate_only','membership_sha256':MEMBER,'clock_join_sha256':JOIN,
            'decisions':gates,'both_role_gate':good,'opened_original_native_bodies':0}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--membership',type=Path,required=True)
    p.add_argument('--join',type=Path,required=True)
    a=p.parse_args()
    report=verify(read(a.membership,MEMBER),read(a.join,JOIN))
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
