"""Generated metadata arithmetic and immutable E216 HTTP 412 receipt verification."""
from pathlib import Path

from fetch_onet_e216 import PATHS, PIN, ROOT, encode, frozen_json
from qualify_onet_e216 import build_owner_sets, census, component_sizes, inventory, lexical_shape, sparse_matched_pairs, table

STOP='eeaf28ae0ba01bbbd6caa13147ba4a251de5eb2af9553d91cea5f6daac6cb1a3'


def generated_fixture(spec):
    x=b'O*NET-SOC Code\tJob Title\tShort Title\tSource(s)\r\n12-1001.00\tA quoted "name"\t\t02,10\r\n'
    assert table(x,'Job Titles.txt',1)==[('12-1001.00','A quoted "name"','','02,10')]
    assert component_sizes([('a','b'),('b','c'),('d','e')])==[3,2]
    assert lexical_shape({'a'},[{'a','b','c','d'},{'a','b','c','d'},{'f'}])==(1,2)
    left={'12-a':{(2,1):'a'},'12-b':{(2,1):'b'},'99-c':{(2,1):'c'}}
    right={'12-x':{(2,1):'x'},'12-y':{(3,1):'y'},'98-z':{(2,1):'z'}}
    assert len(sparse_matched_pairs(left,right,'fixture'))==2
    titles={f'{major}-100{j}.00':'Fabricated section '+str(j) for major in ('11','12') for j in range(4)}
    roles,visible=inventory(titles,spec)
    assert len(visible)==6 and set(roles.values())=={'development','held'}
    inbank={major:sorted(c for c in visible if c[:2]==major) for major in roles}
    outbank={major:next(c for c in titles if c[:2]==major and c not in visible) for major in roles}
    tags='02,10'
    rows=[]
    for n,major in enumerate(roles):
        token=['Azure','Crimson'][n]
        a,b,_=inbank[major]
        for code,cue in ((a,token+' routed designer'),(outbank[major],token+' absent designer'),
                         (a,token+' paired text'),(b,token+' paired text'),
                         (a,token+' mixed scope'),(outbank[major],token+' mixed scope'),
                         (a,'Global crossed scope')):
            rows.append((code,cue,'',tags))
    owners,audit=build_owner_sets(rows,titles)
    assert audit['global_strict_multiowner_cues']==5
    result=census(titles,owners,spec)
    assert not result['all_source_gates_passed'] and result['cross_phase_owner_or_cue_overlap']==0
    assert result['lexical_or_scope_filter_counts']['whole_owner_set_crosses_phases']==1
    assert result['lexical_or_scope_filter_counts']['multilabel_partially_in_bank']==2
    assert all(x['supported']['exact_codes']==x['absent']['exact_codes']==x['ambiguous']['connected_owner_components']==
               x['matched']['distinct_code_pairs']==1 for x in result['phases'].values())
    return {'ordered_tsv_dual_reader':True,'lexical_boundary_and_tie_exact':True,
            'owner_connected_components':True,'same_major_max_matching':True,
            'whole_owner_cross_role_and_partial_in_bank_excluded':True}


if __name__=='__main__':
    spec=frozen_json(ROOT/'design.json')
    pre=frozen_json(ROOT/'dedicated-schema-preflight.json',PIN)
    receipt=frozen_json(ROOT/'private-source'/'transport.json',STOP)
    assert pre['admitted_for_future_bounded_body_review'] and pre['data_bytes']==0
    assert receipt['preflight_sha256']==PIN and receipt['get_attempts']==1 and receipt['body_bytes_read']==0
    assert receipt['retries']==receipt['bulk_archives']==0 and not receipt['transport_complete'] and not receipt['objects']
    error,=receipt['errors']
    assert error['artifact']=='Job Titles.txt' and error['http_status']==412
    assert all(not (ROOT/'private-source'/filename).exists() for filename in PATHS)
    print(encode({'study':spec['study'],'exact_official_head_etag_precondition_failed_http':412,
                  'data_get_attempts':1,'data_bytes_opened':0,'second_source_attempted':False,'retries':0,
                  'whole_owner_gate_evaluated':False,'generated_algorithm_fixture':generated_fixture(spec),
                  'protected_model_or_outcome_reads':0,'cluster_jobs':0}).decode(),end='')
