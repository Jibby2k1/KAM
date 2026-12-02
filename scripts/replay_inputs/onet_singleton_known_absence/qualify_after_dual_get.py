"""Apply the unchanged E216 source rules only after the E217 repeated-byte gate."""
from argparse import ArgumentParser
from pathlib import Path

from fetch_onet_e216 import PATHS, ROOT, frozen_json, require, save, sha
from qualify_onet_e216 import build_owner_sets, census, table


def load_source(source,pin):
    intake=frozen_json(source/'transport.json',pin)
    plan=frozen_json(ROOT/'dual_get_plan.json')
    rules=frozen_json(ROOT/'design.json')
    require(intake['study']==plan['study'] and intake['get_requests']==4 and not intake['errors']
            and intake['exact_named_official_sources_both_repeated_bytes'] and
            intake['body_decoded_values_before_both_byte_matches']==0 and intake['retries']==0
            and intake['body_bytes']<=plan['maximum_total_bytes'], 'E217 complete two-source identity verification is not available')
    require(all(set(batch)==set(PATHS) for batch in intake['passes'].values()) and set(intake['passes'])=={'1','2'},
            'first or second publisher source pass is incomplete')
    bodies={}
    for label,url in PATHS.items():
        path=source/label
        raw=path.read_bytes()
        prior=intake['passes']['1'][label]
        later=intake['passes']['2'][label]
        for row in (prior,later):
            require(row['url']==url and row['status']==200 and row['headers']['content-type'].split(';')[0]=='text/plain'
                    and row['headers']['content-encoding'] in (None,'identity') and 0<len(raw)<plan['maximum_bytes_per_response'][label]
                    and row['observed_bytes']==len(raw) and row['sha256']==sha(raw) and row['expected_ordered_tsv_header'] and
                    row['physical_rows_excluding_header']==rules['expected_source_rows'][label], 'source path, types or first/second bytes differ')
        bodies[label]=raw
    require(intake['body_bytes']==2*sum(map(len,bodies.values())), 'cumulative exact body accounting differs')
    return intake,rules,bodies


def qualify(source,pin,output):
    intake,rules,bodies=load_source(source,pin)
    streams={label:table(raw,label,rules['expected_source_rows'][label]) for label,raw in bodies.items()}
    origin=streams['Occupation Data.txt']
    occupations={code:title for code,title,description in origin if title and description and len(title)<=150 and len(description)<=1000}
    require(len(occupations)==len(origin),'canonical code has duplicate or invalid required fields')
    owners,audit=build_owner_sets(streams['Job Titles.txt'],occupations)
    result=census(occupations,owners,rules)
    summary={'study':intake['study'],'attribution':rules['attribution'],'whole_owner_scope':'exact O*NET 30.3 membership',
             'two_independently_requested_official_bodies_equal_per_file':True,'first_and_second_get_receipt_sha256':pin,
             'publisher_bytes_total_two_passes':intake['body_bytes'],'official_schema_source_rows':{k:len(v) for k,v in streams.items()},
             'direct_tsv_readers_agreed_on_all_ordered_rows':True,'published_owner_provenance':audit,**result,
             'raw_rows_or_titles_exported':0,'native_models_or_outcomes_read':0,'hpg_jobs':0}
    save(output,summary)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--transport-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    qualify(a.source,a.transport_sha256,a.output)
