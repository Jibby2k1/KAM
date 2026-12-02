"""Independent regex check of the aggregate E206 archive capacity ceiling."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e187',type=Path,required=True)
    p.add_argument('--gate',type=Path,required=True)
    args=p.parse_args()
    g=json.loads(args.gate.read_bytes())
    row=re.compile(r'^\s*(.*?) {2,}([a-zA-Z][a-zA-Z0-9@]+) {2,}([0-9]{6})(?: {2,}|\t)',re.M)
    all_releases=[]
    for day, fingerprint in sorted(g['metadata_file_sha256'].items()):
        path=args.e187/'captured-metadata-v2'/(day+'-series-metadata.txt')
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=fingerprint:
            raise ValueError('Unexpected source bytes')
        parsed={(n,ip,' '.join(text.split())) for text,ip,n in row.findall(raw.decode('utf-8-sig'))}
        all_releases.append(parsed)
    best_possible=set.intersection(*all_releases)
    direct_union=set.union(*all_releases)
    n=len(best_possible)
    parents=len({x[0][:3] for x in best_possible})
    assert len(all_releases)==10 and n==g['stable_exact_code_heading_rows_all_ten_issues']==23
    assert parents==g['stable_eligible_families_union']==11
    assert len(direct_union)==g['exact_six_digit_coded_headings_in_archive_union']==23
    assert n < 2*16 and parents < 2*6 and not g['gate_a_passed']
    assert g['census_workbooks_fetched']==g['production_value_bodies_opened']==g['held_model_outcome_files_opened']==0
    print(json.dumps({'independent_exact_stable_rows':n, 'independent_stable_parents':parents,
                      'all_sealed_archive_dictionaries':len(all_releases),'fails_even_without_prior_role_assignment':True,
                      'arithmetic_requirements_before_new_taxonomy':{'distinct_codes':32,'disjoint_families':12}},
                     sort_keys=True,indent=2))
