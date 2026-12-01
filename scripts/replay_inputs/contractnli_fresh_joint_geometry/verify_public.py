"""Verify the fixed-candidate joint geometry receipt without the source contracts."""
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    scope=Path(__file__).resolve().parent
    root=scope.parents[2]
    lock_path=scope/'lock.json'
    lock=read(lock_path)
    for key, file in (('run',scope/'run.py'),('protocol',scope/'protocol.json'),
                      ('donor_source',scope.parent/'contractnli_donor_screen_census/census.py'),
                      ('donor_plan',scope.parent/'contractnli_donor_screen_census/plan.json'),
                      ('context',scope.parent/'contractnli_matched_context_census/qualify_context.py')):
        assert lock['sha256'][key]==digest(file)
    receipt=read(root/'results/general_benchmarks_evidence_loss/ld-contractnli-fresh-joint-geometry.json')
    assert receipt['lock_sha256']==digest(lock_path)
    assert receipt['train_only'] and receipt['reported_source_geometry_only']
    assert not receipt['review_packets_outcomes_or_heldout_members_read']
    assert receipt['old_pilot_family_count_excluded']==8 and receipt['screened_candidate_fixed_pair_rows']==555
    assert {key:value['rows'] for key,value in receipt['stages'].items()}=={'8':127,'16':104}
    for total, cell in receipt['stages'].items():
        assert sum(cell['first_exits'].values())+cell['rows']==555
        assert sum(cell['retained_rows_by_label'].values())==cell['rows']
        count=cell['matched_capacity']
        assert count['geometric_four_width_matched_hypotheses_with_disjoint_label_pairs_exist']
        assert count['hypotheses_with_some_matched_document_width_band']==4
        assert count['family_count_by_publisher_class']['Contradiction']=={'8':21,'16':14}[total]
    print('Verified the fresh training source geometry, pilot quota and held-out boundary.')


if __name__=='__main__':
    main()
