"""Check fit/development protection after the six-block source-family rejoin."""
import inspect
from pathlib import Path

from acquire import PLAN_PIN, compressed_file, file_digest, write_json
from lock import MAIN, ROOT, pinned
from qualify import Catalogs, REPLAY, SOURCE, dependency


def main():
    plan=pinned(ROOT/'plan.json',PLAN_PIN)
    pins=plan['reference_receipt_sha256']
    prior=dependency(plan)
    import audit_main as parser
    old=pinned(MAIN/'snapshots/signed-budget.json',pins['original_signed_index_inventory'])
    schedule=pinned(MAIN/'plan.json',pins['original_main_plan'])['plan_time_groups']
    material=pinned(REPLAY/'fit-development/aggregate-receipt.json',pins['original_materialization_receipt'])
    replay=inspect.getsource(prior.fit_dev_exclusion)
    edits={'    sizes = {}':'    sizes = {}\n    groups_by_phase = {}',
           '        sizes[phase] = len(groups)':'        sizes[phase] = len(groups)\n        groups_by_phase[phase] = groups',
           '    return excluded, sizes':'    return excluded, sizes, groups_by_phase'}
    for old_text,new_text in edits.items():
        assert replay.count(old_text)==1
        replay=replay.replace(old_text,new_text)
    namespace=dict(prior.fit_dev_exclusion.__globals__)
    exec(compile(replay,'<exact-phase-protection-rejoin>','exec'),namespace)
    indexes=prior.OpaqueIndexes(old['releases'])
    before,sizes,phase=namespace['fit_dev_exclusion'](indexes,schedule,material['cohorts'])
    assert sum(sizes.values())==len(before) and set.union(*phase.values())==before
    for digest,index in plan['source_index_objects_by_sha256'].items():
        if index['index_path']==SOURCE:
            path=compressed_file(digest,index)
            assert path.stat().st_size==index['bytes'] and file_digest(path)==digest
    Catalogs(plan,indexes,parser)
    after={key:{indexes.components.find(family) for family in members} for key,members in phase.items()}
    overlap=after['fit']&after['development']
    output={
        'protocol':'kam-ld-debian-six-joint-source-protected-phase-rejoin-v1',
        'plan_sha256':PLAN_PIN,
        'verifier_code_sha256':file_digest(Path(__file__)),
        'old_fit_development_groups_by_phase':sizes,
        'updated_fit_development_groups_by_phase':{key:len(values) for key,values in after.items()},
        'old_fit_development_union':len(before),
        'updated_fit_development_union_protected_from_all_roles':len(set.union(*after.values())),
        'fit_development_internal_overlap_under_updated_grouping':len(overlap),
        'fit_development_old_scope_remains_immutable':True,
        'any_new_evaluation_cases_or_outcomes_opened':False,
    }
    write_json(ROOT/'protected-phase-rejoin.json',output)
    print(output)


if __name__=='__main__':
    main()
