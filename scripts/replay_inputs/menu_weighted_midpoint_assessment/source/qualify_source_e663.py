"""E663 source-atom planner on the fixed tokenizer, without any actual family draw."""
from hashlib import sha256
import json
from pathlib import Path

import source_e642 as previous

WORK=Path('/private/tmp/kam-dec03')
HERE=Path(__file__).resolve().parent
CANDIDATES="182454054ebc2bfddfebd2547d344bc9e6560f19d89e49a08dfad665e0de098d"
PREVIOUS_SOURCE="cec16ccacaa6c6e078ef376249006d97b14566ddb4d3e5846e86472926639887"
E644_GRADE="56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981"
E663_REG="4dc66c3a21e7f6b8c92412f90d84413ec6b13e8f7f6c8c73e1c291eb16589ab1"
E663_METHOD="ae56208bc7ca42a98fef61096c1472f28e2fc4bb8f6731e69283cb71991d4628"


def save(name, obj):
    target=HERE/name
    raw=previous.wire(obj)
    previous.write(target, raw)
    return sha256(raw).hexdigest()


def main():
    previous.stage(PREVIOUS_SOURCE)
    inherited, older, planned=previous.prospective()
    _, atoms=previous.static()
    parent=previous.parse(previous.read(WORK/'menu-dose-owner-e644-v1/assessment-grade-v1.safe.json',E644_GRADE,262_144))
    assert parent['role']=='assessment' and parent['status']=='assessment-graded'
    assert parent['technical_pass'] is True and parent['stock_pass'] is True
    assert parent['match_engagement_passed'] is True and parent['classification']=='below-one-logit'
    assert parent['keys_stayed_local'] is True and parent['row_scores_or_targets_emitted'] is False
    tok=previous.codec.tokenizer(older,Path('/private/tmp/kam-day-nov30/llama-tokenizer/model'))
    aliases_seen,surfaces_seen=previous.codec.source_inventory(older,WORK,WORK/'e623-assessment-grade-v1.safe.json')
    fa,fw=tuple(older['fixture']['aliases']),tuple(older['fixture']['codes'])
    aliases_seen.update(map(int,fa)); surfaces_seen.update(fw)
    prior654 = previous.parse(previous.read(WORK/'crossed_recipient_worker_e654/SOURCE_ROSTER_E654.json',
               '52111984e3e383444949865f1631c579c43163ff13038460cb2ddb52db1c995d',65_536))
    for cfg in [older,inherited,prior654]:
        for role in cfg['roles'].values():
            lo,hi=role['prefix_inclusive']
            aliases_seen.update(int(str(i)+'7') for i in range(lo,hi+1))
            surfaces_seen.update(role['codes'])
    for profile in planned['roles'].values():
        surfaces_seen.update(profile['code_roster'])
    repair_pool=previous.parse(previous.read(previous.HERE/'CODE_POOL.json',previous.POOL,65_536,private=False))
    surfaces_seen.update(repair_pool['candidates'])
    prior_pool = previous.parse(previous.read(WORK/'crossed_recipient_worker_e654/SOURCE_CANDIDATES_E654.json',
                 'b803496b7e034b39273dc7ca9ca73394a955ea57b2557c3b0526744fe323b33d',65_536))
    for roles in ('commissioning','assessment'):
        surfaces_seen.update(prior_pool[roles]['candidate_codes'])
    def ids(s):
        return tuple(tok.encode(s, add_special_tokens=False).ids)
    reserved_code_ids={ts[0] for word in surfaces_seen if len(ts:=ids(' '+word))==1}
    raw=previous.read(HERE/'SOURCE_CANDIDATES_E663.json',CANDIDATES,65_536,private=False)
    pool=previous.parse(raw)
    census={}
    role_inventory={}
    configurations={}
    for role,k in (('commissioning',64),('assessment',128)):
        cfg=pool[role]
        lo,hi=cfg['prefix_inclusive']
        selected={}
        indexes={}
        checked=0
        for code in cfg['candidate_codes']:
            checked+=1
            ts=ids(' '+code)
            if code in surfaces_seen or len(ts)!=1 or ts[0] in reserved_code_ids:
                continue
            try:
                assert previous.codec.generic_check(tok,older,fa,(code,fw[0]))==32
            except ValueError:
                continue
            selected[code]=ts[0]
            surfaces_seen.add(code)
            reserved_code_ids.add(ts[0])
            if len(selected)==20:
                break
        assert len(selected)==20
        for n in range(lo,hi+1):
            alias=str(n)+'7'
            assert int(alias) not in aliases_seen
            ts=ids(str(n))
            assert len(ts)==1 and ts[0] not in indexes.values()
            assert previous.codec.generic_check(tok,older,(alias,fa[0]),fw)==32
            aliases_seen.add(int(alias))
            indexes[alias]=ts[0]
        census[role]={'code_candidates_checked':checked,'qualified_codes':len(selected),'qualified_aliases':len(indexes)}
        configurations[role]={'families':k,'families_per_cell':k//8,'prefix_inclusive':[lo,hi],'codes':list(selected)}
        role_inventory[role]={'alias_prefix_ids':indexes,'code_token_ids':selected}
    lock={'study':pool['study'],'domain':pool['domain'],'candidate_pool_sha256':CANDIDATES,'protocol_sha256':E663_METHOD,
          'registration_sha256':E663_REG,'e644_grade_sha256':E644_GRADE,
          'older_scene_used':False,'families_drawn':False,'models_or_labels_opened':False,
          'paths':census,'roles':configurations}
    lock_pin=save('SOURCE_ROSTER_E663.json',lock)
    pin=save('TOKEN_ATOMS_E663.json',{'registration_sha256':E663_REG,'source_roster_sha256':lock_pin,
        'skeleton_by_layout':atoms['skeleton_by_layout'],'role_atoms':role_inventory})
    print(json.dumps({'qualified_counts':census,'roster_sha256':lock_pin,'atoms_sha256':pin},sort_keys=True))


if __name__=='__main__':
    main()
