"""Create the E363 fit and reduction stage from authenticated E356/E360 source."""
from hashlib import sha256
from pathlib import Path


HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'factor_normalization_vjp_e356'
BOUNDED=HERE.parent/'factor_bounded_cross_e360'/'generated-v1'
STUDY='kam-e363-bounded-cross-normalization-development-v1'
GENERATED_STUDY='kam-e360-bounded-cross-normalization-v1'
GENERATED_PROTOCOL='4bbf77e3d34f1aa4025e4fd4556b697f3a829fca41ab42b4c603b32496b1ba01'
GENERATED_ARMS="('native_teacher','blocked_cross_gradient','amplified_cross_gradient')"
PLACEHOLDER='4557e5b4e07fa8d9e40ce2bf7f6dcabf89bee8aaea09611d20834cdd465fcffa'
PROTOCOL='eb998d9642dd4f5bea730d926a13e43449a2cd35f4f82b25815f5b64e935e2f8'


def exact(path,digest):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError('source_bytes_do_not_match_original_receipt')
    return data.decode()


def load_stage(root,manifest,pin):
    record=exact(root/manifest,pin)
    return {name:exact(root/name,digest) for digest,name in map(str.split,record.splitlines())}


def replace_once(src,old,new):
    if src.count(old)!=1:
        raise ValueError('source_marker_not_unique',old)
    return src.replace(old,new,1)


def rename(src):
    return (src.replace('kam-e356-normalization-cross-factor-vjp-v1',STUDY)
               .replace(PLACEHOLDER,PROTOCOL)
               .replace('amplified_cross_gradient','increased_cross_gradient')
               .replace('blocked','decreased')
               .replace('E356','E363').replace('e356','e363')
               .replace('356103','363103').replace('356107','363107'))


def training(original):
    old_canary, tail=original.split('\ndef try_canary(',1)
    _, fit=tail.split('\ndef role_cells(c):',1)
    fit, _=fit.split('\ndef main():',1)
    src=rename(old_canary+'\ndef role_cells(c):'+fit)
    src=replace_once(src,"CONTROL_MAP=dict(zip(ARMS,('native_teacher','balanced','reversed'),strict=True))",
                     f"GENERATED_ARMS={GENERATED_ARMS}\nGENERATED_PIN='2ad230cf2eb4be21fd3f94224d75ddde8e295262757954515cf325596e4a01a8'")
    src=replace_once(src,"    stage=parent.read(args.e363_canary,args.e363_canary_sha256)",
                     "    need(args.e363_canary_sha256==GENERATED_PIN,'exact_generated_E360_receipt_pin_changed')\n"
                     "    stage=parent.read(args.e363_canary,GENERATED_PIN)")
    src=replace_once(src,"stage['study']==STUDY and stage['protocol_sha256']==PROTOCOL",
                     f"stage['study']=='{GENERATED_STUDY}' and stage['protocol_sha256']=='{GENERATED_PROTOCOL}'")
    src=replace_once(src,"for arch in c.lock['architectures'] for arm in ARMS},",
                     "for arch in c.lock['architectures'] for arm in GENERATED_ARMS},")
    src=replace_once(src,"'E363_generated_receipt_sha256'", "'E360_generated_receipt_sha256'")
    return src+"""

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for field in ('e349-stage','e340-stage','e337-stage','e337-safe','canary','prepared',
                  'output','e340-development','e363-canary'):
        cli.add_argument('--'+field,type=Path,required=True)
    cli.add_argument('--e363-canary-sha256',required=True)
    cli.add_argument('--cell',type=int,required=True)
    args=cli.parse_args()
    start=perf_counter()
    print(train(args,*context(args),start))
"""


def reducing(original):
    src=rename(original).replace('E363_generated_receipt_sha256','E360_generated_receipt_sha256')
    src=replace_once(src,f'STUDY = "{STUDY}"',
                     f'STUDY = "{STUDY}"\nGENERATED_STUDY = "{GENERATED_STUDY}"\n'
                     f'GENERATED_PROTOCOL = "{GENERATED_PROTOCOL}"\nGENERATED_ARMS = {GENERATED_ARMS}')
    src=replace_once(src,'canary["study"] == STUDY and canary["protocol_sha256"] == PROTOCOL',
                     'canary["study"] == GENERATED_STUDY and canary["protocol_sha256"] == GENERATED_PROTOCOL')
    src=replace_once(src,'needs = {f"{arch}/{arm}" for arch in ARCHES for arm in ARMS}',
                     'needs = {f"{arch}/{arm}" for arch in ARCHES for arm in GENERATED_ARMS}')
    src=replace_once(src,'        summaries[arch] = reduce_architecture(errors, denom, causal)',
                     '''        summary = reduce_architecture(errors, denom, causal)
        scopes = [term[-1] for (_, a, _),term in terminals.items() if a == arch]
        edited = [term[-1] for (_, a, arm),term in terminals.items() if a == arch and arm != NATIVE]
        engagement = min(row["active_update_fraction"] for row in edited)
        norm_mismatches = sum(row["arm_update_decisions"].get("actual_norm_mismatch",0) for row in scopes)
        summary["minimum_engagement_across_ten_edited_trajectories"] = engagement
        summary["actual_norm_mismatch_steps_across_fifteen_trajectories"] = norm_mismatches
        summary["passes_engagement_and_native_norm_readback"] = engagement >= .2 and norm_mismatches == 0
        summary["passes_development_only"] &= summary["passes_engagement_and_native_norm_readback"]
        summaries[arch] = summary''')
    return src


def fixture(original):
    src=rename(original).replace('E363_generated_receipt_sha256','E360_generated_receipt_sha256')
    src=replace_once(src,'canary = {\n        "study": subject.STUDY, "protocol_sha256": subject.PROTOCOL,',
                     'canary = {\n        "study": subject.GENERATED_STUDY, "protocol_sha256": subject.GENERATED_PROTOCOL,')
    src=replace_once(src,'} for arch in subject.ARCHES for arm in subject.ARMS},',
                     '} for arch in subject.ARCHES for arm in subject.GENERATED_ARMS},')
    src=replace_once(src,'f"{subject.ARCHES[0]}/{subject.BLOCKED}"]["projected_fit_s"]',
                     'f"{subject.ARCHES[0]}/{subject.GENERATED_ARMS[1]}"]["projected_fit_s"]')
    return src


if __name__=='__main__':
    exact(HERE/'PROSPECTIVE_E363.md',PROTOCOL)
    frozen=load_stage(OLD/'staging-v1'/'stage-v1','E356_L4.sha256',
                     'ff0612dcf18f7e92b14e89ca6d1e577ede9e25dedb6feac4e8dc11fcf560193d')
    reduction=load_stage(OLD/'reducer-stage-v1','E356_REDUCER.sha256',
                     'b89a81742faf5ce3fd1662a4c9ca608245341d2fe606c7ee2cb37331a1183653')
    stage=load_stage(BOUNDED,'E360_STAGE.sha256',
                     '57d651529f03fca48a11b70ed8bbfff0ceeb12fc9a1b1ed08a8c36ecc8dbc7b5')
    output={'run_e363.py':training(frozen['run_e356.py']),
            'step_e363.py':rename(stage['step_e360.py']),
            'bounded_cross_e360.py':stage['bounded_cross_e360.py'],
            'reduce_e363.py':reducing(reduction['reduce_e356.py']),
            'fixture_reduce_e363.py':fixture(reduction['fixture_reduce_e356.py']),
            'e363_reduce.sbatch':rename(reduction['e356_reduce.sbatch'])}
    for name,code in output.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
        with (HERE/'stage-v1'/name).open('x') as file:
            file.write(code)
