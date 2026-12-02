"""Materialize the generated-only E360 paths from frozen E356 source."""
from hashlib import sha256
from pathlib import Path
import sys


MANIFEST = "ff0612dcf18f7e92b14e89ca6d1e577ede9e25dedb6feac4e8dc11fcf560193d"
E356_DIAGNOSTIC = "adf370f8fe17942c21e8a1364fef00d7f3b054a768ba959db99dcf0418a5dc89"
TAPE_SEED = 360139
INIT_SEED = 360151
DOMAIN = "kam-e360-generated-only-v1"


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise ValueError("frozen_E356_replacement_marker_changes")
    return src.replace(old, new, 1)


def read_frozen(parent):
    manifest = parent / "E356_L4.sha256"
    if sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("frozen_E356_source_manifest_changed")
    stage = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        source = parent / name
        data = source.read_bytes()
        if source.resolve().parent != parent or sha256(data).hexdigest() != digest:
            raise ValueError("frozen_E356_source_changed")
        stage[name] = data.decode()
    return stage


def step_text(src):
    src = replace_once(src, "import torch\n", "import torch\n\nfrom bounded_cross_e360 import strength\n")
    src = replace_once(src, "    parameter_separation_ratio: float\n",
                       "    parameter_separation_ratio: float\n    strength: float\n"
                       "    cross_pullback_norm: float\n")
    src = replace_once(src, "    initial=(direction-cross,direction+cross)\n",
                       "    cross_grad=vector(raw,params,cross)\n"
                       "    cross_grad_norm=float(cross_grad.norm())\n"
                       "    amount=strength(reference,cross_grad_norm)\n"
                       "    edit=amount*cross\n"
                       "    initial=(direction-edit,direction+edit)\n")
    src = replace_once(src, "cross_norm,separation)\n", "cross_norm,separation,amount,cross_grad_norm)\n")
    return src


def runner_text(src, protocol_sha):
    src, _ = src.split("\ndef role_cells(c):", 1)
    src = replace_once(src, "from step_e356 import", "from step_e360 import")
    src = replace_once(src, "from importlib import import_module\n", "from importlib import import_module\nfrom statistics import median\n")
    src = replace_once(src, "kam-e356-normalization-cross-factor-vjp-v1", "kam-e360-bounded-cross-normalization-v1")
    src = replace_once(src, "4557e5b4e07fa8d9e40ce2bf7f6dcabf89bee8aaea09611d20834cdd465fcffa", protocol_sha)
    src = replace_once(src, "HERE/'PROSPECTIVE_E356.md'", "HERE/'PROSPECTIVE_E360.md'")
    src = replace_once(src, "    seed=c.lock['generated_canary_seed']\n    tape=parent.tape(c,'generated_canary',seed)\n", f"""
    tape_seed={TAPE_SEED}
    init_seed={INIT_SEED}
    from source_e340 import all_seed_values
    historical=all_seed_values([c.lock,c.inherited,c.model_plan])
    need(not {{tape_seed,init_seed}} & historical and tape_seed!=init_seed, 'generated_E360_rng_role_overlap')
    from step_e340 import build_generated_tapes
    lock=dict(c.lock,generated_canary_seed=tape_seed,source_domain='{DOMAIN}')
    tape=build_generated_tapes(c.source,c.adaptive,c.inherited,c.geometric,lock,'generated_canary',tape_seed)
""")
    if src.count("model(c.model_plan,seed,arch") != 2:
        raise ValueError("frozen_E356_model_seed_bindings_changed")
    src = src.replace("model(c.model_plan,seed,arch", "model(c.model_plan,init_seed,arch")
    src = replace_once(src, "trace,rel=[],[]", "trace,rel,strengths,cross_ratios,separations=[],[],[],[],[]")
    src = replace_once(src, "                    rel.append(abs(step.actual_norm-step.reference_norm))\n", """
                    rel.append(abs(step.actual_norm-step.reference_norm))
                    strengths.append(step.strength)
                    separations.append(step.parameter_separation_ratio)
                    if step.reference_norm>c.lock['instrument']['min_norm']:
                        cross_ratios.append(step.cross_pullback_norm/step.reference_norm)
""")
    src = replace_once(src, """            forecast=(2*elapsed*c.lock['fit_updates']/count)+35
            need(causal_pairs==2 and len(times)==count and engaged>=minimum and
                 0 < forecast <= allowance['max_projection_s'] and max(c.prior.memory('cuda').values())<=
                 allowance['cuda_reserved_bytes_max'], 'generated_E356_engagement_or_budget_failed')""", """
            forecast=(allowance['projection_multiplier']*elapsed*c.lock['fit_updates']/count)+allowance['closeout_seconds']
            passed=(causal_pairs==2 and len(times)==count and engaged>=minimum
                    and 0 < forecast <= allowance['max_projection_s']
                    and max(c.prior.memory('cuda').values())<=allowance['cuda_reserved_bytes_max']
                    and 'actual_norm_mismatch' not in trace)
            need(len(cross_ratios)>0,'cannot_measure_cross_parameter_norm_relative_to_native')
            def describe(xs):
                return {'min':min(xs),'median':median(xs),'max':max(xs)}
""")
    src = replace_once(src, "'active_fraction':engaged,", """'active_fraction':engaged,'passes':passed,
                                 'strength':describe(strengths),'cross_norm_over_native':describe(cross_ratios),
                                 'normalized_direction_separation':describe(separations),""")
    src = replace_once(src, "    return parent.write(args.output,{'study':STUDY", """    passed=all(lane['passes'] for lane in lanes.values())
    receipt=parent.write(args.output,{'study':STUDY""")
    src = replace_once(src, "'all_six_lanes_passed':True,", f"""'all_six_lanes_passed':passed,
            'new_generated_tape':tape.receipt,'initialization_seed':init_seed,'source_domain':'{DOMAIN}',
            'E356_stopped_diagnostic_sha256':'{E356_DIAGNOSTIC}',""")
    src += """
    return (receipt,passed)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for field in ('e349-stage','e340-stage','e337-stage','e337-safe','canary','prepared','output'):
        cli.add_argument('--'+field,type=Path,required=True)
    args=cli.parse_args()
    start=perf_counter()
    receipt,passed=try_canary(args,*context(args),start)
    print(receipt)
    raise SystemExit(0 if passed else 2)
"""
    return src


if __name__ == "__main__":
    old = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    protocol = sha256((output / "PROSPECTIVE_E360.md").read_bytes()).hexdigest()
    sources = read_frozen(old)
    generated = {"step_e360.py": step_text(sources["step_e356.py"]),
                 "run_e360.py": runner_text(sources["run_e356.py"], protocol)}
    for name, code in generated.items():
        compile(code, name, "exec")
        with (output / name).open("x") as file:
            file.write(code)
