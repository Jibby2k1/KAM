"""Create a generated-only diagnostic of unchanged qualification criteria."""
from hashlib import sha256
from pathlib import Path


OLD = """            need(causal_pairs==2 and len(times)==count and engaged>=minimum and
                 0 < forecast <= allowance['max_projection_s'] and max(c.prior.memory('cuda').values())<=
                 allowance['cuda_reserved_bytes_max'], 'generated_E356_engagement_or_budget_failed')
"""
NEW = """            budgets = {
                'matches_registered_causal_and_tape_counts': causal_pairs==2 and len(times)==count,
                'matches_registered_engagement': engaged>=minimum,
                'matches_registered_projected_wall': 0 < forecast <= allowance['max_projection_s'],
                'matches_registered_memory': max(c.prior.memory('cuda').values())<=allowance['cuda_reserved_bytes_max'],
            }
"""


def one_change(source, old, new):
    assert source.count(old) == 1
    return source.replace(old, new, 1)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    raw = (here / "staging-v1/stage-v1/run_e356.py").read_bytes()
    expected = next(line.split()[0] for line in
                    (here / "staging-v1/stage-v1/E356_L4.sha256").read_text().splitlines()
                    if line.endswith("  run_e356.py"))
    assert sha256(raw).hexdigest() == expected
    code = one_change(raw.decode(), OLD, NEW)
    code = one_change(code, "'wall_s':elapsed,", "'gate_diagnostic':budgets,'wall_s':elapsed,")
    code = one_change(code, "'all_six_lanes_passed':True,",
                      "'all_six_lanes_passed':False,'diagnostic_only_cannot_admit_fit':True,")
    code = one_change(code, "        print(train(args,*pieces,start))",
                      "        raise ValueError('diagnostic_cli_has_no_fit_mode')")
    out = here / "staging-diagnostic-v1/stage-diagnostic-v1/run_e356.py"
    with out.open("x") as stream:
        stream.write(code)
