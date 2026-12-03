"""Run the frozen E753 procedure on the separate TinyStories source role."""
import numpy as np

import run_e753 as base
from operator_e753 import need
from run_e735 import TINY, TINY_QUAL
from run_e739 import TINY_VALID_WORKER
from source_e716 import load_role

SOURCE_STAGE = "2542f87a0ab15fe5e10f7047159a4f3764bb84a4baec3b623dfd13354bfd63ba"
WIKI_AGGREGATE = "65291b25cdaa7782778a023d1698f4003f0297d977add588d96a3fbca53566ee"


def read_tiny(path, worker, *, qualification_sha256, source_stage_sha256):
    expected = TINY.parent / "kam_e716_learned_score_text_20261203_v1/qualified-v1/validation/worker"
    need(path == expected and worker == TINY_VALID_WORKER and qualification_sha256 == TINY_QUAL
         and source_stage_sha256 == SOURCE_STAGE, "unchanged-tiny-validation-role")
    _, data = load_role(path, worker, qualification_sha256=qualification_sha256, role="validation")
    return {"role":"project-held-geometry-replication"}, data


def choose_ratios(tangent, measured):
    e, r = tangent[2].mean(axis=0), tangent[1].mean(axis=0)
    prop, ref = measured[0,1,1].mean(axis=0), measured[0,2,1].mean(axis=0)
    chosen = {"energy_tangent_share":(e,r), "small_principal_over_energy_terminal":(prop,ref)}
    samples = np.random.Generator(np.random.PCG64(761053)).integers(0,base.GROUPS,
                                                                 size=(20_000,base.GROUPS))
    result = {}
    for label, (a,b) in chosen.items():
        draws = a[samples].mean(axis=1) / b[samples].mean(axis=1)
        need(np.isfinite(draws).all(), "finite-adjusted-ratios")
        result[label] = {"estimate":float(a.mean()/b.mean()),
                         "adjusted_interval":np.quantile(draws,[.0125,.9875],
                                                        method="inverted_cdf").tolist()}
    result["two_gate_source_replication"] = (
        result["energy_tangent_share"]["adjusted_interval"][1] < .75
        and result["small_principal_over_energy_terminal"]["adjusted_interval"][0] > 1.)
    return result


if __name__ == "__main__":
    native_run, native_describe = base.run, base.describe

    def describe(tangent, measured):
        return {"descriptive":native_describe(tangent, measured),
                "primary_adjusted":choose_ratios(tangent, measured)}

    def run(args):
        report = native_run(args)
        report["role"] = "TinyStories original validation roster, 64 keyless story groups"
        report["status"] = "complete-pooled-score-operator-cross-source"
        report["e753_wikitext_assessment_sha256"] = WIKI_AGGREGATE
        return report

    base.STUDY = "kam-e761-native-score-operator-tiny-cross-source-v1"
    base.PROTOCOL = "b10666d5474ec5f14078ff06445a9efaf9df827ca5f2c6b5af8f48ba088adfcb"
    base.SOURCE_STAGE = SOURCE_STAGE
    base.GROUPS = 64
    base.load_worker = read_tiny
    base.describe = describe
    base.run = run
    raise SystemExit(base.main())
