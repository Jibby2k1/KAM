"""Verify a previously frozen E418 certificate archive without any model states or LP."""
import argparse
from collections import Counter
import json
from pathlib import Path

from certificates import hand_fixture, require, transport, verify_certificate
from run import CLASS, COMPARISONS, STUDY, boot, emit, reconstruct, verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--toy",action="store_true")
    for name in ("parent","sample","evidence","output"):
        p.add_argument(f"--{name}",required=True,type=Path)
    for name in ("sample","evidence"):
        p.add_argument(f"--{name}-pin",required=True)
    a=p.parse_args()
    verify(a.sample,a.sample_pin)
    verify(a.evidence,a.evidence_pin)
    parent,_,locks,pins=boot(a.parent,a.toy,with_fitted=False)
    manifest,bundles=reconstruct(parent,locks,a.toy,pins)
    require(json.loads(a.sample.read_text())==manifest,"sample regenerated differently")
    file=json.loads(a.evidence.read_text())
    require(file["study"]==STUDY and file["scope"]==manifest["scope"]
            and file["sample_manifest_sha256"]==a.sample_pin,"certificate file source chain changed")
    rows=file["certificates_in_exact_sample_order"]
    source=[(seed,fit,role,ordinal) for seed,b in bundles.items()
            for fit,role in COMPARISONS for ordinal in b[3][role]]
    counts={f"{regime}_{role}":Counter() for regime,role in COMPARISONS}
    joined={}
    for r,(seed,fit,role,i) in zip(rows,source,strict=True):
        require((r["source_seed"],r["regime"],r["held_role"],r["base_pair_ordinal"])==(seed,fit,role,i),
                "certificate record order or identity changed")
        X,H,_,_,sign=bundles[seed]
        receipt=r["certificate"]
        h=H[role][i]
        verify_certificate(X[fit],h,receipt)
        verify_certificate(X[fit]*sign,h*sign,transport(receipt,sign))
        outcome=receipt["classification"]
        counts[f"{fit}_{role}"][outcome]+=1
        if role=="within":
            joined.setdefault((seed,i),{})[fit]=outcome
    joint=Counter(f"{v['covered']}/{v['blocked']}" for v in joined.values())
    emit(a.output,{"study":STUDY,"scope":manifest["scope"],"sample_sha256":a.sample_pin,
          "certificates_sha256":a.evidence_pin,"verified_exact_in_both_gauges":len(source),
          "within_literal_paired_statuses_covered_over_blocked":dict(sorted(joint.items())),
          "counts":{r:{s:cs[s] for s in CLASS} for r,cs in counts.items()},
          "blocked_exact_teacher_gauge_cross_pairs":
              sum(x["exact_blocked_cross_gauge_reversed_pairs"] for x in manifest["per_seed_cases"].values()),
          "optimizer_or_prior_model_states_loaded":False,"fixture":hand_fixture()})


if __name__=="__main__":
    main()
