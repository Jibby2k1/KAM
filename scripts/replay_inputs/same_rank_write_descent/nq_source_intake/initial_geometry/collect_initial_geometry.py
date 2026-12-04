from hashlib import sha256
import json
import math
from pathlib import Path
import os


base = Path("/blue/uf-dsi") / os.environ["USER"] / "kam_nq_write_native_learning_results_v1"
authorities = {'731201-top4-odd': {'job_id': '54267850', 'execution_sha256': 'd6bb1b2ecfaa73308c121501994823cc92d351e910e51774a190d463bf786bb0'}, '731201-top4-silu': {'job_id': '54267851', 'execution_sha256': 'ad86ace88742d1b288f21685b80e03f581bf5f211436dc347dd1ef4cd063f6c9'}, '731211-top4-odd': {'job_id': '54267852', 'execution_sha256': 'c0f04f18ebd3f220a911d1caad3c06cbc1b05e56a5988433689564a7e5446c53'}, '731211-top4-silu': {'job_id': '54267853', 'execution_sha256': '3f8c196c419268d1afd0df80501c7705312e2b9dd247ebbbe736f18e754cfcaf'}, '731221-top4-odd': {'job_id': '54267854', 'execution_sha256': 'a10ed57c1edc7e099ade5d6e253483b728097a84ace752f539c2dc1866d88534'}, '731221-top4-silu': {'job_id': '54267855', 'execution_sha256': '554fcc4ca095960fb243bee230da695c7194525217122bcb3334cb11c3f7b94a'}}
assert set(authorities) == {f"{seed}-top4-{route}" for seed in (731201, 731211, 731221) for route in ("odd", "silu")}
out = {}
for slot, authority in authorities.items():
    file = base / f"basis-{slot}-{authority['job_id']}" / "execution.safe.json"
    raw = file.read_bytes()
    require = sha256(raw).hexdigest() == authority["execution_sha256"]
    if not require:
        raise ValueError("basis safe execution digest mismatch")
    receipt = json.loads(raw)
    assert receipt["basis_passed"] is True and receipt["development_scores_opened"] is False
    assert receipt["held_scores_opened"] is False and receipt["native_base_frozen"] is True
    g = receipt["geometry"]
    candidates = ("parent", "paired", "marginal", "shuffled")
    terms = ("paired", "shuffled", "paired_complement", "shuffled_complement")
    assert set(g["candidate_geometry"]) == set(candidates)
    trimmed = {candidate: {
        name: g["candidate_geometry"][candidate]["moment_energy_fraction"][name] for name in terms
    } for candidate in candidates}
    for d in trimmed.values():
        assert all(math.isfinite(x) and -1e-12 <= x <= 1 + 1e-12 for x in d.values())
    angles = g["principal_angles_degrees"]
    assert set(angles) == {"paired_vs_marginal", "paired_vs_shuffled", "marginal_vs_shuffled"}
    assert all(set(v) == {"minimum", "mean", "maximum"}
               and all(math.isfinite(x) and 0 <= x <= 90 for x in v.values()) for v in angles.values())
    singular = g["spectra"]["paired"]["singular_values"]
    assert len(singular) == 64 and all(math.isfinite(x) and x > 0 for x in singular)
    energy = [x * x for x in singular]
    spectrum = {str(rank): math.fsum(energy[:rank]) / math.fsum(energy) for rank in (1, 4, 8, 16, 32, 64)}
    out[slot] = {"case_scope": "16 basis-role articles", "basis_job": authority["job_id"],
                 "basis_receipt_sha256": authority["execution_sha256"],
                 "moment_energy_fractions": trimmed, "principal_angle_summaries_degrees": angles,
                 "paired_complement_singular_energy_cumulative": spectrum}
body = {"study": "kam-nq-initial-write-space-geometry-v1",
        "original_basis_aggregate_sha256": "14aa89d308fd24722f77dfdf153ab94dca1b9beaeda9893ec22abddf155a14ca",
        "model_run": False, "private_basis_tensors_opened": False,
        "development_outcomes_opened": False, "scopes": out}
print(json.dumps(body, allow_nan=False, indent=2, sort_keys=True))
