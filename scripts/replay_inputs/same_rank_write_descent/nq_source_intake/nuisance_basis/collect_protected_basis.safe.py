from hashlib import sha256
import json
from pathlib import Path
import os
import stat
import subprocess

base = Path("/blue/uf-dsi") / os.environ["USER"]
stage = base / "kam_nq_evidence_specific_native_basis_v1"
logs = base / "kam_nq_evidence_specific_native_basis_logs_v1"
root = base / "kam_nq_evidence_specific_native_basis_results_v1"
stage_pin = "295ae3a4063b58bad2ca7b752076d8ba69bd452183548e9a02cfcd992aa756ea"
protocol = "848f93e4dd379681370f3d22da811d8e22a78a424e94e711df58ff09a1418369"
jobs = [(731201, "top4-odd", "joel.harley", "54272491"), (731201, "top4-silu", "uf-dsi", "54272492"),
        (731211, "top4-odd", "uf-dsi", "54272493"), (731211, "top4-silu", "joel.harley", "54272494"),
        (731221, "top4-odd", "joel.harley", "54272495"), (731221, "top4-silu", "uf-dsi", "54272496")]
assert sha256((stage / "SOURCE.sha256").read_bytes()).hexdigest() == stage_pin
assert sha256((stage / "PROSPECT.md").read_bytes()).hexdigest() == protocol
text = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(x[-1] for x in jobs),
                       "-o", "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"],
                      check=True, capture_output=True, text=True).stdout
accounting = {}
for line in text.splitlines():
    if line:
        job, state, code, account, queue, tres = line.split("|")
        assert job not in accounting and state == "COMPLETED" and code == "0:0" and queue == "hpg-rtx6000"
        assert "gres/gpu=1" in tres.split(",") and "bala" not in account
        accounting[job] = account
assert accounting == {job: account for _, _, account, job in jobs}
registry, summary = [], {}
for seed, route, account, job in jobs:
    slot = f"{seed}-{route}"
    result = root / f"directions-{slot}-{job}"
    file = result / "execution.safe.json"
    status = file.lstat()
    assert stat.S_ISREG(status.st_mode) and stat.S_IMODE(status.st_mode) == 0o600 and status.st_nlink == 1
    assert status.st_uid == os.geteuid()
    raw = file.read_bytes()
    digest = sha256(raw).hexdigest()
    receipt = json.loads(raw)
    required = {"study": "kam-nq-evidence-specific-native-basis-v1", "seed": seed, "route": route, "job_id": job,
                "protocol_sha256": protocol, "basis_articles": 16, "archived_backbone_unchanged": True,
                "zero_state_replayed_both_widths": True, "development_or_held_opened": False,
                "removed_covectors_or_case_rows_exported": False}
    assert all(receipt.get(k) == v for k, v in required.items())
    assert receipt["basis_role_sha256"] == "0fdde284f9b7e8286b1ca9dfbbc7cb0e8362d8b544574fd3bc8306e10792be46"
    assert receipt["materialization_sha256"] == "5c024611f5c169157d93b3b5ea0fbc522e95d1c585a2a3b2d770e77d1e6c1d90"
    assert all(receipt["position_counts"][name] == 73885 for name in ("I", "S", "R"))
    assert f"{digest} execution.safe.json" in (logs / f"directions-{slot}-{job}.out").read_text().splitlines()
    if receipt["geometry_passed"]:
        tape = result / "unit-directions.private.pt"
        info = tape.lstat()
        assert stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1
        assert info.st_uid == os.geteuid() and sha256(tape.read_bytes()).hexdigest() == receipt["direction_tape_sha256"]
        registry.append({"seed": seed, "route": route, "account": account, "job": job, "execution_sha256": digest})
        summary[slot] = {k: receipt[k] for k in ("job_id", "archive_checkpoint_sha256", "direction_tape_sha256",
                                                  "position_counts", "geometry", "native_precision")}
        summary[slot]["execution_sha256"] = digest
    else:
        assert not os.path.lexists(result / "unit-directions.private.pt")
        summary[slot] = {"job_id": job, "reason": receipt["reason"], "execution_sha256": digest}
output = {"study": "kam-nq-evidence-specific-protected-geometry-safe-v1",
          "direction_stage_sha256": stage_pin, "prospect_sha256": protocol, "all_six_passed": len(registry) == 6,
          "geometry_by_condition": summary, "independent_holdout_opened": False}
if len(registry) == 6:
    data = {"study": "kam-nq-evidence-specific-direction-jobs-v1", "direction_stage_sha256": stage_pin,
            "jobs": registry}
    packed = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    digest = sha256(packed).hexdigest()
    authority = logs / "directions.safe.json"
    os.umask(0o077)
    if authority.exists():
        assert sha256(authority.read_bytes()).hexdigest() == digest
    else:
        with authority.open("xb") as stream:
            stream.write(packed)
            stream.flush()
            os.fsync(stream.fileno())
    output["registry_sha256"] = digest
print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
