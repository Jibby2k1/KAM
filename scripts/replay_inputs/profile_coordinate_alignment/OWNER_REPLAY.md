# Owner replay for profile coordinate alignment

The input authorities are the exact original H0 source profile projections. The unmodified canonical loader independently reproduces the old strain fits and uses their split and scales. The wrapper requests only CPU resources. Historical scores and native prompts are outside the file set read by this comparison.

| Source | Projection directory under `/blue/uf-dsi/$USER` | Projection safe SHA-256 | Historical stage SHA-256 |
| --- | --- | --- | --- |
| HotpotQA | `kam_hotpot_neighbor_recurrence_v1/projection-54144643` | `3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31` | `15bf5820e4aeeea8fcb59b7240a5ccf466fe6b700da1b23bf280af1dc73822c8` |
| 2Wiki | `kam_twowiki_neighbor_replication_v1/projection-54146615` | `05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea` | `da9182b112e81753b03dc9fea4868de5c9f19129ee4c1acd2abf94acc7e89913` |

Use a fresh mode-0700 stage and mode-0600 files. Copy these six files into its root:

- Canonical `scripts/replay_inputs/profile_coordinate_alignment/PROSPECT.md` as `PROTOCOL.md`.
- Canonical `scripts/replay_inputs/profile_component_stability/owner_profiles.py`.
- `coordinate_procrustes.py`, `grade_coordinate_procrustes.py`, `stage_contract.py` and `coordinate_procrustes.sbatch` from this bundle.

The ten `authority/` files use the same canonical filename and source mapping as `profile_component_stability/EXECUTION.md`. The two projection directories remain read-only in their existing locations. No fixture files belong in the execution stage.

From the stage with the files in place, run the following commands on the owner system. The manifest lists the exact runtime dependency set and includes no projection data. Record its SHA-256 separately before submission.

```bash
umask 077
export PROTOCOL_SHA=ad7bc944fbdbc18dd9af1daf2a77b8f0dd48f175774a957cdf2667f949e2dcdd
python3 -B - <<'PY'
from hashlib import sha256
from pathlib import Path
from stage_contract import STAGE_FILES
root = Path.cwd()
with (root / "SOURCE.sha256").open("x", encoding="ascii", newline="\n") as manifest:
    for name in sorted(STAGE_FILES):
        manifest.write(f"{sha256((root / name).read_bytes()).hexdigest()}  {name}\n")
PY
STAGE_SHA=$(sha256sum SOURCE.sha256 | cut -d' ' -f1)
python3 -I -B stage_contract.py "$PWD" "$STAGE_SHA" "$PROTOCOL_SHA"
sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
  --cpus-per-task=1 --mem=4G --time=00:08:00 \
  --output="$PWD/slurm-%j.out" "$PWD/coordinate_procrustes.sbatch" "$STAGE_SHA" "$PROTOCOL_SHA"
```

Use Python 3.11 or later for local checks. The Slurm wrapper activates the same installed environment as the H0 replay and binds both the stage and prospect digests. Successful owner execution emits only the aggregate SHA-256 and the filename `release-JOB/held-coordinate-procrustes.safe.json`. Its scope covers all 72 held comparisons with no GPU requested or model call. Two separately reserved job directories permit a byte-identical rerun on the same numerical runtime without overwriting results.
