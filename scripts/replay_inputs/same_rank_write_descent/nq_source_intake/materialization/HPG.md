# Materialization CPU Stage

Stage the exact published `ISSUE.sha256` package under `/blue/uf-dsi/$USER/kam_nq_write_learning_materialization_cpu_v1/source`. The sibling `authority`, `results` and `logs` directories are owner-private. The launcher verifies its files and the six inherited intake, publisher and source parser stages. Archive source directories remain read-only for this operation.

After HPG CPU job 54257032 succeeds and the intake safe digest and protected membership commitments independently verify, prepare the single exact new registration. This command computes the registration over aggregate commitments and writes it owner-private. It does not read publisher rows or materialize any tokens. Confirm that the resulting registration SHA-256 is independently approved and recorded before the actual materialization job.

```sh
root="/blue/uf-dsi/$USER/kam_nq_write_learning_materialization_cpu_v1"
cd "$root/source"
printf '%s  ISSUE.sha256\n' "$ISSUE_SHA" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c ISSUE.sha256
source ./check_stage.sh
check_materialization_stage "$ISSUE_SHA"
python -BWerror build_registration.py --protocol "$stage/PROSPECT.md" \
    --source-seal-sha256 "$COMPLETED_SOURCE_SHA" --out "$outer/authority/registration.json"
```

After approval of the published issue manifest and exact source-dependent registration, the prepared launch uses CPU only.

```sh
root="/blue/uf-dsi/$USER/kam_nq_write_learning_materialization_cpu_v1"
cd "$root/source"
sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
    --cpus-per-task=1 --mem=16G --time=00:25:00 \
    --output="$root/logs/%j.out" --error="$root/logs/%j.err" materialize_roles.sbatch \
    "$ISSUE_SHA" "$COMPLETED_SOURCE_SHA" "$REGISTERED_SHA"
```

The CPU job replays the exact previously approved registration and fixtures before it can read a publisher member. Its stdout commits one safe aggregate relative to `results/materialized-JOB/materialization.safe.json`. Check Slurm accounting and safe commits independently and keep all training views and owner development orientation in place. See the [source replay and wire format](EXECUTION.md).
