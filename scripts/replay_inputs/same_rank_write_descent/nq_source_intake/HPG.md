# Protected HPG CPU launch

Use the separate owner stage `/blue/uf-dsi/$USER/kam_nq_write_learning_intake_cpu_v1`. Keep the existing acquisition, source archives, predecessor role and all active jobs unchanged. Stage the exact prospect, published acquisition parser and checked intake package under `source/`. The new job reads the archived tokenizer only. It requests no GPU.

The launch wrapper checks its complete `INTAKE.sha256` against the authorized digest. It also verifies the exact six inherited source manifests and every checked file they list before importing the inherited modules. The previous 27-member owner source replay is job 54250303, and the fixed 18-object acquisition is job 54254360. The digest-only verifier requires both allocations to have succeeded as the same account owner on the CPU partition. It compares the actual safe bytes to the previous job's one exact printed digest. It checks the old private membership and role key against that authenticated receipt without decoding the protected membership or printing its contents.

Use only the two resulting digest strings for the next job. Obtain them on HiPerGator after the prior job completes.

```sh
cd "/blue/uf-dsi/$USER/kam_nq_write_learning_intake_cpu_v1/source"
python3 -BWerror verify_predecessor.py
```

The new owner key stays under the sibling `authority/` directory as `intake-key.bin`. Its digest uses the domain in the [source runbook](EXECUTION.md). The new job results are written to `results/intake-JOB/` and logs stay under `logs/`. Once the published execution manifest and predecessor digests are independently confirmed, the prepared submission is:

```sh
root="/blue/uf-dsi/$USER/kam_nq_write_learning_intake_cpu_v1"
cd "$root/source"
sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
    --cpus-per-task=1 --mem=24G --time=01:30:00 \
    --output="$root/logs/%j.out" --error="$root/logs/%j.err" \
    prefix45.sbatch "$PUBLISHED_INTAKE_SHA" "$PRIOR_SAFE_SHA" "$PRIOR_PRIVATE_SHA" "$INTAKE_KEY_COMMITMENT"
```

After accounting reports a successful exact allocation, export only the safe aggregate and its digest. The source role files remain owner-only and must not be opened by a worker without a separate exact materialization authority.
