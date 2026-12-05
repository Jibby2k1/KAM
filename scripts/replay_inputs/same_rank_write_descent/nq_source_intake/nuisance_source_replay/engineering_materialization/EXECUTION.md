# Engineering-only CPU materialization

The source replay from CPU job 54272101 is already authenticated. The registration in this package was generated from its safe aggregate and the published source roster and code commitments. No pointer file was opened when the registration was prepared. The registration and launcher are specific to the exact eight-case engineering role. They do not accept an evaluation role or alternate source receipt.

## Transfer the exact published package

After publication, place the contents of this directory in `/blue/uf-dsi/$USER/kam_nq_nuisance_engineering_materialization_v1/source`. Use fresh independent owner-only `authority/`, `results/` and `logs/` sibling directories. Verify the approved `ISSUE.sha256` first, then every listed file. Copy the now-registered digest-only engineering record as an owner-only file. None of these staging operations opens a source pointer or a role tape.

```sh
root="/blue/uf-dsi/$USER/kam_nq_nuisance_engineering_materialization_v1"
cd "$root/source"
printf '%s  ISSUE.sha256\n' "$PUBLISHED_ISSUE_SHA" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c ISSUE.sha256
install -m 600 engineering-registration-54272101.safe.json "$root/authority/engineering-registration.json"
```

## Start the exact CPU role only after separate approval

Use the actual source directory as the submitter's working directory. The wrapper verifies the complete published package, old source software manifests and exact three authorization pins. It runs both generated fixture suites, verifies the completed source job and its exact stdout and selected pointer SHA, and revalidates the registration before opening the one engineering pointer. It then reads only committed fresh ordinals from ranks 28–45. No linked evaluation or earlier source file is an input.

```sh
root="/blue/uf-dsi/$USER/kam_nq_nuisance_engineering_materialization_v1"
cd "$root/source"
sbatch --parsable --partition=hpg-default --account=uf-dsi --qos=uf-dsi \
    --cpus-per-task=1 --mem=16G --time=00:25:00 \
    --output="$root/logs/%j.out" --error="$root/logs/%j.err" nuisance_engineering_materialize.sbatch \
    "$PUBLISHED_ISSUE_SHA" \
    6721818bd75cbc64815aadf7ebbe755a06196aff89007d862abdc040d9abd2a2 \
    580052ada34bfdd38e049c89285f0b5e8304d9b987812ecf34968537298c21e8 \
    532c0630026ee1ce49c5c8d554539c84a25fe3e3a3b58c470e916f46a69a8881
```

The exact successful job emits one digest for `results/engineering-JOB/materialization.safe.json`. Hash the three committed private files in place and retain only the safe aggregate. The worker directory contains exact shuffled prompt arrays and physically sorted source ranges. The owner orientation file alone has target tokens and view/range identities. The protected artifacts do not provide an authorization to score or to open the separate evaluation role.
