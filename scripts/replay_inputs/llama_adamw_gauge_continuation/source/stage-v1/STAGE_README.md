# Run the isolated E160 continuation

The exact source stage includes no PG-19 text, model parameters or fitted trajectories. After verifying its manifest, replay the generated CPU controls and verify the six archived origin snapshots read-only.

    sha256sum -c SHA256SUMS
    export PYTHONPATH="$PWD:$PWD/source_repo:$PWD/source_repo/scripts"
    python -B fixture.py "$NEW_SCRATCH/canonical-cpu.json"
    python -B runner_fixture.py "$NEW_SCRATCH/runner-cpu.json"
    python -B check_anchors.py "$PARENT_TRAJECTORIES"

The separate private panel archive contains token arrays derived from the official publisher assets. Its fit directory contains only fit and development. Its held directory contains only held PG-19. Both commit to the same source preparation. To verify exact absence from the original adapter's full registered training token tapes, read the model tapes in place from a CPU process with NumPy.

    python -B materialize.py audit-anchor --model "$MODEL" --fit "$PANELS/fit" --held "$PANELS/held" --check-only

A separate source preparer runs the same command without the last flag in fresh, owner-only panel folders after the check passes. That writes the fixed retention tokens only to held and identical final data seals to both phases. The original token tapes and checkpoints are read-only in both modes. File-level checks use the same manifest digest that the exact step-256 origin receipts register. The overlap count scans all byte-attested train tape positions.

After those prerequisites are met, a controller may dispatch the registered paired fit array. Each index reserves one RTX for at most 30 minutes. The jobs do not receive the held directory. Each performs a duplicate native step and the cross-gauge bitwise control before full fitting and stops on a failed commissioning fidelity or time gate.

    sbatch --parsable fit.sbatch "$STAGE" "$MODEL" "$PARENT_TRAJECTORIES" "$PANELS/fit" "$NEW_WORK"

From an authorized CPU location with access to the already completed fit artifacts, verify the scheduler exits, then run the distinct seal command below. The source seal must pass both independent data and native reference development checks. The held job checks all fit receipts and all 24 fitted checkpoint hashes before opening the held token file and reserves one RTX for up to 25 minutes.

    python -B runner.py seal --model "$MODEL" --parent "$PARENT_TRAJECTORIES" --data "$PANELS/fit" --work "$NEW_WORK"
    sbatch --parsable held.sbatch "$STAGE" "$MODEL" "$PARENT_TRAJECTORIES" "$PANELS/held" "$NEW_WORK"

The held outcome uses fixed age 64. Import only the aggregate receipts and scheduler dispositions when sharing results. Fit and scorer artifacts stay in private paths. The assay has maximum reservation of 115 GPU-minutes across exact attempts. The separately described RMS arm is disabled in protocol version 1. [Design and prespecified gates](DESIGN.md)
