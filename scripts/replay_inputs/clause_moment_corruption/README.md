# Generated signed-moment corruption prospect

The frozen protocol dates from 2026-12-04 09:24:31 UTC. The protocol SHA-256 is 5f158cc2d24257c61d4d052c0533b71c7620fa7b702a66647ce0c47bfb01a5e3. This directory contains prospective code and a fixture. No actual direction fitting, calibration or held generation has run.

The held phase checks an independently supplied fit-lock SHA-256, complete seed/age/regime entries, strict projection and corruption arithmetic, inherited ridge certificates and nonnegative shared calibration certificates before invoking the real source generator. It uses the exact fixed teacher and checks direction cosines and baseline hashes before materializing held families. The fit phase has no held-source call. Write private and safe artifacts into a fresh owner-only directory with no overwrite. Full unit directions are private to the fit lock and no case-level data are in the safe result.

## Replay

Use a CPU Python environment with NumPy and PyTorch and the exact pinned sources. This fixture generates invented arrays only. It independently checks the existing FP32 covariance interaction on a two-clause toy example, runs inherited ridge and its independent certificate on four invented examples, and exercises the complete two-phase interface against a fake source. It never invokes the production simulator.

    refdir="$KAM_REPO/scripts/replay_inputs"
    python -B fixture_corruption.py \
      --parameterization "$refdir/clause_covariance_parameterization/run_parameterization.py" \
      --ridge-runner "$refdir/clause_covariance_convex_fit/run_convex_fit.py"

    run_trial() {
      phase=$1
      shift
      python -B "$prospect/run_moment_corruption.py" "$phase" \
        --protocol "$prospect/PROTOCOL.md" \
        --generator "$refdir/clause_length_transfer/run_generated.py" \
        --parameterization "$refdir/clause_covariance_parameterization/run_parameterization.py" \
        --ridge-runner "$refdir/clause_covariance_convex_fit/run_convex_fit.py" \
        --ridge-choice "$refdir/clause_covariance_convex_fit/ridge-choice.safe.json" "$@"
    }
    run_trial fit --out "$owner/fit-lock.private.json"

Record the fit-lock digest independently before invoking the second command.

    run_trial held --fit-lock "$owner/fit-lock.private.json" --fit-sha256 "$approved_fit_sha256" \
      --out "$owner/moment-corruption.safe.json"

The prospective source is balanced across prespecified length and gap cells. A targeted prediction uses the sample's realized teacher-gap weights. The endpoints of the bins alone do not force negative sign. All fits remain present even when the directional gate misses. Held NLL and mirrored accuracy are descriptive observations alongside the exact projection and weighted-gap mechanism.
