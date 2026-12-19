#!/usr/bin/env bash
# Use a clean directory containing only the source files and reproduction script.
set -euo pipefail
umask 077
run_stage() {
 if [ -n "${CPU_RUNNER:-}" ];then bash "$CPU_RUNNER" "$@"
 else python3 -Bu "$@"
 fi
}
test ! -e TRAINED.sha
mkdir fits cal held
shasum -a 256 train.py common.py calibrate.py >LOCK.sha
run_stage train.py >train.log
shasum -a 256 TRAINED.sha calibrate.py common.py >CAL.sha
shasum -a 256 CAL.sha six.py FIX.md >FIX.sha
run_stage six.py >calibration.log
shasum -a 256 FROZEN.sha TRAINED.sha score.py six.py FIX.sha >RELEASE.sha
run_stage score.py >score.log
shasum -a 256 -sc LOCK.sha TRAINED.sha CAL.sha FIX.sha FROZEN.sha RELEASE.sha SCORED.sha REDUCED.sha
tail -1 score.log
