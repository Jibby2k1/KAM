#!/usr/bin/env bash
# From a clean directory containing the code and PLAN.md.
set -euo pipefail
umask 077
run_stage() {
 if [ -n "${CPU_RUNNER:-}" ]; then bash "$CPU_RUNNER" "$@"
 else python3 -Bu "$@"
 fi
}
test ! -e TRAINED.sha
mkdir fits cal held
shasum -a 256 PLAN.md >LOCK.sha
shasum -a 256 LOCK.sha train.py common.py >TRAIN.sha
run_stage train.py >train.log
shasum -a 256 TRAINED.sha calibrate.py common.py >CAL.sha
run_stage calibrate.py >calibration.log
shasum -a 256 FROZEN.sha evaluate.py reduce.py >EVAL.sha
run_stage evaluate.py >score.log
run_stage reduce.py >reduce.log
if [ -e familiar.py ];then
 shasum -a 256 INTERPRETATION.md EVAL.sha >CLARIFIED.sha
 run_stage familiar.py >familiar.log
 shasum -a 256 -sc SENSITIVITY.sha
fi
shasum -a 256 -sc LOCK.sha TRAIN.sha TRAINED.sha CAL.sha FROZEN.sha EVAL.sha SCORED.sha REDUCED.sha
tail -1 reduce.log
