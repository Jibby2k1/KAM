#!/usr/bin/env bash
# Rebuild the synthetic models, then recompute all five tables in an isolated directory.
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{fit/fits,fit/cal,reader,kernel}
cp "$base"/../errors/bilinear/{train,common,calibrate,six}.py "$base"/../errors/bilinear/FIX.md "$work/fit/"
cp "$base"/reader/*.py "$work/reader/"
cp "$base"/kernel/*.py "$work/kernel/"
run_stage() {
 if [ -n "${CPU_RUNNER:-}" ];then bash "$CPU_RUNNER" "$@"
 else python3 -Bu "$@"
 fi
}
cd "$work/fit"
shasum -a 256 train.py common.py calibrate.py >LOCK.sha
run_stage train.py >train.log
shasum -a 256 TRAINED.sha calibrate.py common.py >CAL.sha
shasum -a 256 CAL.sha six.py FIX.md >FIX.sha
run_stage six.py >calibration.log
shasum -a 256 LOCK.sha TRAINED.sha FROZEN.sha fits/*.npz cal/*.npz >CLOSED.sha
cd "$work/reader"
shasum -a 256 ../fit/CLOSED.sha >LOCK.sha
shasum -a 256 *.py >RUN.sha
run_stage decompose.py >fit.log
run_stage summarize.py >summary.log
cd "$work/kernel"
shasum -a 256 ../reader/units.csv ../fit/CLOSED.sha >LOCK.sha
shasum -a 256 *.py >RUN.sha
run_stage kernels.py >result.log
run_stage limit.py >limit.log
cd "$work"
run_stage "$base/compare.py"
