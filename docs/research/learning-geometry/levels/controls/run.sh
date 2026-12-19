set -eu
umask 077
mkdir -p fits units
run_python() {
 if [ -z "${CPU_RUNNER:-}" ]; then python3 -Bu "$@"
 else bash "$CPU_RUNNER" "$@"
 fi
}
shasum -a 256 -sc CODE.sha LOCK.sha
run_python fit.py > fit.log
run_python calibrate.py > calibration.log
run_python score.py > score.log
run_python reduce.py > reduce.log
run_python audit.py > audit.log
