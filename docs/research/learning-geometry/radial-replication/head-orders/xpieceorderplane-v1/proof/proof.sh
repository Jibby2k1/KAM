#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version
lean -DwarningAsError=true OrderPlane.lean
