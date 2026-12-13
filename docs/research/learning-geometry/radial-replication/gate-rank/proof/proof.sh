#!/bin/sh
set -eu
cd "$(dirname "$0")"
lean --version
cache=$(mktemp -d "$PWD/.lean.XXXXXX")
trap 'rm -f "$cache"/Rank.olean* "$cache"/Slack.olean* "$cache"/Rank.ir "$cache"/Slack.ir; rmdir "$cache"' EXIT
rank=../../ranking/proof
slack=../../city-transfer/proof
shasum -a 256 "$rank/Rank.lean" "$slack/Slack.lean" Reversal.lean
lean -DwarningAsError=true -R "$rank" -o "$cache/Rank.olean" "$rank/Rank.lean"
lean -DwarningAsError=true -R "$slack" -o "$cache/Slack.olean" "$slack/Slack.lean"
export LEAN_PATH="$cache:${LEAN_PATH:-}"
lean -DwarningAsError=true Reversal.lean
