"""Aggregate-only prior-source scan against an immutable KAM commit."""
import argparse
import hashlib
import json
import re
import subprocess

PIN = "39a6f18e8e64fd6b3d613450dd9d57af57c44e69"
SCOPE = ["README.md", "docs", "scripts", "reports", "results", "kam", "slurm"]
TERMS = {
    "fec_selected": (
        r"Federal Election Commission|(^|[^[:alnum:]])openfec([^[:alnum:]]|$)|"
        r"(^|[^[:alnum:]])FEC filing|(^|[.])fec[.]gov"
    ),
    "govinfo_bill_prior": r"GovInfo.*bill|govinfo_bill_revision",
    "nhc_tcm_prior": r"nhc_(clock_factorial|frozen_reader_comparison)|"
                     r"National Hurricane Center.*Forecast/Advisory",
    "mdn_npm_bcd_prior": r"@mdn/browser-compat-data|npmjs[.]org/.*browser-compat-data",
    "metacpan_marker": r"MetaCPAN|BackPAN",
}
FILENAME_TERMS = {
    "fec_selected": r"(^|[/_.-])(fec|openfec)([/_.-]|$)",
    "govinfo_bill_prior": r"govinfo_bill_revision",
    "nhc_tcm_prior": r"nhc_(clock_factorial|frozen_reader_comparison)",
    "mdn_npm_bcd_prior": r"bcd-revision",
    "metacpan_marker": r"metacpan|backpan",
}


def git(repo, *args, empty_ok=False):
    completed = subprocess.run(
        ["git", "-C", repo, *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    valid_statuses = (0, 1) if empty_ok else (0,)
    if completed.returncode not in valid_statuses:
        raise SystemExit("immutable Git scope scan failed")
    return completed.stdout


def commitment(paths):
    distinct = set(paths)
    stable = b"".join(path + b"\0" for path in sorted(distinct))
    return {"paths": len(distinct), "ordered_path_set_sha256": hashlib.sha256(stable).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    args = parser.parse_args()
    if git(args.repo, "rev-parse", PIN).decode().strip() != PIN:
        raise SystemExit("KAM object identity mismatch")
    all_paths = [
        name for name in git(
            args.repo, "ls-tree", "-r", "-z", "--name-only", PIN, "--", *SCOPE
        ).split(b"\0") if name
    ]
    output = {}
    for label, pattern in TERMS.items():
        content_hits = [
            hit.removeprefix(PIN.encode() + b":")
            for hit in git(
                args.repo, "grep", "-I", "-l", "-z", "-i", "-E", pattern,
                PIN, "--", *SCOPE, empty_ok=True,
            ).split(b"\0") if hit
        ]
        path_regex = re.compile(FILENAME_TERMS[label].encode(), re.IGNORECASE)
        path_hits = [path for path in all_paths if path_regex.search(path)]
        if not set(content_hits).issubset(all_paths):
            raise SystemExit("Git grep path encoding mismatch")
        output[label] = {"content": commitment(content_hits), "filename": commitment(path_hits)}
    print(json.dumps({"commit": PIN, "scope": SCOPE, "tracked_paths": len(all_paths),
                      "markers": output}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
