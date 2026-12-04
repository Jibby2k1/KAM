"""Attest the independently pinned 2Wiki fit jobs and run the frozen owner reducer."""

from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
from subprocess import run
from tempfile import mkdtemp

import native_contract as spec
from reduce_native_forward import reduction


NATIVE_SOURCE_SHA256 = "f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d"
HANDOFF_SHA256 = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
REDUCER_SHA256 = "6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f"
CONTRACT_SHA256 = "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9"
ACCOUNT_FIELDS = "JobIDRaw,JobID,State,ExitCode,AllocTRES,Account,Partition"
FINAL_FILE = "native-forward.safe.json"
EXECUTION_FILE = "owner-execution.safe.json"


@dataclass(frozen=True)
class Fit:
    seed: int
    selector: str
    account: str

    @property
    def array(self):
        return self.selector.split("_")[0]

    @property
    def index(self):
        return int(self.selector.split("_")[1])


FITS = (Fit(731201, "54126969_0", "uf-dsi"),
        Fit(731211, "54126969_1", "uf-dsi"),
        Fit(731221, "54126970_2", "joel.harley"))


def claims(values):
    spec.require(len(values) == len(FITS), "supply exactly three independent raw job IDs and terminal digests")
    fixed, by_job = [], set()
    for (seed, job, digest), fit in zip(values, FITS, strict=True):
        spec.require(seed == str(fit.seed) and spec.JOB.fullmatch(job) and job not in by_job and spec.HEX.fullmatch(digest),
                     "missing, reordered or duplicated independently supplied job commitment")
        fixed.append((fit, job, digest))
        by_job.add(job)
    return fixed


def exact_gpu(tres):
    items = [entry.split("=") for entry in tres.split(",")]
    if any(len(pair) != 2 or not pair[0] or not pair[1] for pair in items):
        return False
    fields = dict(items)
    gpu = {key: value for key, value in fields.items() if key.startswith("gres/gpu:")}
    if len(items) != len(fields) or len(gpu) > 1 or any(count != "1" for count in gpu.values()):
        return False
    if "gres/gpu" in fields:
        return fields["gres/gpu"] == "1"
    return len(gpu) == 1


def accepted_accounting(output, fit, asserted_job):
    full = output.decode("utf-8").splitlines()
    parsed = [line.split("|") for line in full if line.strip()]
    spec.require(all(len(row) == 7 for row in parsed), "Slurm returned unexpected accounting columns")
    selected = [row for row in parsed if row[1] == fit.selector]
    spec.require(len(selected) == 1, "exact registered Slurm child lacks a unique accounting row")
    raw, displayed, state, status, resources, account, partition = selected[0]
    spec.require(raw == asserted_job and state == "COMPLETED" and status == "0:0"
                 and account == fit.account and exact_gpu(resources)
                 and bool(re.fullmatch(r"[A-Za-z0-9_.-]+", partition)),
                 "registered child accounting disagrees with the supplied job or completed one-GPU scope")
    full_line = ("|".join((raw, displayed, state, status, resources, account, partition)) + "\n").encode()
    reducer_line = ("|".join((raw, state, status, resources, account, partition)) + "\n").encode()
    return full_line, reducer_line


def collect_jobs(scored, asserted, scheduler=run):
    """Read scheduler metadata and safe receipts only, never grader truth or score arrays."""
    matches = []
    for fit, job, digest in asserted:
        command = ["sacct", "-X", "-n", "-P", "-j", fit.selector, "-o", ACCOUNT_FIELDS]
        execution = scheduler(command, env=os.environ | {"LC_ALL": "C"}, capture_output=True, check=True)
        full, reducer = accepted_accounting(execution.stdout, fit, job)
        matches.append((fit, job, digest, full, reducer))
    for fit, job, digest, _, _ in matches:
        folder = scored / f"twowiki-native-{fit.seed}"
        spec.owner_dir(folder)
        receipt = spec.read_json(folder / "receipt.safe.json", digest)
        spec.require(receipt.get("study") == spec.WORKER and receipt.get("seed") == fit.seed
                     and receipt.get("job_id") == job and receipt.get("array_job_id") == fit.array
                     and receipt.get("array_index") == fit.index
                     and receipt.get("source_manifest_sha256") == NATIVE_SOURCE_SHA256
                     and receipt.get("native_protocol_sha256") == spec.NATIVE_PROTOCOL_SHA256,
                     "independently pinned worker terminal does not belong to the exact registered array child")
    return matches


@contextmanager
def grade_lock(owner):
    fd = os.open(owner / ".grade.lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "wb") as handle:
        spec.file_kind(os.fstat(handle.fileno()), private=True)
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_bytes(path, contents):
    with path.open("xb") as handle:
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())


def pin(data):
    return sha256(data).hexdigest()


def grade(owner, asserted):
    spec.owner_dir(owner)
    runtime = Path("/blue/uf-dsi") / os.environ["USER"]
    scored, panels = runtime / "kam_twowiki_native_score_v1", runtime / "kam_twowiki_native_panel_seal_v1"
    spec.owner_dir(scored)
    spec.owner_dir(panels)
    spec.require(owner.resolve() not in (scored.resolve(), panels.resolve()) and not os.path.lexists(owner / "owner"),
                 "grading source must be separately staged from both scorers and owner orientation")
    spec.signed(owner / "native_contract.py", CONTRACT_SHA256, bytes_out=False)
    spec.signed(owner / "reduce_native_forward.py", REDUCER_SHA256, bytes_out=False)
    spec.signed(scored / "SOURCE.sha256", NATIVE_SOURCE_SHA256, bytes_out=False)
    protocol = owner / "TWOWIKI_NATIVE_PROTOCOL.md"
    spec.check_protocol(owner, protocol, spec.NATIVE_PROTOCOL_SHA256)
    spec.signed(owner / "fit-authority.json", spec.FIT_AUTHORITY_SHA256, bytes_out=False)

    with grade_lock(owner):
        final = owner / FINAL_FILE
        companion = owner / EXECUTION_FILE
        spec.require(not os.path.lexists(final), "this owner already released a terminal result")
        accepted = collect_jobs(scored, asserted)
        official_grade_job = os.environ.get("SLURM_JOB_ID", "")
        spec.require(bool(spec.JOB.fullmatch(official_grade_job)), "the production reducer requires an allocated owner job")
        stage = Path(mkdtemp(prefix=f".execution-{official_grade_job}-", dir=owner))
        spec.owner_dir(stage)
        fit_args, receipts = [], {}
        for fit, job, terminal_pin, full, reducer in accepted:
            write_bytes(stage / f"{fit.seed}.sacct-full.txt", full)
            projected = stage / f"{fit.seed}.sacct-reducer.txt"
            write_bytes(projected, reducer)
            fit_args.append((str(fit.seed), str(scored / f"twowiki-native-{fit.seed}"),
                             terminal_pin, job, str(projected), pin(reducer)))
            receipts[str(fit.seed)] = {"array_child": fit.selector, "job_id_raw": job, "account": fit.account,
                                       "terminal_sha256": terminal_pin, "exact_accounting_row_sha256": pin(full),
                                       "reducer_accounting_row_sha256": pin(reducer)}

        # This is the sealed original reducer. Its only orientation read is after complete tape admission.
        staged_result = stage / FINAL_FILE
        reduction(Namespace(out=staged_result, protocol=protocol, protocol_sha256=spec.NATIVE_PROTOCOL_SHA256,
                            source_manifest=scored / "SOURCE.sha256", source_manifest_sha256=NATIVE_SOURCE_SHA256,
                            fit_authority=owner / "fit-authority.json",
                            panel=(str(panels / "run-1"), str(panels / "run-2"), HANDOFF_SHA256), fit=fit_args))
        with staged_result.open("rb") as handle:
            result_sha = file_digest(handle, "sha256").hexdigest()
        metadata = {"study": "kam-2wiki-native-owner-execution-v1", "source_manifest_sha256": NATIVE_SOURCE_SHA256,
                    "panel_handoff_sha256": HANDOFF_SHA256, "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256,
                    "fits": receipts, "result_sha256": result_sha, "owner_records_exported": False}
        staged_companion = stage / EXECUTION_FILE
        spec.write_once(staged_companion, metadata)
        if os.path.lexists(companion):
            spec.signed(companion, pin(spec.canon(metadata)), private=True, bytes_out=False)
        else:
            os.link(staged_companion, companion)
        os.link(staged_result, final)
        print(f"{result_sha}  {FINAL_FILE}")
        print(f"{pin(spec.canon(metadata))}  {EXECUTION_FILE}")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--owner", type=Path, required=True)
    parser.add_argument("--fit", nargs=3, action="append", required=True, metavar=("SEED", "RAW_JOB_ID", "TERMINAL_SHA"))
    args = parser.parse_args()
    grade(args.owner, claims(args.fit))


if __name__ == "__main__":
    main()
