"""Generated checks for the exact external scheduler attestation join."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import native_contract as spec
import owner_admission as grade


def refuse(action, *args):
    try:
        action(*args)
    except ValueError:
        return
    raise AssertionError("invalid Slurm or terminal admission was accepted")


def row(fit, job, *, state="COMPLETED", status="0:0", tres="cpu=4,gres/gpu=1,gres/gpu:rtx_pro_6000=1", account=None):
    account = fit.account if account is None else account
    return f"{job}|{fit.selector}|{state}|{status}|{tres}|{account}|hpg-default\n".encode()


def receipts(root, ids):
    pins = []
    for fit, job in zip(grade.FITS, ids, strict=True):
        folder = root / f"twowiki-native-{fit.seed}"
        folder.mkdir(mode=0o700)
        contents = {"study": spec.WORKER, "seed": fit.seed, "job_id": job, "array_job_id": fit.array,
                    "array_index": fit.index, "source_manifest_sha256": grade.NATIVE_SOURCE_SHA256,
                    "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256}
        path = folder / "receipt.safe.json"
        spec.write_once(path, contents)
        pins.append(sha256(path.read_bytes()).hexdigest())
    return pins


def tests(root):
    ids = ("12345", "12346", "12347")    # Generated raw IDs only.
    hashes = receipts(root, ids)
    inputs = [(str(fit.seed), job, digest) for fit, job, digest in zip(grade.FITS, ids, hashes, strict=True)]
    expected = grade.claims(inputs)
    selectors = {fit.selector: (fit, job) for fit, job, _ in expected}
    commands = []

    def capture(command, **options):
        assert command[:5] == ["sacct", "-X", "-n", "-P", "-j"] and command[6:] == ["-o", grade.ACCOUNT_FIELDS]
        assert options["check"] and options["capture_output"] and options["env"]["LC_ALL"] == "C"
        fit, job = selectors[command[5]]
        commands.append(fit.selector)
        sibling_index = (fit.index + 1) % 3
        sibling = grade.Fit(100, f"{fit.array}_{sibling_index}", fit.account)
        return SimpleNamespace(stdout=row(sibling, "12399") + row(fit, job))

    found = grade.collect_jobs(root, expected, capture)
    assert commands == [fit.selector for fit in grade.FITS]
    assert [(f, j, h) for f, j, h, _, _ in found] == expected
    for fit, job, _, full, reducer in found:
        assert f"{job}|{fit.selector}|COMPLETED|0:0|".encode() in full
        assert f"{job}|COMPLETED|0:0|".encode() in reducer and fit.selector.encode() not in reducer

    fit = grade.FITS[0]
    for rejected in (row(fit, "12399"), row(fit, ids[0], state="RUNNING"), row(fit, ids[0], status="0:1"),
                     row(fit, ids[0], tres="cpu=4,gres/gpu=2"), row(fit, ids[0], account="joel.harley"),
                     row(fit, ids[0]) + row(fit, ids[0]), row(grade.FITS[1], ids[0]), b"garbage\n"):
        refuse(grade.accepted_accounting, rejected, fit, ids[0])

    assert grade.exact_gpu("cpu=4,gres/gpu:rtx_pro_6000=1")
    assert grade.exact_gpu("cpu=4,gres/gpu=1")
    assert not grade.exact_gpu("cpu=4,gres/gpu=1,gres/gpu=1")
    assert not grade.exact_gpu("cpu=4,gres/gpu=1,gres/gpu:rtx=1,gres/gpu:a100=1")
    refuse(grade.claims, inputs[::-1])
    refuse(grade.claims, inputs[:2])
    refuse(grade.claims, [inputs[0], (inputs[1][0], ids[0], hashes[1]), inputs[2]])

    # If one scheduled fit is incomplete, even safe terminal reads must stay closed.
    def incomplete(command, **_):
        selected, job = selectors[command[5]]
        return SimpleNamespace(stdout=row(selected, job, state="PENDING" if selected.index == 2 else "COMPLETED"))
    with patch.object(spec, "read_json", side_effect=AssertionError("opened a terminal before all jobs completed")):
        refuse(grade.collect_jobs, root, expected, incomplete)

    third = root / f"twowiki-native-{grade.FITS[2].seed}" / "receipt.safe.json"
    forged = spec.read_json(third, hashes[2])
    forged["array_job_id"] = grade.FITS[0].array
    third.unlink()
    spec.write_once(third, forged)
    changed_pin = sha256(third.read_bytes()).hexdigest()
    wrong = [(fit_arg, job, changed_pin if fit_arg.index == 2 else digest) for fit_arg, job, digest in expected]
    refuse(grade.collect_jobs, root, wrong, capture)
    refuse(grade.collect_jobs, root, expected, capture)


def main():
    directory = Path(__file__).resolve().parent
    spec.signed(directory / "native_contract.py", grade.CONTRACT_SHA256, bytes_out=False)
    spec.signed(directory / "reduce_native_forward.py", grade.REDUCER_SHA256, bytes_out=False)
    spec.check_protocol(directory, directory / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    with TemporaryDirectory(prefix="generated-owner-2wiki-") as path:
        tests(Path(path))
    print("Generated scheduler-only owner admission checks passed.")


if __name__ == "__main__":
    main()
