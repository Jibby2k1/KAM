"""Old-fit, label-free E651 observation recovery replay with count-only output."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import re
import stat
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import construct_e640 as common
import observe_e651 as core

HERE = Path(__file__).resolve().parent
E640_STAGE = "2cde4bb81ef3251ef300ad5f55d6560cacedc6259f2b7c4cafc0907b9a77bd86"
E640_OWNER_PIN = "566bb3ae06a636e8565c23f3a0aba55568f303235a2cca782c0d647930df498b"
E640_SAFE = "8db87d736e3c3a57f3cb63e4efeb48cd166add4440217c59f15e2534e8b81e39"
NAME = "kam-e651-fit-joint-observation-v1"


def bind_old(root):
    common.need(root.is_absolute() and root.resolve(strict=True)==root, "canonical-e640-source")
    name='owner_e640.py'
    spec=spec_from_file_location("e651_pinned_owner_e640",root / name)
    module=module_from_spec(spec)
    raw=(root / name).read_bytes()
    from hashlib import sha256
    common.need(len(raw) == 11890 and sha256(raw).hexdigest()==E640_OWNER_PIN,
                "exact-e640-fit-loader")
    exec(compile(raw, str(root / name), "exec"), module.__dict__)
    module.manifest(root,'E640_STAGE.sha256',E640_STAGE,module.FILES)
    return module


def write_receipt(parent, payload, old):
    old.fresh_output(parent)
    parent.mkdir(mode=0o700)
    part=parent/'observation-recovery.safe.json'
    try:
        return old.private_write(part,old.wire(payload))
    except BaseException:
        part.unlink(missing_ok=True)
        parent.rmdir()
        raise


def run(args):
    start=monotonic()
    deadline=start+900
    old=bind_old(args.e640_source)
    bound=old.manifest(HERE,"E651_OWNER_STAGE.sha256",args.stage_sha256)
    old.need(bound.get("owner_e651.py") is not None and bound.get("observe_e651.py") is not None
             and bound.get("PROSPECTIVE_E651.md") is not None, "complete-e651-owner-stage")
    previous=old.parse(old.read(args.e640_safe,E640_SAFE,65_536))
    old.equal(previous,{"status":"stored-rank-at-most-six-certificate-pass","stage_sha256":E640_STAGE,
                        "old_fit_source_widths_exactly_replayed":True,
                        "fit_labels_fitted_matrices_tune_held_or_model_opened":False},
              "exact-e640-positive-geometry-parent")
    old.fresh_output(args.output)
    meta={
        "study":NAME,"stage_sha256":args.stage_sha256,"protocol_sha256":bound["PROSPECTIVE_E651.md"],
        "e640_safe_sha256":E640_SAFE,"e634_safe_sha256":old.E634,"e620_safe_sha256":old.E620,
        "original_factors_labels_learned_weights_tune_held_models_or_network_opened":False,
        "gpu_used":False,"selected_indices_features_or_arrays_emitted":False,
    }
    phase="fit-coordinate-source"
    try:
        with threadpool_limits(limits=2):
            query,banks=old.authorize_numeric_source(args)
            phase="bounded-independent-chart-certificate"
            actual=threadpool_info()
            old.need(bool(actual) and all(0<x["num_threads"]<=2 for x in actual),
                     "exact-one-or-two-numerical-threads")
            result=core.investigate(query,banks,deadline)
        common.guard(deadline)
        receipt=meta|{"status":"complete-geometry-certificate","result":result,
                      "cpu_threads_max":max(row["num_threads"] for row in actual),
                      "wall_seconds":monotonic()-start,"peak_rss_bytes":common.memory_peak()}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError,np.linalg.LinAlgError,ImportError) as error:
        reason=str(error)
        if not re.fullmatch(r'(?:e651|e640|e620|e615|fractional-dual)-[a-z0-9_-]+',reason):
            reason="e651-exact-source-or-numerical-stop"
        receipt=meta|{"status":"bounded-source-or-numerical-stop","reason":reason,"phase":phase}
    return write_receipt(args.output,receipt,old)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--stage-sha256",required=True)
    for key in ("e640-source","e640-safe","e634-safe","e620-source","e620-safe","e615-source",
                "e615-aggregate","e495-source","e495-proof","e495-fit","parents",
                "e450-handoff","fit-tokens","fit-features","output"):
        p.add_argument("--"+key,type=Path,required=True)
    try:
        print(run(p.parse_args()))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError,ImportError):
        raise SystemExit("e651-stage-or-output-custody-stop") from None


if __name__ == "__main__":
    main()
