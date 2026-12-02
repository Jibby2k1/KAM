from pathlib import Path
import json
import re
import sys

from verify_e342 import STUDY


def main():
    phase, status, out = sys.argv[1:]
    root = Path(out)
    report = {
        "study": STUDY, "status": "direct-node-observability-stopped",
        "phase": phase, "exit_status": int(status), "generated_only": True,
        "raw_trace_exported": False, "e341_stop_superseded": False,
    }
    if phase in {"single_subscriber_direct", "no_cupti_control"}:
        logfile = root / (phase + ".private.log")
        if logfile.is_file():
            with logfile.open("r", encoding="ascii", errors="ignore") as file:
                content = file.read(32768)
            errors = re.findall(r"^E342\t([A-Za-z][A-Za-z 0-9]{0,78})\t(CUPTI|CUDA)\t([0-9]{1,10})$",
                                content, re.MULTILINE)
            if len(errors) == 1:
                api, domain, result = errors[0]
                report.update(api=api, api_domain=domain, api_result=int(result))
    with (root / "aggregate.json").open("x", encoding="ascii") as file:
        json.dump(report, file, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
