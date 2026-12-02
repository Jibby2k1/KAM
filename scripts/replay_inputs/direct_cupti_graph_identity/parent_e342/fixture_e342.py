from random import Random

from verify_e342 import Stop, decode, fingerprint, verify

ENDPOINT = "f9424ef0515b867c"


def wires():
    common = [
        ["device", "NVIDIA L4", 12080, 48],
        ["shape", 2, 1, 24, 1, 128, 24576, 512],
        ["endpoint", 8, 25088, ENDPOINT],
    ]
    trace = [
        ["ids", 11, 13, 101, 211],
        ["loss", 0, 0, 2],
        ["runtime", 21, 90, 200, 203, 0],
        ["copy", 91, 90, 0, 0, 209, 210, 24576, 1, 8, 9, "other"],
    ]
    for i in range(8):
        first = 3 * i + 1
        common.append(["replay", i, first, first + 1, first + 2])
        base = 1000 + i * 1000
        for offset in range(3):
            op = first + offset
            cbid = 70 if offset == 2 else 55
            function = "cudaGraphLaunch" if offset == 2 else "cudaMemcpyAsync"
            runtime_corr, driver_corr = op + 100, op + 200
            trace.extend([
                ["callback", op, cbid, runtime_corr, function],
                ["runtime", cbid, runtime_corr, base + offset * 10, base + offset * 10 + 7, 0],
                ["driver", cbid + 100, driver_corr, base + offset * 10 + 2, base + offset * 10 + 5, 0],
                ["external", op, runtime_corr],
                ["external", op, driver_corr],
            ])
            if offset < 2:
                trace.append(["copy", driver_corr, runtime_corr, 0, 0, base + 30 + 10 * offset,
                              base + 35 + 10 * offset, (24576, 512)[offset], 1, 8, 9, "d2d"])
            else:
                trace.extend([
                    ["kernel", driver_corr, 11, 101, base + 55, base + 70, 24, 1, 1, 128, 1, 1, 8, 9, "e323_same_symbol"],
                    ["kernel", runtime_corr, 11, 211, base + 70, base + 75, 1, 1, 1, 128, 1, 1, 8, 9, "e323_same_symbol"],
                ])
    control = [["mode", "control", 0], *common]
    return control, [["mode", "trace", 26], *common, *trace]


def encode(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def assess(control, trace):
    report = verify(decode(encode(control), False), decode(encode(trace), True))
    assert report["linked_runtime_operations"] == 24
    assert report["linked_source_nodes"] == report["linked_external_d2d_copies"] == 16


def main():
    assert fingerprint() == ENDPOINT
    control, trace = wires()
    assess(control, trace)
    Random(342).shuffle(trace)
    assess(control, trace)

    def mutate(rows, kind, index, value, check=lambda row: True):
        row = next(row for row in rows if row[0] == kind and check(row))
        row[index] = value

    def remove(rows, kind):
        rows.remove(next(row for row in rows if row[0] == kind))

    def duplicate(rows, kind):
        rows.append(next(row for row in rows if row[0] == kind)[:])

    def unlink_copy(rows):
        copy = next(row for row in rows if row[0] == "copy" and row[-1] == "d2d")
        copy[1:3] = [301, 0]

    rejects = {
        "missing-source-id": lambda rows: mutate(rows, "ids", 3, 0),
        "ambiguous-source-id": lambda rows: mutate(rows, "ids", 3, 211),
        "substituted-exec-id": lambda rows: mutate(rows, "kernel", 2, 13),
        "changed-source-node": lambda rows: mutate(rows, "kernel", 3, 302),
        "mislabelled-grid": lambda rows: mutate(rows, "kernel", 6, 48),
        "missing-kernel": lambda rows: remove(rows, "kernel"),
        "duplicated-kernel": lambda rows: duplicate(rows, "kernel"),
        "duplicate-op-callback": lambda rows: duplicate(rows, "callback"),
        "wrong-runtime-api": lambda rows: mutate(rows, "callback", 4, "cudaDeviceSynchronize"),
        "mirrored-runtime-correlation": lambda rows: mutate(rows, "callback", 3, 102),
        "missing-external-link": lambda rows: remove(rows, "external"),
        "duplicate-external-link": lambda rows: duplicate(rows, "external"),
        "dropped-record": lambda rows: mutate(rows, "loss", 1, 1),
        "callback-decode-error": lambda rows: mutate(rows, "loss", 2, 1),
        "no-delivered-buffer": lambda rows: mutate(rows, "loss", 3, 0),
        "fake-endpoint": lambda rows: mutate(rows, "endpoint", 3, "0" * 16),
        "no-scope-copy": unlink_copy,
        "mirror-staging-correlation": lambda rows: mutate(rows, "copy", 2, 105, lambda row: row[-1] == "d2d"),
        "coalesced-copy": lambda rows: mutate(rows, "copy", 8, 2, lambda row: row[-1] == "d2d"),
        "wrong-copy-lineage": lambda rows: mutate(rows, "copy", 3, 11, lambda row: row[-1] == "d2d"),
        "missing-timestamp": lambda rows: mutate(rows, "kernel", 4, 0),
        "impossible-causal-order": lambda rows: mutate(rows, "kernel", 5, 1071, lambda row: row[3] == 101),
        "wrong-cupti-abi": lambda rows: mutate(rows, "mode", 2, 25),
        "crossed-control": lambda rows: mutate(rows, "mode", 1, "control"),
    }
    for label, edit in rejects.items():
        control, trace = wires()
        edit(trace)
        try:
            assess(control, trace)
        except Stop:
            continue
        raise AssertionError(f"accepted mutation: {label}")
    print(f"Exact generated endpoint {ENDPOINT}; 2 accepted variants; {len(rejects)} isolated mutations rejected.")


if __name__ == "__main__":
    main()
