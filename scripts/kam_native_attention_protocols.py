"""Frozen schemas shared by native attention probes and CPU result readers."""

MASS_PROTOCOL = "kam-compact-prefix-evidence-mass-v1"
MASS_LAYERS = 32
MASS_GROUPS = ("bridge", "terminal", "support", "candidate", "added_reference")
MASS_MEASURES = ("dense_reference_mass", "dense_reference_mass_kept")
MASS_READERS = ("protected", "flash")

TAIL_PROTOCOL = "kam-native-response-tail-flash-v1"
TAIL_POLICY = "tail-32"
TAIL_READERS = ("protected", TAIL_POLICY, "flash")
TAIL_LAYOUTS = {"padded": ("compact-width-padding", "annotated"), "full": ("native-generation", "8192")}
TAIL_TIMING_QUESTIONS = 4
TAIL_TIMING_REPEATS = 4

WIDE_TAIL_PROTOCOL = "kam-native-response-wide-tail-flash-v1"
WIDE_TAIL_POLICY = "tail-256"
WIDE_TAIL_READERS = ("protected", TAIL_POLICY, WIDE_TAIL_POLICY, "flash")
WINDOW_PG19_PROTOCOL = "kam-response-window-pg19-v1"
