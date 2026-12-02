"""Source commitment for E428 projector, matcher and generated qualification."""

from pathlib import Path

from e424_io import need, stage_lock

HERE = Path(__file__).resolve().parent
PROSPECT_SHA = "8a7c6fb4b65b2e54db9ff3af91afd1350c6ec61b7aacb229c1538b88bd81197c"
MANIFEST = "E428_STAGE.sha256"
STAGE_FILES = {"PROSPECTIVE_E428.md", "e424_io.py", "e424_features.py", "export_finqa_role_labels.py",
               "e426_model.py", "project_e428_edges.py", "match_e428_pairs.py", "e428_stage.py",
               "e428_objective.py", "fixture_e428.py", "GENERATED_E428.safe.json", "HANDOFF_E428.md"}


def verify_stage(pinned):
    files = stage_lock(HERE, MANIFEST, pinned, STAGE_FILES)
    need(files["PROSPECTIVE_E428.md"] == PROSPECT_SHA, "e428-prospective-stage-binding")
