"""Strict E437/E419 input identities shared by the lexical, fit and blind rank stages."""
from pathlib import Path
import stat

from e424_io import digest, encode, need, pin, read_bytes, stable_json


HERE = Path(__file__).resolve().parent
PROTOCOL = "9bba84b47650fd961221c2b1019bf29959123610a334dca6e312b214e09a5fe1"
E437 = "kam-multirc-owner-blind-e437-v1"
E437_LABELS = "kam-multirc-owner-support-ordinals-e437-v1"
E437_PROTOCOL = "a8aa526a71f5f600cb52544454a1893a4f532bba8b85e66f80d0da17ddf87ceb"
E437_STAGE = "2f00152c851ab71ae07fded78081e7923f650daea4f492764886569f5bfdc0ce"
E435 = "4ee9b55c00b3403edc5dce545a7440140f23206b396a92499e796001b920718c"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
E5_TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
LEXICAL = "kam-multirc-e441-original-sentence-bm25-v1"
RANK_STUDY = "kam-multirc-e441-residual-ranked-v1"
SCOPES = {"fit": (297, 2466), "tuning": (95, 779), "official-development": (54, 108), "official-test": (79, 158)}
TRAIN = {"fit", "tuning"}
HELD = {"official-development", "official-test"}
CAP = 128 * 1024**2
TOKENS_ROSTER = {"tokens.private.npz", "token-receipt.safe.json"}
FEATURE_ROSTER = {"features.private.npz", "encoding.safe.json"}
LEXICAL_ROSTER = {"lexical.private.npz", "lexical-receipt.safe.json"}
LABEL_ROSTER = {"role-labels.private.jsonl", "owner-labels.safe.json"}


def safe(path, want):
    return stable_json(read_bytes(path, want, 2 * 1024**2, private=False))


def ensure_dir(path, roster):
    st = path.stat(follow_symlinks=False)
    need(path.is_absolute() and path == path.resolve() and stat.S_ISDIR(st.st_mode) and st.st_uid == __import__("os").geteuid()
         and stat.S_IMODE(st.st_mode) == 0o700 and {x.name for x in path.iterdir()} == roster, "physical-role-roster")


def handoff(path, wanted):
    x = safe(path, wanted)
    need(type(x) is dict and x["study"] == E437 and x["protocol_sha256"] == E437_PROTOCOL
         and x["stage_sha256"] == E437_STAGE and x["source_census_sha256"] == E435
         and x["exact_e435_census_replayed"] is True and x["held_roles_merged"] is False
         and x["test_admits_independent_80_component_claim"] is False
         and x["pooled_descriptive_components_only"] == 133 and x["model_or_predictions_opened"] is False
         and set(x["roles"]) == set(SCOPES) and set(x["support_pins"]) == set(SCOPES), "exact-multirc-handoff-role")
    for role, (g, q) in SCOPES.items():
        rec = x["roles"][role]
        need((rec["components"], rec["questions"]) == (g, q) and 0 < rec["documents"] <= q
             and pin(rec["blind_sha256"]) and type(rec["candidate_instances"]) is int
             and q <= rec["candidate_instances"] <= q * 4096
             and rec["twins"] == (g if role in HELD else 0), "exact-multirc-source-denominator")
    return x


def token_metadata(role, folder, token_pin, source, source_pin):
    ensure_dir(folder, TOKENS_ROSTER)
    t = safe(folder / "token-receipt.safe.json", token_pin)
    axis = source["roles"][role]
    need(t["study"] == E437 and t["role"] == role and t["protocol_sha256"] == E437_PROTOCOL
         and t["source_safe_sha256"] == source_pin and t["e435_source_census_sha256"] == E435
         and t["blind_input_sha256"] == axis["blind_sha256"]
         and t["questions"] == axis["questions"] and t["candidate_instances"] == axis["candidate_instances"]
         and t["table_rows"] == 0 and t["encoder_revision"] == E5_REVISION
         and t["tokenizer_sha256"] == E5_TOKENIZER and t["long_input_policy_sha256"] == E5_POLICY
         and t["source_archive_opened_by_token_process"] is False
         and t["gold_or_model_scores_opened"] is False and t["no_truncation"] is True
         and pin(t["tokens_sha256"]), "exact-e437-blind-token-receipt")
    return t
