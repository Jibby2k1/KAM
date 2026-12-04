"""Check the real owner tokenizer adapter with invented WikiSQL prompts."""

from pathlib import Path
import sys

from fixture_paired_reader_render import invented, qualify_pair
from run_reader_geometry import ExactTokenizer


def main():
    model = Path(sys.argv[1]).resolve()
    tokenizer = ExactTokenizer(model / "tokenizer.json", model / "tokenizer_config.json")
    for selected_column in (0, 1):
        case = invented(answers=("Paris", "London"), selected_column=selected_column)
        result = qualify_pair(*case, tokenizer)
        assert result.answer_tokens_exchanged_exact and len(result.wire) == 8 and len(result.neutral_wire) == 4
    print("Actual pinned tokenizer adapter matched the two generated table layouts.")


if __name__ == "__main__":
    main()
