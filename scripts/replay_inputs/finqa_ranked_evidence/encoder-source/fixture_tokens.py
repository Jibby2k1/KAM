"""Verify generated duplicate carriers retain exact occurrences."""
from pathlib import Path
import sys
from project_tokens import initialize_tokenizer, project

tokenizer = initialize_tokenizer(Path(sys.argv[1]))
keys=[{"kind":"text","ordinal":0,"text":"the generated control","zone":"pre"},
      {"kind":"table","ordinal":1,"author_text":"the generated control","zone":"table",
       "corner":"","columns":["test"],"row_label":"generated","cells":["control"]}]
rows=[{"ordinal":i,"question":"What is the generated control?","candidates":keys} for i in range(2)]
arrays, note=project(rows, tokenizer, expected_rows=2, expected_candidates=4)
assert arrays["candidate_reference"].tolist()==[0,0,0,0]
assert arrays["candidate_kind"].tolist()==[0,1,0,1]
assert arrays["candidate_indptr"].tolist()==[0,2,4]
assert note["unique_query_tokens"]==note["unique_passage_tokens"]==1
assert note["gold_or_model_scores_opened"] is False
print("Exact occurrence mapping and generated duplicate views passed.")
