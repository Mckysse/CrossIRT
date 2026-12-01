# Parser and Validation Notes

The parser accepts direct JSON or a JSON object extracted from fenced text, validates required keys, enforces allowed categories per task, checks `score` and `confidence` are in [0,1], and verifies that `evidence_quote` appears in the shown evidence snippet using a substring/loose span check.
