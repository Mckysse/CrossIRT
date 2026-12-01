# Semantic Judge Prompt Template

System prompt summary: The judge receives an anonymized agent-trajectory evidence snippet and evaluates one process-quality task. It must not infer model identity or use any benchmark pass/fail signal. It returns JSON only with `category`, `score`, `evidence_quote`, `confidence`, and `rationale`.

User prompt fields:
- `judge_task`
- `process_family`
- `event_type`
- `trajectory_role`
- anonymized evidence snippet

Allowed category sets and validation rules are in `schemas/semantic_judge_schema.json`.
