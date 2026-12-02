# Sanitized Frozen Panel Artifacts (`48 Models × 7 Benchmarks`)

This directory contains the de-identified, rollout-free scored response artifacts used to reproduce all fixed CrossIRT validity and robustness tables in the paper and technical supplement:

- **`process_items_merged.parquet`** (`946,667` staged process rows across 48 public model markers and 7 agent benchmarks):
  - `913,099` deterministic grounded rows (`818,215` benchmark-native intermediate checks with `score_source == "merged_step_node"` and `94,884` reconstructed hard-anchor observations with `score_source == "native"`),
  - `17,500` outcome-blinded dual-judge semantic rows (`score_source == "llm_judge_avg"`, including `16,793` doubly parser-valid pairs),
  - `16,068` quarantined outcome-like rows (`leakage_risk == "quarantine_final"`, excluded from all process predictors and targets).
- **`clean_master_48x7_scores.jsonl`** & **`per_model_benchmark_scores_48x7.csv`** (`336` model–benchmark cells, `0` missing cells):
  - Official normalized benchmark outcome scores $y_{m,b} \in [0, 1]$ averaged over each model's frozen evaluation subset.
- **`exact_sample_coverage_336_cells.csv`** (`336` cells):
  - Task and atomic-item denominators distinguishing the `13` dense calibration anchors (`is_anchor == 1`) from the `35` sparse expansion markers (`is_anchor == 0`).

All model identifiers follow the 48 publication display names in [`../../schemas/model_panel.csv`](../../schemas/model_panel.csv). Raw benchmark prompts, agent completions, and provider routing metadata are omitted.

## One-Command Reproduction

From the repository root:

```bash
python scripts/reproduce_paper_tables.py
```
