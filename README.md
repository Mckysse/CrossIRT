<div align="center">

# CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-7%20Agent%20Suites-0F766E)](configs/benchmarks.yaml)
[![Model Panel](https://img.shields.io/badge/Models-48%20Markers%20%2F%2013%20Families-4F46E5)](schemas/model_panel.csv)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[**What CrossIRT Measures**](#what-crossirt-does) · [**Quick Start**](#1-installation--quick-start) · [**Use Your Own Trajectories**](#2-audit-your-own-existing-trajectories-rollout-free) · [**Full Pipeline Guide**](#3-end-to-end-pipeline-from-upstream-benchmarks) · [**Input/Output Formats**](#4-data-formats--output-files) · [**Repo Structure**](#5-repository-structure) · [**Tests**](#6-tests--release-check) · [**Citation**](#citation)

</div>

## What CrossIRT Does

Agent benchmarks evaluate diverse interaction regimes—tool execution, policy-constrained dialogue, web navigation, API workflows, and rubric-graded responses—causing isolated final-score leaderboards to shift sharply from one benchmark to another.

<p align="center">
  <img src="assets/fig1_leaderboard_fragmentation.png" width="72%" alt="Fragmented Model Rankings Across Agent Benchmarks" />
  <br />
  <sub><b>Leaderboard fragmentation across agent benchmarks</b> (<a href="assets/pdf/final_rank_trajectory_ladder.pdf">Vector PDF</a>): Each line tracks one model across seven agent benchmarks. Isolated final scores capture benchmark-specific success, leaving open which measured signals remain informative when the evaluation regime changes.</sub>
</p>

**CrossIRT** provides an Item Response Theory (IRT) measurement framework to answer a core evaluation design question: **which signals extracted from agent benchmarks are meaningful locally and remain predictive across heterogeneous evaluation regimes?**

1. **Common-Respondent Linking**: Models evaluated across multiple benchmarks serve as shared respondents linking otherwise incompatible benchmark test forms—requiring no shared tasks or identical scoring scales.
2. **Rollout-Free Process Reconstruction**: Rather than relying solely on aggregate final scores, CrossIRT parses existing agent trajectories and scoring artifacts into fine-grained process observations (`D1`–`D7` deterministic checks + optional outcome-blinded dual-judge annotations), while strictly quarantining final-outcome aliases (`quarantine_final`).
3. **Two-Gate Validity Audit**: Every candidate signal family (`Final`, `Native Process`, `Reconstructed Process`, or custom user-defined representations) is audited through two complementary gates—both under fixed out-of-fold Ridge linking and learned item-level Neural Process IRT (`1PL`, `2PL`, `Item-Feature 2PL`, `MIRT`, `Monotone NCDM`):
   - **Gate 1 — Local Criterion Validity**: Does the signal observed on benchmark $b$ recover held-out models' official success on benchmark $b$?
   - **Gate 2 — Cross-Benchmark Transfer Validity**: Do signals observed on source benchmarks $\mathcal{B} \setminus \{t\}$ predict held-out models' masked behavior on an unseen target benchmark $t$?

> [!NOTE]
> **Scope.** This repository provides the complete CrossIRT measurement codebase (`00`–`14`), sanitized frozen $48\times 7$ scored response artifacts (`artifacts/frozen_panel/`), frozen task IDs (`data_ids/`), and schemas (`schemas/`). Upstream benchmark datasets are fetched via `00_setup_benchmarks.py`, and LLM APIs connect through an external adapter (`docs/backend.md`) without storing endpoints or credentials in the repo.

---

## 1. Installation & Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Reproduce Paper Tables from Frozen Scored Artifacts (CPU Only, < 30s)

[`artifacts/frozen_panel/`](artifacts/frozen_panel/README.md) ships the sanitized $48\times 7$ official outcome scores and the `946,667`-row staged process item bank using the 48 publication display markers in [`schemas/model_panel.csv`](schemas/model_panel.csv). Run:

```bash
python scripts/reproduce_paper_tables.py
```

to regenerate Paper Tables 4–6 (Gate 1 local validity, Gate 2 $3\times 3$ transfer matrix, reconstruction ablations) and the Supplement S6 robustness checks (`Dense-13` identical-item anchors, task-difficulty centering, `LOFO`, nested Ridge selection, and judge-family exclusion).

### Run Offline End-to-End Smoke Test (CPU Only, < 30s)

`scripts/demo_quickstart.py` generates synthetic multi-benchmark trajectories for 12 markers from [`schemas/model_panel.csv`](schemas/model_panel.csv) and executes **Stages 2–4 end-to-end** (event extraction $\rightarrow$ deterministic `D1`–`D7` reconstruction & quarantine $\rightarrow$ Gate 1 & Gate 2 Ridge audits $\rightarrow$ Neural Process IRT training & transfer) with zero network calls or API credentials:

```bash
python scripts/demo_quickstart.py --work_dir /tmp/crossirt_demo
```

After completion, inspect the generated outputs under `/tmp/crossirt_demo/`:
- `/tmp/crossirt_demo/item_bank/process_items_merged.parquet` — reconstructed & quarantined item bank
- `/tmp/crossirt_demo/validation/local_validity_summary.csv` — Gate 1 (`LOMO` & `LOFO`) summary
- `/tmp/crossirt_demo/transfer/process_transfer_summary.csv` — Gate 2 source-by-target transfer matrix
- `/tmp/crossirt_demo/transfer/transfer_inference_stats.json` — exact sign-flip $p$-value & family-cluster bootstrap CIs
- `/tmp/crossirt_demo/transfer/neural_irt_summary.csv` — learned Neural Process IRT transfer metrics

---

## 2. Audit Your Own Existing Trajectories (Rollout-Free)

CrossIRT's core workflow operates **directly on existing trajectory logs without new LLM rollouts**. Prepare a workspace directory (e.g., `my_workspace/`) with three inputs:

1. **`my_workspace/model_panel.csv`** — maps each `model_id` to its `family` (used for Leave-One-Family-Out `LOFO` and family-cluster bootstrap; see [`schemas/model_panel.csv`](schemas/model_panel.csv) for the 48-marker publication panel):
   ```csv
   model_id,family,coverage_role
   qwen3-max,Alibaba Qwen,dense_anchor
   GPT-5.2,OpenAI GPT,dense_anchor
   anthropic-claude-4.8,Anthropic Claude,dense_anchor
   ```
2. **`my_workspace/clean_master.jsonl`** — one JSON line per `(benchmark, marker, task_id, trial)` with normalized official outcome `score01` $\in [0, 1]$:
   ```json
   {"benchmark": "T8_BFCL", "marker": "qwen3-max", "family": "Alibaba Qwen", "task_id": "exec_01", "trial": 0, "score01": 1.0}
   ```
3. **`my_workspace/trajectories/<benchmark>/<model_id>/*.jsonl`** — raw per-task trajectory records containing any combination of OpenAI-style `messages` / `tool_calls`, `steps`, `rubric_results`, `native_metrics`, or `process_checks`:
   ```json
   {
     "task_id": "exec_01",
     "trial": 0,
     "score01": 1.0,
     "native_metrics": {"progress_rate": 0.75},
     "messages": [
       {"role": "user", "content": "Find order 104"},
       {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_order", "arguments": "{\"id\": \"104\"}"}}]}
     ],
     "steps": [{"event_type": "step_observation", "state": {"func_match": 1.0, "action_exec": 1.0, "state_ground": 1.0}}]
   }
   ```

Then run deterministic reconstruction + Gate 1 & Gate 2 audits directly:

```bash
# 1) Extract normalized events & build deterministic D1-D7 process items (with automatic final-score quarantine)
python scripts/reconstruction/02_extract_raw_events.py --trace_root my_workspace/trajectories --output my_workspace
python scripts/reconstruction/03_build_candidate_items.py --raw_events my_workspace/raw_events/raw_event_table.parquet --output my_workspace
python scripts/reconstruction/06_merge_process_item_bank.py \
  --candidate_items my_workspace/item_bank/candidate_process_items.parquet \
  --deterministic_only --output my_workspace

# 2) Run Gate 1 (local validity) and Gate 2 (cross-benchmark masked transfer)
python scripts/fixed_crossirt/07_run_local_validity.py \
  --process_items my_workspace/item_bank/process_items_merged.parquet \
  --clean_master my_workspace/clean_master.jsonl \
  --model_panel my_workspace/model_panel.csv --output my_workspace

python scripts/fixed_crossirt/08_run_transfer_audit.py \
  --process_items my_workspace/item_bank/process_items_merged.parquet \
  --clean_master my_workspace/clean_master.jsonl \
  --model_panel my_workspace/model_panel.csv \
  --n_boot 500 --run_robustness --output my_workspace
```

---

## 3. End-to-End Pipeline from Upstream Benchmarks

### Stage 1: Model Adapter & Benchmark Rollouts (`00`–`01`)

1. **Configure models**: Copy `configs/models.example.yaml` to `configs/models.yaml` (git-ignored). Model IDs follow the 48 processed display markers in [`schemas/model_panel.csv`](schemas/model_panel.csv).
2. **Connect backend**: Either rely on standard `openai.OpenAI()` environment variables or set `export CROSSIRT_BACKEND=my_model_backend` to route requests through a custom Python module (full specification in [`docs/backend.md`](docs/backend.md)).
3. **Download upstream benchmarks & run rollouts**:

```bash
# Clone upstream repos into external_benchmarks/ and apply patches/
# Supported IDs: R1_HealthBench, T1_ToolSandbox, T2_tau2, T5_AgentBoard, T8_BFCL, T9_API-Bank, W1_Mind2Web
python scripts/rollout/00_setup_benchmarks.py \
  --dest_dir external_benchmarks \
  --benchmarks all \
  --download_hf

# Run rollouts on frozen task subsets (data_ids/*_ids.txt); use --benchmarks / --models / --max_tasks to subset
python scripts/rollout/01_run_rollouts.py \
  --models_config configs/models.yaml \
  --benchmarks_dir external_benchmarks \
  --benchmarks T8_BFCL,T2_tau2 \
  --models qwen3-max,GPT-5.2 \
  --max_tasks 20 \
  --output_dir workspace_runs
```

### Stage 2: Grounded Trajectory Reconstruction & Dual-Judge Annotation (`02`–`06`)

```bash
# Normalize raw traces into unified step/turn/evaluator events
python scripts/reconstruction/02_extract_raw_events.py \
  --trace_root workspace_runs/trajectories \
  --benchmarks all \
  --output workspace_runs

# Extract D1-D7 hard anchors, native_aux metrics, semantic candidates, and quarantine_final rows
python scripts/reconstruction/03_build_candidate_items.py \
  --raw_events workspace_runs/raw_events/raw_event_table.parquet \
  --output workspace_runs
```

Choose **one** of the two merge paths below:

- **Option A — Deterministic-Only Reconstruction (Zero LLM Judge Cost)**:
  ```bash
  python scripts/reconstruction/06_merge_process_item_bank.py \
    --candidate_items workspace_runs/item_bank/candidate_process_items.parquet \
    --deterministic_only \
    --output workspace_runs
  ```
- **Option B — Deterministic + Outcome-Blinded Dual LLM Judges**:
  ```bash
  # Scrubs model names & outcome scores into workspace_runs/judge_queue/*.queue.jsonl
  python scripts/reconstruction/04_prepare_judge_queue.py \
    --candidate_items workspace_runs/item_bank/candidate_process_items.parquet \
    --max_per_benchmark 2500 \
    --output workspace_runs

  # Queries primary & secondary judges via local OpenAI-compatible servers or CROSSIRT_BACKEND
  python scripts/reconstruction/05_run_llm_judge.py \
    --queue_dir workspace_runs/judge_queue \
    --primary_model Qwen/Qwen3.6-35B-A3B \
    --primary_endpoint http://127.0.0.1:8001/v1 \
    --secondary_model deepseek-ai/DeepSeek-V4-Flash \
    --secondary_endpoint http://127.0.0.1:8002/v1 \
    --concurrency 16 --resume \
    --output workspace_runs

  python scripts/reconstruction/06_merge_process_item_bank.py \
    --candidate_items workspace_runs/item_bank/candidate_process_items.parquet \
    --judge_dir workspace_runs/judge_outputs \
    --output workspace_runs
  ```

### Stage 3: Fixed CrossIRT Two-Gate Audit (`07`–`09`)

All imputation, in-fold mean centering (without variance scaling), constant-column filtering, and optional nested $\lambda$ selection are fit **strictly inside each outer training fold**.

```bash
# Gate 1: Within-benchmark local validity (LOMO + LOFO) & exports metadata/feature_panel.csv
python scripts/fixed_crossirt/07_run_local_validity.py \
  --process_items workspace_runs/item_bank/process_items_merged.parquet \
  --clean_master workspace_runs/clean_master.jsonl \
  --model_panel schemas/model_panel.csv \
  --alpha 0.1 \
  --output workspace_runs

# Gate 2: Cross-benchmark masked transfer (50% target item holdout), ablations & bootstrap
# Pass --run_robustness to additionally run nested-alpha, LOFO, Dense-13/Sparse-35, difficulty-centered, judge-exclusion, residualized, and 7x7 pairwise audits
python scripts/fixed_crossirt/08_run_transfer_audit.py \
  --process_items workspace_runs/item_bank/process_items_merged.parquet \
  --clean_master workspace_runs/clean_master.jsonl \
  --model_panel schemas/model_panel.csv \
  --alpha 0.1 --heldout_frac 0.5 --n_boot 500 --run_robustness \
  --output workspace_runs

# Within-benchmark split-half reliability & held-out source-item predictability
python scripts/fixed_crossirt/09_run_source_item_heldout.py \
  --process_items workspace_runs/item_bank/process_items_merged.parquet \
  --clean_master workspace_runs/clean_master.jsonl \
  --train_frac 0.5 --output workspace_runs
```

### Stage 4: Learned Neural Process IRT (`10`–`14`)

Trains item-level neural measurement models (`neural_1pl`, `neural_2pl`, `item_feature_2pl`, `neural_mirt`, `ncdm_monotone`) on source benchmarks $\mathcal{B} \setminus \{t\}$ and evaluates held-out target transfer:

```bash
# 1) Convert merged item bank into long-format response table & indexed tensors
python scripts/learned_irt/10_adapt_item_bank_to_long.py \
  --process_items workspace_runs/item_bank/process_items_merged.parquet \
  --output_long workspace_runs/neural_inputs/process_long.parquet \
  --output_audit workspace_runs/neural_inputs/source_audit.csv

python scripts/learned_irt/11_build_neural_irt_tensors.py \
  --process_long workspace_runs/neural_inputs/process_long.parquet \
  --feature_panel workspace_runs/metadata/feature_panel.csv \
  --split_seeds 20260724 --train_frac 0.6 --valid_frac 0.2 \
  --output workspace_runs

# 2) Train IRT architectures & evaluate LOMO/LOFO transfer on any target benchmark
# --process_source_type choices: old_native, np2_hard_anchor, np2_semantic_blinded, np2_hard_plus_semantic, np2_family_profile
for arch in neural_1pl neural_2pl item_feature_2pl neural_mirt ncdm_monotone; do
  python scripts/learned_irt/12_train_neural_process_irt.py \
    --tensor_dir workspace_runs/neural_tensors \
    --target_benchmark W1_Mind2Web \
    --architecture "${arch}" \
    --process_source_type np2_hard_plus_semantic \
    --epochs 30 --device auto \
    --output workspace_runs

  python scripts/learned_irt/13_run_neural_transfer.py \
    --measurement_dir workspace_runs/neural_measurement \
    --feature_panel workspace_runs/metadata/feature_panel.csv \
    --target_benchmark W1_Mind2Web \
    --architecture "${arch}" \
    --process_source_type np2_hard_plus_semantic \
    --target_type new_process \
    --eval_mode lomo \
    --output workspace_runs
done

# 3) Aggregate validation metrics & non-oracle validation-selected transfer tables
python scripts/learned_irt/14_summarize_neural_irt.py --result_dir workspace_runs
```

---

## 4. Data Formats & Output Files

### Key Item Classes in `item_bank/process_items_merged.parquet`

| `item_class` | `leakage_risk` | Description | Used In |
| :--- | :--- | :--- | :--- |
| `hard_anchor` | `ok` | Deterministic `D1`–`D7` checks (schema, tool choice, execution, DB/DOM state, constraints) | `recon_det`, `reconstructed_process` |
| `semantic_blinded` | `ok` | Outcome-blinded dual-judge process labels verified against `schemas/semantic_judge_schema.json` | `sem_only`, `reconstructed_process` |
| `native_aux` | `ok` | Benchmark-released intermediate metrics (`schemas/native_process_schema.csv`) | `native_process` |
| `quarantine_final` | `quarantine_final` | Final-outcome aliases (`reward`, `score01`, `overall_similarity`, `valid`, etc.; `schemas/quarantine_schema.csv`) | Excluded from all process features |

### Primary Output Artifacts (`<output>/`)

| Path | Produced By | Contents |
| :--- | :--- | :--- |
| `validation/local_validity_by_benchmark.csv` | `07_run_local_validity.py` | Per-benchmark Gate 1 MSE, Spearman $\rho$, Pairwise Acc. (`LOMO`) |
| `validation/local_validity_lofo.csv` | `07_run_local_validity.py` | Per-benchmark Gate 1 Leave-One-Family-Out (`LOFO`) results |
| `transfer/process_transfer_summary.csv` | `08_run_transfer_audit.py` | Macro-averaged Gate 2 source-family $\times$ target-family transfer table |
| `transfer/process_transfer_edges.csv` | `08_run_transfer_audit.py` | Per-target-benchmark Gate 2 transfer metrics across all signal variants |
| `transfer/transfer_inference_stats.json` | `08_run_transfer_audit.py` | Exact target-level sign-flip test $p$-values, subset controls & family-cluster bootstrap CIs |
| `validation/source_item_heldout_summary.csv` | `09_run_source_item_heldout.py` | Split-half rank reliability & held-out source-item prediction metrics |
| `transfer/neural_irt_validation_selected.csv` | `14_summarize_neural_irt.py` | Validation-selected Neural Process IRT transfer results ($R^2$, RMSE, $\rho$) |

---

## 5. Repository Structure

```text
CrossIRT/
├── artifacts/frozen_panel/          # Sanitized 48x7 official scores & 946,667-row process item bank
├── assets/                          # Figure 1 leaderboard fragmentation plot (PNG + vector PDF)
├── configs/
│   ├── benchmarks.yaml              # Upstream benchmark URLs, paths, patches & subset ID manifests
│   └── models.example.yaml          # Model config template using Supplementary Table 3 markers
├── data_ids/                        # Frozen task/sample IDs for all 7 benchmarks
├── docs/backend.md                  # Pluggable external LLM adapter specification (CROSSIRT_BACKEND)
├── examples/                        # Anonymized schema examples of native, reconstructed & quarantined items
├── patches/                         # Upstream compatibility patches (ToolSandbox, tau2, Mind2Web)
├── prompts/                         # Outcome-blinded semantic judge prompt & parser rules
├── schemas/                         # 48-marker panel, native/reconstructed/quarantine & judge JSON schemas
├── scripts/
│   ├── rollout/                     # 00_setup_benchmarks.py, 01_run_rollouts.py, _model_adapter.py
│   ├── reconstruction/              # 02_extract_raw_events.py .. 06_merge_process_item_bank.py
│   ├── fixed_crossirt/              # _crossirt_core.py, 07_run_local_validity.py .. 09_run_source_item_heldout.py
│   ├── learned_irt/                 # 10_adapt_item_bank_to_long.py .. 14_summarize_neural_irt.py
│   ├── reproduce_paper_tables.py    # One-command reproduction of Paper Tables 4–6 & robustness checks
│   ├── demo_quickstart.py           # Offline CPU end-to-end smoke test
│   └── check_release.py             # Release hygiene & confidentiality scanner
├── tests/test_pipeline.py           # Offline unit tests
├── LICENSE                          # Apache-2.0
├── LICENSES_AND_DATA_SOURCES.md     # Upstream benchmark & open-weight judge license notes
└── requirements.txt
```

---

## 6. Tests & Release Check

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

---

## Citation

```bibtex
@inproceedings{chen2027crossirt,
  title     = {CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals},
  author    = {Chen, Beiduo and Chen, Muxi and Zhao, Chenchen and Yang, Cheng and Deng, Hexuan and Zhu, Geyuan and Zhu, Sa and Yang, Haolin and Zhang, Zhaohua and Huang, Yutao and Jiang, Tianwen and Zhuo, Jianhuan and Xiao, Qiuyong and Zhang, Jihong and Plank, Barbara},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Licensed under [Apache-2.0](LICENSE). Upstream benchmarks and open-weight judge models remain subject to their respective licenses listed in [`LICENSES_AND_DATA_SOURCES.md`](LICENSES_AND_DATA_SOURCES.md).
