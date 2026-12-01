#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def _sigm(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def generate_synthetic_workspace(work_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    models = [
        ("qwen3-max", "Alibaba Qwen"),
        ("qwen3.5-plus", "Alibaba Qwen"),
        ("qwen3.5-flash", "Alibaba Qwen"),
        ("anthropic-claude-4.8", "Anthropic Claude"),
        ("anthropic-claude-4.7", "Anthropic Claude"),
        ("anthropic-claude-sonnet-4.6", "Anthropic Claude"),
        ("GPT-5.2", "OpenAI GPT"),
        ("GPT-5.5", "OpenAI GPT"),
        ("GPT-5", "OpenAI GPT"),
        ("DeepSeek-v4-Pro", "DeepSeek"),
        ("DeepSeek-v4-Flash", "DeepSeek"),
        ("DeepSeek-Reasoner", "DeepSeek"),
    ]
    benchmarks = ["T1_ToolSandbox", "T2_tau2", "T8_BFCL", "W1_Mind2Web"]

    work_dir.mkdir(parents=True, exist_ok=True)
    with open(work_dir / "model_panel.csv", "w", encoding="utf-8") as f:
        f.write("model_id,family,coverage_role\n")
        for mid, fam in models:
            f.write(f"{mid},{fam},dense_anchor\n")

    theta = {mid: rng.normal(0.0, 1.0, size=3) for mid, _ in models}
    master_rows = []

    for b_idx, bench in enumerate(benchmarks):
        b_shift = rng.normal(0.0, 0.8, size=12)
        for mid, fam in models:
            cell_dir = work_dir / "trajectories" / bench / mid
            cell_dir.mkdir(parents=True, exist_ok=True)
            th = theta[mid]
            traj_rows = []
            for t_i in range(12):
                tid = f"{bench}_task_{t_i:02d}"
                diff = float(b_shift[t_i])
                p_schema = _sigm(1.4 * th[0] - 0.5 * diff)
                p_exec = _sigm(1.4 * th[1] - 0.5 * diff)
                p_state = _sigm(1.4 * th[2] - 0.5 * diff)

                s_schema = float(rng.binomial(1, p_schema))
                s_exec = float(rng.binomial(1, p_exec))
                s_state = float(rng.binomial(1, p_state))
                final_sc = float(s_schema * s_exec * s_state)
                noisy_native = float(np.clip(0.25 * final_sc + 0.75 * rng.uniform(0.0, 1.0), 0.0, 1.0))

                rec = {
                    "task_id": tid,
                    "trial": 0,
                    "score01": final_sc,
                    "native_metrics": {"progress_rate": noisy_native},
                    "messages": [
                        {"role": "user", "content": f"Execute synthetic task {tid}."},
                        {"role": "assistant", "content": f"Planned steps for {tid} without naming any model."},
                    ],
                    "steps": [
                        {
                            "event_type": "step_observation",
                            "thought": "step check",
                            "state": {"func_match": s_schema, "action_exec": s_exec, "state_ground": s_state},
                        }
                    ],
                }
                traj_rows.append(rec)
                master_rows.append({"benchmark": bench, "marker": mid, "family": fam, "task_id": tid, "trial": 0, "score01": final_sc})

            with open(cell_dir / "trajectories.jsonl", "w", encoding="utf-8") as f:
                for r in traj_rows:
                    f.write(json.dumps(r) + "\n")

    with open(work_dir / "clean_master.jsonl", "w", encoding="utf-8") as f:
        for r in master_rows:
            f.write(json.dumps(r) + "\n")


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="/tmp/crossirt_quickstart_demo")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    wdir = Path(args.work_dir).resolve()
    generate_synthetic_workspace(wdir)

    py = sys.executable
    _run([py, str(repo / "scripts/reconstruction/02_extract_raw_events.py"), "--trace_root", str(wdir / "trajectories"), "--output", str(wdir)])
    _run([py, str(repo / "scripts/reconstruction/03_build_candidate_items.py"), "--raw_events", str(wdir / "raw_events/raw_event_table.parquet"), "--output", str(wdir)])
    _run([py, str(repo / "scripts/reconstruction/04_prepare_judge_queue.py"), "--candidate_items", str(wdir / "item_bank/candidate_process_items.parquet"), "--output", str(wdir)])
    _run([py, str(repo / "scripts/reconstruction/06_merge_process_item_bank.py"), "--candidate_items", str(wdir / "item_bank/candidate_process_items.parquet"), "--deterministic_only", "--output", str(wdir)])

    items_pq = str(wdir / "item_bank/process_items_merged.parquet")
    master_jl = str(wdir / "clean_master.jsonl")
    panel_csv = str(wdir / "model_panel.csv")

    _run([py, str(repo / "scripts/fixed_crossirt/07_run_local_validity.py"), "--process_items", items_pq, "--clean_master", master_jl, "--model_panel", panel_csv, "--output", str(wdir)])
    _run([py, str(repo / "scripts/fixed_crossirt/08_run_transfer_audit.py"), "--process_items", items_pq, "--clean_master", master_jl, "--model_panel", panel_csv, "--n_boot", "100", "--run_robustness", "--output", str(wdir)])
    _run([py, str(repo / "scripts/fixed_crossirt/09_run_source_item_heldout.py"), "--process_items", items_pq, "--clean_master", master_jl, "--output", str(wdir)])

    long_pq = str(wdir / "neural_inputs/process_long.parquet")
    fpanel = str(wdir / "metadata/feature_panel.csv")
    _run([py, str(repo / "scripts/learned_irt/10_adapt_item_bank_to_long.py"), "--process_items", items_pq, "--output_long", long_pq, "--output_audit", str(wdir / "neural_inputs/source_audit.csv")])
    _run([py, str(repo / "scripts/learned_irt/11_build_neural_irt_tensors.py"), "--process_long", long_pq, "--feature_panel", fpanel, "--output", str(wdir)])

    for arch in ("neural_2pl", "neural_mirt"):
        _run([
            py, str(repo / "scripts/learned_irt/12_train_neural_process_irt.py"),
            "--tensor_dir", str(wdir / "neural_tensors"),
            "--target_benchmark", "W1_Mind2Web",
            "--architecture", arch,
            "--process_source_type", "np2_hard_anchor",
            "--epochs", "10",
            "--device", "cpu",
            "--output", str(wdir),
        ])
        _run([
            py, str(repo / "scripts/learned_irt/13_run_neural_transfer.py"),
            "--measurement_dir", str(wdir / "neural_measurement"),
            "--feature_panel", fpanel,
            "--target_benchmark", "W1_Mind2Web",
            "--architecture", arch,
            "--process_source_type", "np2_hard_anchor",
            "--target_type", "new_process",
            "--eval_mode", "lomo",
            "--output", str(wdir),
        ])
    _run([py, str(repo / "scripts/learned_irt/14_summarize_neural_irt.py"), "--result_dir", str(wdir)])
    print(f"[demo] End-to-end verification completed in {wdir}", flush=True)


if __name__ == "__main__":
    main()
