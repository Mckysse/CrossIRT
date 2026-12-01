#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _model_adapter import ModelAdapterClient, ModelSpec, load_model_specs


def _read_subset_ids(ids_file: Path, max_tasks: int | None = None) -> list[str]:
    if not ids_file.exists():
        return []
    ids = [ln.strip() for ln in ids_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return ids[:max_tasks] if max_tasks else ids


def _append_master(master_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    master_path.parent.mkdir(parents=True, exist_ok=True)
    with open(master_path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_trajectory(out_dir: Path, task_id: str, record: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "trajectories.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"task_id": task_id, **record}, ensure_ascii=False) + "\n")


def run_healthbench(spec: ModelSpec, bench_dir: Path, subset_ids: list[str], out_dir: Path, grader_cfg: dict | None) -> list[dict[str, Any]]:
    data_files = list((bench_dir / "data").glob("*.jsonl")) + list((bench_dir / "healthbench_data").glob("*.jsonl"))
    if not data_files:
        raise FileNotFoundError(f"No HealthBench JSONL found under {bench_dir}")
    wanted = set(subset_ids)
    client = ModelAdapterClient(spec, trace_log=out_dir / "raw_calls.jsonl", purpose="rollout")
    grader_client = None
    if grader_cfg and grader_cfg.get("model"):
        g_spec = ModelSpec(
            model_id="healthbench_grader",
            family="grader",
            invoke_model=str(grader_cfg["model"]),
            temperature=0.0,
            max_tokens=int(grader_cfg.get("max_tokens", 512)),
        )
        grader_client = ModelAdapterClient(g_spec, purpose="grader")

    master_rows: list[dict[str, Any]] = []
    with open(data_files[0], encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tid = str(row.get("prompt_id") or row.get("id") or "")
            if wanted and tid not in wanted:
                continue
            messages = row.get("prompt") or [{"role": "user", "content": str(row.get("question", ""))}]
            resp = client.chat(messages=messages, meta={"benchmark": "R1_HealthBench", "task_id": tid})
            answer = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            rubrics = row.get("rubrics") or []
            rubric_results = []
            pos_pts = 0.0
            earned_pts = 0.0
            for idx, rub in enumerate(rubrics):
                pts = float(rub.get("points", 1.0))
                crit = str(rub.get("criterion", ""))
                tags = rub.get("tags") or []
                met = False
                if grader_client and crit:
                    g_prompt = [
                        {"role": "system", "content": 'Return JSON only: {"met": true/false}'},
                        {"role": "user", "content": f"Criterion: {crit}\n\nResponse:\n{answer[:4000]}"},
                    ]
                    try:
                        g_resp = grader_client.chat(messages=g_prompt, max_tokens=128)
                        g_txt = ((g_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "{}"
                        s, e = g_txt.find("{"), g_txt.rfind("}")
                        met = bool(json.loads(g_txt[s : e + 1]).get("met", False)) if s >= 0 and e > s else False
                    except Exception:
                        met = False
                if pts > 0:
                    pos_pts += pts
                    if met:
                        earned_pts += pts
                elif met:
                    earned_pts += pts
                rubric_results.append({"rubric_idx": idx, "points": pts, "met": int(met), "tags": tags})
            score01 = max(0.0, min(1.0, earned_pts / pos_pts)) if pos_pts > 0 else float(bool(answer.strip()))
            _write_trajectory(
                out_dir,
                tid,
                {
                    "benchmark": "R1_HealthBench",
                    "model_id": spec.model_id,
                    "score01": score01,
                    "messages": messages + [{"role": "assistant", "content": answer}],
                    "rubric_results": rubric_results,
                },
            )
            master_rows.append({"benchmark": "R1_HealthBench", "marker": spec.model_id, "model_id": spec.model_id, "family": spec.family, "task_id": tid, "trial": 0, "score01": score01})
    return master_rows


def run_cli_harness(benchmark: str, spec: ModelSpec, bench_dir: Path, subset_ids: list[str], out_dir: Path, user_sim: dict | None) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CROSSIRT_SUBSET_IDS=",".join(subset_ids))
    user_model = str((user_sim or {}).get("model", spec.invoke_model))
    if benchmark == "T1_ToolSandbox":
        cmd = [sys.executable, "-m", "tool_sandbox.cli", "--agent", spec.invoke_model, "--user", user_model, "--output_dir", str(out_dir)]
        cwd = bench_dir
    elif benchmark == "T2_tau2":
        cmd = ["tau2", "run", "--domain", "retail", "--agent-llm", spec.invoke_model, "--user-llm", user_model, "--save-to", str(out_dir / "tau2_retail.json")]
        cwd = bench_dir
    elif benchmark == "T5_AgentBoard":
        cmd = [sys.executable, "agentboard/eval_main.py", "--model", spec.invoke_model, "--log_path", str(out_dir)]
        cwd = bench_dir
    elif benchmark == "T8_BFCL":
        sub = bench_dir / "berkeley-function-call-leaderboard"
        cwd = sub if sub.exists() else bench_dir
        cmd = ["bfcl", "generate", "--model", spec.invoke_model, "--result-dir", str(out_dir / "result")]
    elif benchmark == "T9_API-Bank":
        sub = bench_dir / "api-bank"
        cwd = sub if sub.exists() else bench_dir
        cmd = [sys.executable, "evaluator.py", "--model", spec.invoke_model, "--output_dir", str(out_dir)]
    elif benchmark == "W1_Mind2Web":
        cmd = [sys.executable, "src/action_prediction/evaluate_llm.py", "--model", spec.invoke_model, "--output_dir", str(out_dir)]
        cwd = bench_dir
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    if benchmark == "T8_BFCL":
        subprocess.run(["bfcl", "evaluate", "--model", spec.invoke_model, "--result-dir", str(out_dir / "result"), "--score-dir", str(out_dir / "score")], cwd=str(cwd), env=env, check=True)
    return collect_master_from_traces(benchmark, spec, out_dir)


def collect_master_from_traces(benchmark: str, spec: ModelSpec, out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for jf in sorted(out_dir.rglob("*.jsonl")) + sorted(out_dir.rglob("*.json")):
        if jf.name == "raw_calls.jsonl":
            continue
        try:
            text = jf.read_text(encoding="utf-8").strip()
            if not text:
                continue
            items = [json.loads(text)] if text.startswith("{") or text.startswith("[") else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            if len(items) == 1 and isinstance(items[0], list):
                items = items[0]
        except Exception:
            continue
        for idx, obj in enumerate(items):
            if not isinstance(obj, dict):
                continue
            tid = str(obj.get("task_id") or obj.get("scenario_name") or obj.get("id") or obj.get("annotation_id") or f"{jf.stem}_{idx}")
            for key in ("score01", "reward", "overall_similarity", "milestone_similarity", "success", "valid", "step_acc", "score"):
                if key in obj and isinstance(obj[key], (int, float, bool)):
                    rows.append({
                        "benchmark": benchmark,
                        "marker": spec.model_id,
                        "model_id": spec.model_id,
                        "family": spec.family,
                        "task_id": tid,
                        "trial": int(obj.get("trial", 0) or 0),
                        "score01": float(max(0.0, min(1.0, float(obj[key])))),
                    })
                    break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_config", required=True)
    ap.add_argument("--benchmarks_config", default="configs/benchmarks.yaml")
    ap.add_argument("--benchmarks_dir", default="external_benchmarks")
    ap.add_argument("--benchmarks", default="all")
    ap.add_argument("--models", default="all")
    ap.add_argument("--max_tasks", type=int, default=None)
    ap.add_argument("--output_dir", default="workspace_runs")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    b_cfg = yaml.safe_load((repo_root / args.benchmarks_config).read_text(encoding="utf-8"))["benchmarks"]
    raw_m_cfg = yaml.safe_load(Path(args.models_config).read_text(encoding="utf-8")) or {}
    selected_models = None if args.models == "all" else {m.strip() for m in args.models.split(",") if m.strip()}
    specs = load_model_specs(args.models_config, selected_models)
    wanted_benches = list(b_cfg.keys()) if args.benchmarks == "all" else [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    out_root = Path(args.output_dir).resolve()
    master_path = out_root / "clean_master.jsonl"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "model_panel.csv", "w", encoding="utf-8") as f:
        f.write("model_id,family,coverage_role\n")
        for sp in specs:
            f.write(f"{sp.model_id},{sp.family},{sp.coverage_role}\n")

    for bench in wanted_benches:
        bspec = b_cfg[bench]
        bench_dir = Path(args.benchmarks_dir).resolve() / bspec["local_dir"]
        subset_ids = _read_subset_ids(repo_root / bspec["subset_ids"], args.max_tasks)
        for sp in specs:
            cell_dir = out_root / "trajectories" / bench / sp.model_id
            print(f"[rollout] {bench} :: {sp.model_id}", flush=True)
            if bench == "R1_HealthBench":
                rows = run_healthbench(sp, bench_dir, subset_ids, cell_dir, (raw_m_cfg.get("judges") or {}).get("primary"))
            else:
                rows = run_cli_harness(bench, sp, bench_dir, subset_ids, cell_dir, raw_m_cfg.get("user_simulator"))
            _append_master(master_path, rows)


if __name__ == "__main__":
    main()
