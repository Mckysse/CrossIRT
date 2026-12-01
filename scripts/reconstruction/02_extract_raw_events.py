#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd

BENCHMARKS = [
    "R1_HealthBench",
    "T1_ToolSandbox",
    "T2_tau2",
    "T5_AgentBoard",
    "T8_BFCL",
    "T9_API-Bank",
    "W1_Mind2Web",
]


def _eid(benchmark: str, model_id: str, task_id: str, trial: int, idx: int, etype: str) -> str:
    raw = f"{benchmark}|{model_id}|{task_id}|{trial}|{idx}|{etype}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_records(file_path: Path) -> list[dict[str, Any]]:
    txt = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not txt:
        return []
    if file_path.suffix == ".jsonl":
        out = []
        for ln in txt.splitlines():
            ln = ln.strip()
            if ln:
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        out.append(obj)
                except Exception:
                    continue
        return out
    try:
        parsed = json.loads(txt)
    except Exception:
        return []
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        if isinstance(parsed.get("simulations"), list):
            return [x for x in parsed["simulations"] if isinstance(x, dict)]
        return [parsed]
    return []


def _extract_record_events(benchmark: str, model_id: str, rec: dict[str, Any], source_rel: str, fallback_idx: int) -> list[dict[str, Any]]:
    task_id = str(
        rec.get("task_id")
        or rec.get("scenario_name")
        or rec.get("prompt_id")
        or rec.get("annotation_id")
        or rec.get("id")
        or f"task_{fallback_idx}"
    )
    trial = int(rec.get("trial", 0) or 0)
    rows: list[dict[str, Any]] = []
    seq = 0

    def emit(role: str, etype: str, text: str = "", tool_name: str = "", tool_args: Any = None, tool_out: str = "", state_ev: Any = None, native_ev: Any = None) -> None:
        nonlocal seq
        rows.append({
            "event_id": _eid(benchmark, model_id, task_id, trial, seq, etype),
            "benchmark": benchmark,
            "marker": model_id,
            "task_id": task_id,
            "trial": trial,
            "turn_idx": seq,
            "step_idx": seq,
            "role": role,
            "event_type": etype,
            "raw_text": (text or "")[:4000],
            "tool_name": str(tool_name or ""),
            "tool_args_json": json.dumps(tool_args, ensure_ascii=False) if tool_args is not None else "",
            "tool_output_summary": (tool_out or "")[:2000],
            "state_delta_or_env_obs": json.dumps(state_ev, ensure_ascii=False) if state_ev is not None else "",
            "native_eval_fields_json": json.dumps(native_ev, ensure_ascii=False) if native_ev is not None else "",
            "source_file": source_rel,
        })
        seq += 1

    for m in rec.get("messages") or rec.get("trajectory") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("sender") or "assistant")
        content = str(m.get("content") or "")
        tcalls = m.get("tool_calls") or []
        if tcalls and isinstance(tcalls, list):
            for tc in tcalls:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                emit(role, "tool_call", content, fn.get("name") or tc.get("name", ""), fn.get("arguments") or tc.get("arguments"))
        elif role == "tool":
            emit("tool", "tool_result", "", m.get("name", ""), None, content)
        else:
            emit(role, f"{role}_turn", content)

    for step in rec.get("steps") or rec.get("actions") or []:
        if isinstance(step, dict):
            emit(
                "agent",
                str(step.get("event_type") or "step_observation"),
                str(step.get("thought") or step.get("raw_text") or step.get("action") or ""),
                str(step.get("tool_name") or step.get("operation") or ""),
                step.get("arguments") or step.get("args"),
                str(step.get("observation") or ""),
                step.get("state") or step.get("checks"),
                step.get("metrics") or step.get("scores"),
            )

    for ms in rec.get("milestones") or []:
        if isinstance(ms, dict):
            emit("evaluator", "milestone_check", str(ms.get("name", "")), "", None, "", None, ms)
    for mf in rec.get("minefields") or []:
        if isinstance(mf, dict):
            emit("evaluator", "minefield_check", str(mf.get("name", "")), "", None, "", None, mf)
    for rb in rec.get("rubric_results") or []:
        if isinstance(rb, dict):
            emit("evaluator", "rubric_check", f"rubric_{rb.get('rubric_idx', 0)}", "", None, "", None, rb)
    if isinstance(rec.get("reward_info"), dict):
        emit("evaluator", "tau2_reward_info", "", "", None, "", rec["reward_info"].get("state"), rec["reward_info"])

    native_summary = {
        k: rec[k]
        for k in (
            "score01", "reward", "success", "overall_score", "overall_similarity",
            "milestone_similarity", "minefield_similarity", "progress_rate", "grounding_accuracy",
            "api_call_acc", "response_rouge", "element_acc", "operation_f1", "step_acc", "task_sr",
            "valid", "ast_submetrics", "native_metrics", "process_checks",
        )
        if k in rec
    }
    if native_summary:
        emit("evaluator", "task_eval_summary", str(rec.get("response") or ""), "", None, "", None, native_summary)

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace_root", required=True)
    ap.add_argument("--model_list", default=None)
    ap.add_argument("--benchmarks", default="all")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    trace_root = Path(args.trace_root).resolve()
    out_root = Path(args.output).resolve()
    (out_root / "raw_events").mkdir(parents=True, exist_ok=True)
    (out_root / "metadata").mkdir(parents=True, exist_ok=True)

    allowed_models = None
    if args.model_list and Path(args.model_list).exists():
        lines = [ln.strip() for ln in Path(args.model_list).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        if lines and "," in lines[0] and "model_id" in lines[0]:
            allowed_models = set(pd.read_csv(args.model_list)["model_id"].astype(str))
        else:
            allowed_models = set(lines)

    wanted_benches = None if args.benchmarks == "all" else {b.strip() for b in args.benchmarks.split(",") if b.strip()}
    all_rows: list[dict[str, Any]] = []

    for bench_dir in sorted(p for p in trace_root.iterdir() if p.is_dir()):
        bench = bench_dir.name
        if wanted_benches and bench not in wanted_benches:
            continue
        for model_dir in sorted(p for p in bench_dir.iterdir() if p.is_dir()):
            model_id = model_dir.name
            if allowed_models and model_id not in allowed_models:
                continue
            files = [p for p in sorted(model_dir.rglob("*")) if p.is_file() and p.suffix in {".json", ".jsonl"} and p.name != "calls.jsonl"]
            for fp in files:
                rel = str(fp.relative_to(trace_root))
                for idx, rec in enumerate(_load_records(fp)):
                    all_rows.extend(_extract_record_events(bench, model_id, rec, rel, idx))

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise SystemExit(f"No trajectory events found under {trace_root}")

    out_pq = out_root / "raw_events" / "raw_event_table.parquet"
    df.to_parquet(out_pq, index=False)
    summary = {
        "n_events": int(len(df)),
        "n_models": int(df["marker"].nunique()),
        "n_benchmarks": int(df["benchmark"].nunique()),
        "events_per_benchmark": {k: int(v) for k, v in df.groupby("benchmark").size().items()},
    }
    (out_root / "metadata" / "raw_event_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[extract] wrote {len(df):,} events -> {out_pq}", flush=True)


if __name__ == "__main__":
    main()
