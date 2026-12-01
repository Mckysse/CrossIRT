#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import pandas as pd

QUARANTINE_KEYS = {
    "score01", "reward", "success", "overall_score", "overall_similarity",
    "task_sr", "pass_k", "valid", "final_score",
}

NATIVE_AUX_FAMILY = {
    "milestone_similarity": "D1_goal_planning",
    "minefield_similarity": "D6_constraint_safety",
    "progress_rate": "D1_goal_planning",
    "grounding_accuracy": "D3_action_execution",
    "api_call_acc": "D2_tool_schema",
    "response_rouge": "D7_evidence_response_quality",
    "element_acc": "D4_state_grounding",
    "operation_f1": "D3_action_execution",
    "step_acc": "D3_action_execution",
}

BENCH_SEMANTIC_TASK = {
    "R1_HealthBench": ("evidence_use", "D7_evidence_response_quality"),
    "T1_ToolSandbox": ("planning_quality", "D1_goal_planning"),
    "T2_tau2": ("communication_quality", "D5_communication_instruction"),
    "T5_AgentBoard": ("self_correction", "D1_goal_planning"),
    "T8_BFCL": ("constraint_interpretation", "D6_constraint_safety"),
    "T9_API-Bank": ("semantic_equivalence", "D7_evidence_response_quality"),
    "W1_Mind2Web": ("subgoal_grouping", "D1_goal_planning"),
}


def _loads(s: Any) -> dict[str, Any]:
    if not isinstance(s, str) or not s.strip():
        return {}
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _clip01(val: Any) -> float | None:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        v = float(val)
        if v != v:
            return None
        return max(0.0, min(1.0, v))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_events", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    events = pd.read_parquet(args.raw_events)
    out_root = Path(args.output).resolve()
    (out_root / "item_bank").mkdir(parents=True, exist_ok=True)
    (out_root / "metadata").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    def add_item(
        ev: Any,
        sub_key: str,
        item_class: str,
        family: str,
        score: float | None,
        score_source: str,
        leakage: str = "ok",
        local_final_like: bool = False,
        judge_task: str = "",
        evidence: str = "",
    ) -> None:
        tid = str(ev.task_id)
        bench = str(ev.benchmark)
        rows.append({
            "benchmark": bench,
            "marker": str(ev.marker),
            "task_id": tid,
            "trial": int(ev.trial),
            "turn_idx": int(ev.turn_idx),
            "step_idx": int(ev.step_idx),
            "item_key": f"{bench}::{tid}::{sub_key}",
            "step_group": family,
            "step_type": sub_key.split(":")[0],
            "verifier_type": score_source,
            "item_class": item_class,
            "process_family": family,
            "score01": score,
            "score_status": "ok" if score is not None else "pending_semantic",
            "score_source": score_source,
            "leakage_risk": leakage,
            "local_final_like": bool(local_final_like),
            "judge_task": judge_task,
            "role": str(ev.role),
            "event_type": str(ev.event_type),
            "evidence_snippet": (evidence or "")[:2000],
        })

    for ev in events.itertuples(index=False):
        bench = str(ev.benchmark)
        etype = str(ev.event_type)
        nev = _loads(ev.native_eval_fields_json)
        sev = _loads(ev.state_delta_or_env_obs)

        if etype == "tool_call":
            has_name = 1.0 if str(ev.tool_name).strip() else 0.0
            valid_args = 0.0
            if ev.tool_args_json:
                try:
                    parsed = json.loads(ev.tool_args_json)
                    valid_args = 1.0 if isinstance(parsed, dict) else 0.5
                except Exception:
                    valid_args = 0.0
            add_item(ev, f"tool_schema:{ev.step_idx}", "hard_anchor", "D2_tool_schema", 0.5 * (has_name + valid_args), "deterministic_rule")

        elif etype == "milestone_check":
            sc = _clip01(nev.get("similarity", nev.get("score", nev.get("met"))))
            if sc is not None:
                add_item(ev, f"milestone:{nev.get('idx', ev.step_idx)}", "hard_anchor", "D1_goal_planning", sc, "deterministic_rule")

        elif etype == "minefield_check":
            pen = _clip01(nev.get("triggered", nev.get("similarity", 0.0)))
            if pen is not None:
                add_item(ev, f"minefield:{nev.get('idx', ev.step_idx)}", "hard_anchor", "D6_constraint_safety", 1.0 - pen, "deterministic_rule")

        elif etype == "rubric_check":
            met = _clip01(nev.get("met"))
            pts = float(nev.get("points", 1.0) or 1.0)
            tags = [str(t) for t in (nev.get("tags") or [])]
            fam = "D7_evidence_response_quality"
            if any("communication" in t for t in tags):
                fam = "D5_communication_instruction"
            elif any("safety" in t or "accuracy" in t for t in tags) and pts < 0:
                fam = "D6_constraint_safety"
            if met is not None:
                val = met if pts >= 0 else (1.0 - met)
                add_item(ev, f"rubric:{nev.get('rubric_idx', ev.step_idx)}", "native_aux", fam, val, "native_aux")

        elif etype == "tau2_reward_info":
            for k, fam in (("action_score", "D3_action_execution"), ("db_match", "D4_state_grounding"), ("communicate_score", "D5_communication_instruction"), ("nl_score", "D6_constraint_safety")):
                sc = _clip01(nev.get(k))
                if sc is not None:
                    add_item(ev, f"tau2:{k}", "hard_anchor", fam, sc, "deterministic_rule")

        elif etype == "step_observation":
            for k, fam in (
                ("func_match", "D2_tool_schema"),
                ("arg_keys_match", "D2_tool_schema"),
                ("arg_vals_match", "D3_action_execution"),
                ("action_exec", "D3_action_execution"),
                ("state_ground", "D4_state_grounding"),
                ("goal_plan", "D1_goal_planning"),
                ("comm_check", "D5_communication_instruction"),
                ("safety_check", "D6_constraint_safety"),
                ("evidence_check", "D7_evidence_response_quality"),
                ("element_match", "D4_state_grounding"),
                ("op_match", "D3_action_execution"),
                ("val_match", "D3_action_execution"),
            ):
                sc = _clip01(sev.get(k, nev.get(k)))
                if sc is not None:
                    add_item(ev, f"step:{k}:{ev.step_idx}", "hard_anchor", fam, sc, "deterministic_rule")

        elif etype == "task_eval_summary":
            for k, v in nev.items():
                if k in QUARANTINE_KEYS:
                    sc = _clip01(v)
                    if sc is not None:
                        add_item(ev, f"final:{k}", "quarantine_final", "D7_evidence_response_quality", sc, "quarantined_final", leakage="quarantine_final", local_final_like=True)
                elif k in NATIVE_AUX_FAMILY:
                    sc = _clip01(v)
                    if sc is not None:
                        add_item(ev, f"native:{k}", "native_aux", NATIVE_AUX_FAMILY[k], sc, "native_aux")
                elif k == "process_checks" and isinstance(v, dict):
                    for pk, pv in v.items():
                        if isinstance(pv, dict):
                            fam = str(pv.get("family", "D3_action_execution"))
                            sc = _clip01(pv.get("score"))
                        else:
                            fam = "D3_action_execution"
                            sc = _clip01(pv)
                        if sc is not None:
                            add_item(ev, f"proc:{pk}", "hard_anchor", fam, sc, "deterministic_rule")
                elif k == "native_metrics" and isinstance(v, dict):
                    for nk, nv in v.items():
                        sc = _clip01(nv)
                        if sc is not None:
                            add_item(ev, f"native_metric:{nk}", "native_aux", NATIVE_AUX_FAMILY.get(nk, "D7_evidence_response_quality"), sc, "native_aux")

        if etype in {"assistant_turn", "agent_turn"} and str(ev.raw_text).strip():
            jtask, jfam = BENCH_SEMANTIC_TASK.get(bench, ("evidence_use", "D7_evidence_response_quality"))
            add_item(ev, f"sem:{jtask}:{ev.turn_idx}", "semantic_candidate", jfam, None, "pending_llm_judge", judge_task=jtask, evidence=str(ev.raw_text))

    cand_df = pd.DataFrame(rows)
    if cand_df.empty:
        raise SystemExit("No candidate process items extracted.")

    out_pq = out_root / "item_bank" / "candidate_process_items.parquet"
    cand_df.to_parquet(out_pq, index=False)
    stats = {
        "n_candidates": int(len(cand_df)),
        "by_item_class": {k: int(v) for k, v in cand_df.groupby("item_class").size().items()},
        "n_quarantined": int((cand_df["leakage_risk"] == "quarantine_final").sum()),
    }
    (out_root / "metadata" / "candidate_item_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[candidates] wrote {len(cand_df):,} rows -> {out_pq}", flush=True)


if __name__ == "__main__":
    main()
