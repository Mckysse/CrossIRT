#!/usr/bin/env python3
"""Convert merged process item bank into long-format Neural Process IRT response table.

Corresponds to Paper Section 5.1 (Learning Item Parameters) and Supplement Section S7.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def _clean_base(df: pd.DataFrame) -> pd.DataFrame:
    if "score_status" in df.columns:
        df = df[df["score_status"].astype(str) == "ok"].copy()
    else:
        df = df.copy()
    df = df[df["score01"].notna()]
    if "leakage_risk" in df.columns:
        df = df[df["leakage_risk"].astype(str) != "quarantine_final"]
    if "local_final_like" in df.columns:
        df = df[~df["local_final_like"].fillna(False).astype(bool)]
    df["score01"] = df["score01"].astype(float).clip(0.0, 1.0)
    return df


def _mk_long(sub: pd.DataFrame, ptype: str) -> pd.DataFrame:
    if sub.empty:
        return pd.DataFrame()
    pf = sub["process_family"].fillna("unknown").astype(str)
    sg = sub["step_group"].fillna("").astype(str).where(lambda s: s.str.len() > 0, pf)
    st = sub["step_type"].fillna("").astype(str).where(lambda s: s.str.len() > 0, sub["item_class"].astype(str))
    ikey = ptype + "||" + sub["benchmark"].astype(str) + "||" + sub["item_key"].astype(str) + "||" + sg + "||" + st
    return pd.DataFrame({
        "marker": sub["marker"].astype(str).values,
        "benchmark": sub["benchmark"].astype(str).values,
        "process_source_type": ptype,
        "process_family": pf.values,
        "task_id": sub["task_id"].astype(str).values,
        "trial": pd.to_numeric(sub["trial"], errors="coerce").fillna(0).astype(int).values,
        "step_group": sg.values,
        "step_type": st.values,
        "dim": pf.values,
        "score_raw": sub["score01"].astype(float).values,
        "provider": "",
        "item_key": ikey.values,
    })


def _mk_family_profile(df_clean: pd.DataFrame, is_frozen: bool) -> pd.DataFrame:
    if is_frozen:
        sub = df_clean[df_clean["score_source"].astype(str).isin(["native", "llm_judge_avg"])].copy()
    else:
        sub = df_clean[df_clean["item_class"].isin(["hard_anchor", "semantic_blinded"])].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["process_family"] = sub["process_family"].fillna("unknown").astype(str)
    grp = sub.groupby(["marker", "benchmark", "process_family"], observed=True, as_index=False).agg(score_raw=("score01", "mean"))
    grp["process_source_type"] = "np2_family_profile"
    grp["task_id"] = "__family__"
    grp["trial"] = 0
    grp["step_group"] = grp["process_family"]
    grp["step_type"] = "family_profile"
    grp["dim"] = grp["process_family"]
    grp["provider"] = ""
    grp["item_key"] = "np2_family_profile||" + grp["benchmark"].astype(str) + "||family||" + grp["process_family"].astype(str)
    return grp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--model_list", default=None)
    ap.add_argument("--output_long", required=True)
    ap.add_argument("--output_audit", default=None)
    args = ap.parse_args()

    df = _clean_base(pd.read_parquet(args.process_items))
    if args.model_list and Path(args.model_list).exists():
        allowed = {ln.strip() for ln in Path(args.model_list).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
        df = df[df["marker"].isin(allowed)].copy()

    srcs = set(df["score_source"].dropna().astype(str).unique()) if "score_source" in df.columns else set()
    is_frozen = bool(srcs) and srcs.issubset({"merged_step_node", "native", "llm_judge_avg"})

    if is_frozen:
        parts = [
            _mk_long(df[df["score_source"].astype(str) == "merged_step_node"], "old_native"),
            _mk_long(df[df["score_source"].astype(str) == "native"], "np2_hard_anchor"),
            _mk_long(df[df["score_source"].astype(str) == "llm_judge_avg"], "np2_semantic_blinded"),
            _mk_long(df[df["score_source"].astype(str).isin(["native", "llm_judge_avg"])], "np2_hard_plus_semantic"),
            _mk_family_profile(df, True),
        ]
    else:
        parts = [
            _mk_long(df[df["item_class"] == "native_aux"], "old_native"),
            _mk_long(df[df["item_class"] == "hard_anchor"], "np2_hard_anchor"),
            _mk_long(df[df["item_class"] == "semantic_blinded"], "np2_semantic_blinded"),
            _mk_long(df[df["item_class"].isin(["hard_anchor", "semantic_blinded"])], "np2_hard_plus_semantic"),
            _mk_family_profile(df, False),
        ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        raise SystemExit("No valid process rows found for Neural IRT.")

    cols = [
        "marker", "benchmark", "process_source_type", "process_family",
        "task_id", "trial", "step_group", "step_type", "dim",
        "score_raw", "provider", "item_key",
    ]
    long_all = pd.concat([p[cols] for p in parts], axis=0, ignore_index=True)

    long_path = Path(args.output_long)
    audit_path = Path(args.output_audit) if args.output_audit else (long_path.parent / "source_audit.csv")
    long_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    long_all.to_parquet(long_path, index=False)
    long_all.groupby(["process_source_type", "benchmark"]).size().unstack(fill_value=0).to_csv(audit_path)

    print(json.dumps({
        "n_rows": int(len(long_all)),
        "n_models": int(long_all["marker"].nunique()),
        "n_benchmarks": int(long_all["benchmark"].nunique()),
        "by_ptype": {k: int(v) for k, v in long_all.groupby("process_source_type").size().items()},
    }), flush=True)


if __name__ == "__main__":
    main()
