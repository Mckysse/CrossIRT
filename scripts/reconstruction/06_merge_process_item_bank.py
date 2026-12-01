#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate_items", required=True)
    ap.add_argument("--judge_dir", default=None)
    ap.add_argument("--deterministic_only", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output).resolve()
    bank_dir = out_root / "item_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "metadata").mkdir(parents=True, exist_ok=True)

    cand = pd.read_parquet(args.candidate_items)
    base = cand[cand["item_class"].isin(["hard_anchor", "native_aux", "quarantine_final"])].copy()

    sem_rows: list[dict[str, Any]] = []
    if not args.deterministic_only and args.judge_dir and Path(args.judge_dir).exists():
        for jf in sorted(Path(args.judge_dir).glob("*.merged_judges.jsonl")):
            with open(jf, encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    pp = (r.get("primary") or {}).get("parsed")
                    sp = (r.get("secondary") or {}).get("parsed")
                    scores = [float(x["score"]) for x in (pp, sp) if isinstance(x, dict) and "score" in x]
                    if not scores:
                        continue
                    merged_score = float(np.clip(np.mean(scores), 0.0, 1.0))
                    agree = bool(pp and sp and pp.get("category") == sp.get("category"))
                    sem_rows.append({
                        "benchmark": str(r["benchmark"]),
                        "marker": str(r["marker"]),
                        "task_id": str(r["task_id"]),
                        "trial": int(r.get("trial", 0)),
                        "turn_idx": int(r.get("turn_idx", 0)),
                        "step_idx": int(r.get("step_idx", 0)),
                        "item_key": str(r["item_key"]),
                        "step_group": str(r["process_family"]),
                        "step_type": str(r.get("judge_task", "semantic")),
                        "verifier_type": "llm_judge_avg",
                        "item_class": "semantic_blinded",
                        "process_family": str(r["process_family"]),
                        "score01": merged_score,
                        "score_status": "ok",
                        "score_source": "llm_judge_avg",
                        "leakage_risk": "ok",
                        "local_final_like": False,
                        "judge_task": str(r.get("judge_task", "")),
                        "judge_agree": agree,
                    })

    if "judge_agree" not in base.columns:
        base["judge_agree"] = True
    keep_cols = [
        "benchmark", "marker", "task_id", "trial", "turn_idx", "step_idx",
        "item_key", "step_group", "step_type", "verifier_type", "item_class",
        "process_family", "score01", "score_status", "score_source",
        "leakage_risk", "local_final_like", "judge_task", "judge_agree",
    ]
    for c in keep_cols:
        if c not in base.columns:
            base[c] = ""
    parts = [base[keep_cols]]
    if sem_rows:
        parts.append(pd.DataFrame(sem_rows)[keep_cols])
    merged = pd.concat(parts, axis=0, ignore_index=True)
    merged = merged.drop_duplicates(subset=["benchmark", "marker", "item_key", "trial", "item_class"], keep="first").reset_index(drop=True)

    meta = (
        merged[merged["score_status"] == "ok"]
        .groupby(["benchmark", "item_key", "item_class", "process_family", "leakage_risk"], as_index=False)
        .agg(n_models=("marker", "nunique"), mean_score=("score01", "mean"), std_score=("score01", "std"))
    )

    out_items = bank_dir / "process_items_merged.parquet"
    out_meta = bank_dir / "process_item_metadata.parquet"
    merged.to_parquet(out_items, index=False)
    meta.to_parquet(out_meta, index=False)

    audit = {
        "total_rows": int(len(merged)),
        "by_item_class": {k: int(v) for k, v in merged.groupby("item_class").size().items()},
        "quarantined_rows": int((merged["leakage_risk"] == "quarantine_final").sum()),
    }
    (out_root / "metadata" / "process_item_bank_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[merge] wrote {len(merged):,} items -> {out_items}", flush=True)


if __name__ == "__main__":
    main()
