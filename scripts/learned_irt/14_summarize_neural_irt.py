#!/usr/bin/env python3
"""Summarize Neural Process IRT measurement accuracy (including majority baseline) and transfer.

Corresponds to Paper Section 5.1 (Figure 4) and Technical Supplement Section S7 (Table 16).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_dir", required=True)
    args = ap.parse_args()

    rdir = Path(args.result_dir).resolve()
    meas_dir = rdir / "neural_measurement"
    trans_dir = rdir / "neural_transfer"
    out_dir = rdir / "transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    meas_rows = []
    if meas_dir.exists():
        for mf in sorted(meas_dir.glob("*/metrics.json")):
            m = json.loads(mf.read_text(encoding="utf-8"))
            row = {
                "job_id": m["job_id"],
                "target_benchmark": m["target_benchmark"],
                "split_seed": m["split_seed"],
                "architecture": m["architecture"],
                "response_loss": m["response_loss"],
                "process_source_type": m["process_source_type"],
            }
            for sk in ("train_final", "valid_final", "test_final"):
                sdict = m.get(sk) or {}
                for k, v in sdict.items():
                    row[f"{sk}__{k}"] = v
                if "acc" in sdict and "majority_acc" in sdict and sdict["acc"] is not None and sdict["majority_acc"] is not None:
                    row[f"{sk}__acc_lift_over_majority"] = float(sdict["acc"]) - float(sdict["majority_acc"])
            meas_rows.append(row)
    meas_df = pd.DataFrame(meas_rows)
    meas_df.to_csv(out_dir / "neural_irt_measurement_validation.csv", index=False)

    edge_dfs = [pd.read_csv(f) for f in sorted(trans_dir.glob("edges__*.csv"))] if trans_dir.exists() else []
    edges = pd.concat(edge_dfs, axis=0, ignore_index=True) if edge_dfs else pd.DataFrame()
    edges.to_csv(out_dir / "neural_irt_edges.csv", index=False)

    if not edges.empty:
        agg = edges[edges["held_out_group"] == "__aggregated__"].copy()
        summary = (
            agg.groupby(["target_benchmark", "architecture", "response_loss", "process_source_type", "transfer_head", "target_type", "eval_mode"], as_index=False)
            .agg(rmse=("rmse", "mean"), r2=("r2", "mean"), pearson=("pearson", "mean"), spearman=("spearman", "mean"))
        )
        summary.to_csv(out_dir / "neural_irt_summary.csv", index=False)

        if not meas_df.empty and "valid_final__bce" in meas_df.columns:
            val_best = (
                meas_df.dropna(subset=["valid_final__bce"])
                .sort_values("valid_final__bce", ascending=True)
                .groupby(["target_benchmark", "process_source_type"], as_index=False)
                .first()[["target_benchmark", "process_source_type", "architecture", "response_loss"]]
            )
            non_oracle = summary.merge(val_best, on=["target_benchmark", "process_source_type", "architecture", "response_loss"], how="inner")
            non_oracle.to_csv(out_dir / "neural_irt_validation_selected.csv", index=False)

        print(f"[irt-summary] measurement_jobs={len(meas_df)} summary_rows={len(summary)}", flush=True)


if __name__ == "__main__":
    main()
