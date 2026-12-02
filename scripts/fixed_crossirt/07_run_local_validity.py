#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _crossirt_core import (
    build_family_feature_block,
    crossval_ridge,
    evaluate_predictions,
    export_neural_feature_panel,
    load_family_map,
    load_final_scores,
)

VARIANTS = [
    "native_process",
    "reconstructed_process",
    "recon_det",
    "sem_only",
    "random_process_control",
    "semantic_shuffle_control",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--clean_master", required=True)
    ap.add_argument("--model_panel", default="schemas/model_panel.csv")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output).resolve()
    val_dir = out_root / "validation"
    meta_dir = out_root / "metadata"
    val_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    items = pd.read_parquet(args.process_items)
    final_df = load_final_scores(Path(args.clean_master))
    benchmarks = sorted(set(items["benchmark"].unique()).intersection(set(final_df.columns)))
    markers = sorted(set(items["marker"].unique()).union(set(final_df.index)))
    family_map = load_family_map(markers, args.model_panel)

    role_map: dict[str, str] = {}
    if args.model_panel and Path(args.model_panel).exists() and Path(args.model_panel).suffix == ".csv":
        mp_df = pd.read_csv(args.model_panel)
        id_c = "model_id" if "model_id" in mp_df.columns else "marker"
        if id_c in mp_df.columns and "coverage_role" in mp_df.columns:
            role_map = dict(zip(mp_df[id_c].astype(str), mp_df["coverage_role"].astype(str)))

    export_neural_feature_panel(items, final_df, family_map, role_map, meta_dir / "feature_panel.csv")

    by_bench_rows = []
    pred_rows = []
    lofo_rows = []

    for bench in benchmarks:
        y = final_df[bench].dropna()
        for var in VARIANTS:
            X = build_family_feature_block(items, var, [bench])
            if X.empty:
                continue
            lomo = crossval_ridge(X, y, alpha=args.alpha, nested_alpha=False, groups=None)
            m_lomo = evaluate_predictions(lomo["y_true"], lomo["preds"])
            by_bench_rows.append({
                "benchmark": bench,
                "variant": var,
                "n_models": m_lomo["n_models"],
                "n_features": lomo["n_features"],
                "missing_rate": lomo["missing_rate"],
                "mse": m_lomo["mse"],
                "spearman": m_lomo["spearman"],
                "pairwise_acc": m_lomo["pairwise_acc"],
            })
            for mk, pv in lomo["preds"].items():
                pred_rows.append({"benchmark": bench, "variant": var, "marker": mk, "y_true": lomo["y_true"][mk], "y_pred": pv})

            if len(set(family_map.values())) >= 3:
                lofo = crossval_ridge(X, y, alpha=args.alpha, nested_alpha=False, groups=family_map)
                m_lofo = evaluate_predictions(lofo["y_true"], lofo["preds"])
                lofo_rows.append({
                    "benchmark": bench,
                    "variant": var,
                    "n_models": m_lofo["n_models"],
                    "mse": m_lofo["mse"],
                    "spearman": m_lofo["spearman"],
                    "pairwise_acc": m_lofo["pairwise_acc"],
                })

    bench_df = pd.DataFrame(by_bench_rows)
    bench_df.to_csv(val_dir / "local_validity_by_benchmark.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(val_dir / "local_validity_predictions.csv", index=False)
    if lofo_rows:
        pd.DataFrame(lofo_rows).to_csv(val_dir / "local_validity_lofo.csv", index=False)

    if not bench_df.empty:
        summary = (
            bench_df.groupby("variant", as_index=False)
            .agg(
                n_benchmarks=("benchmark", "nunique"),
                mean_mse=("mse", "mean"),
                mean_spearman=("spearman", "mean"),
                mean_pairwise_acc=("pairwise_acc", "mean"),
                max_missing_rate=("missing_rate", "max"),
            )
        )
        summary.to_csv(val_dir / "local_validity_summary.csv", index=False)
        print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
