#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _crossirt_core import crossval_ridge, evaluate_predictions, load_final_scores, variant_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--clean_master", required=True)
    ap.add_argument("--split_seeds", default="20260724,20260725,20260726,20260727,20260728")
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--max_items", type=int, default=2000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output).resolve()
    val_dir = out_root / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    items = pd.read_parquet(args.process_items)
    final_df = load_final_scores(Path(args.clean_master))
    benchmarks = sorted(set(items["benchmark"].unique()).intersection(set(final_df.columns)))
    seeds = [int(s.strip()) for s in args.split_seeds.split(",") if s.strip()]

    rows = []
    for bench in benchmarks:
        y = final_df[bench].dropna()
        for var in ("reconstructed_process", "recon_det", "native_process"):
            sub = items[variant_mask(items, var) & (items["benchmark"] == bench)].copy()
            if sub.empty:
                continue
            if args.max_items and sub["item_key"].nunique() > args.max_items:
                keep = set(sub.groupby("item_key")["marker"].nunique().sort_values(ascending=False).head(args.max_items).index)
                sub = sub[sub["item_key"].isin(keep)]
            mat = sub.groupby(["marker", "item_key"])["score01"].mean().unstack()
            cols = list(mat.columns)
            if len(cols) < 2:
                continue
            for seed in seeds:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(cols))
                n_tr = max(1, int(round(len(cols) * args.train_frac)))
                c_a = [cols[i] for i in perm[:n_tr]]
                c_b = [cols[i] for i in perm[n_tr:]]
                if not c_b:
                    continue
                s_a = mat[c_a].mean(axis=1).dropna()
                s_b = mat[c_b].mean(axis=1).dropna()
                common = sorted(set(s_a.index).intersection(set(s_b.index)))
                split_rho = (
                    float(spearmanr(s_a.loc[common].values, s_b.loc[common].values).correlation)
                    if len(common) >= 4 and np.std(s_a.loc[common]) > 1e-12 and np.std(s_b.loc[common]) > 1e-12
                    else float("nan")
                )
                res = crossval_ridge(mat[c_b], y, alpha=args.alpha)
                met = evaluate_predictions(res["y_true"], res["preds"])
                rows.append({
                    "benchmark": bench,
                    "variant": var,
                    "seed": seed,
                    "n_heldout_items": len(c_b),
                    "split_half_spearman": split_rho,
                    "heldout_item_mse": met["mse"],
                    "heldout_item_spearman": met["spearman"],
                    "heldout_item_pairwise_acc": met["pairwise_acc"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(val_dir / "source_item_heldout_runs.csv", index=False)
    if not df.empty:
        summary = (
            df.groupby(["benchmark", "variant"], as_index=False)
            .agg(
                mean_split_half_spearman=("split_half_spearman", "mean"),
                mean_heldout_mse=("heldout_item_mse", "mean"),
                mean_heldout_spearman=("heldout_item_spearman", "mean"),
                mean_heldout_pairwise_acc=("heldout_item_pairwise_acc", "mean"),
            )
        )
        summary.to_csv(val_dir / "source_item_heldout_summary.csv", index=False)
        print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
