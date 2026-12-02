#!/usr/bin/env python3
"""Gate 1: Within-benchmark local criterion validity audit (LOMO & LOFO).

Corresponds to Paper Section 3.3 (Local Criterion Validity, Table 3 & Table 5 Local rho)
and Technical Supplement Section S5.2 (Table 10).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _crossirt_core import (
    _order_markers,
    build_family_feature_block,
    crossval_ridge,
    evaluate_predictions,
    export_neural_feature_panel,
    is_frozen_publication_bank,
    load_family_map,
    load_final_scores,
    load_role_map,
    variant_mask,
)

VARIANTS = [
    "native_process",
    "reconstructed_process",
    "recon_det",
    "sem_only",
    "random_process_control",
    "semantic_shuffle_control",
]


def _precompute_variant_keys(items: pd.DataFrame, max_items: int = 2000) -> dict[str, set[str]]:
    if not is_frozen_publication_bank(items):
        return {}
    out: dict[str, set[str]] = {}
    rng = np.random.RandomState(2026)
    all_keys = items["item_key"].unique().tolist()
    out["random_process_control"] = set(rng.choice(all_keys, size=min(max_items, len(all_keys)), replace=False).tolist())
    cov_all = items.groupby("item_key")["marker"].nunique()
    for base_v in ("reconstructed_process", "recon_det", "sem_only"):
        cands = sorted(items.loc[variant_mask(items, base_v), "item_key"].unique().tolist())
        if len(cands) > max_items:
            top = cov_all.reindex(cands).fillna(0).sort_values(ascending=False, kind="mergesort").head(max_items).index.tolist()
            out[base_v] = set(top)
        else:
            out[base_v] = set(cands)
    out["semantic_shuffle_control"] = out["sem_only"]
    return out


def _build_local_block(
    items_bench: pd.DataFrame,
    bench: str,
    variant: str,
    frozen_bank: bool,
    picked_keys: dict[str, set[str]],
    benches_with_det: set[str],
) -> tuple[pd.DataFrame, float]:
    """Construct benchmark-local feature matrix X and return (X, alpha_default)."""
    if not frozen_bank:
        return build_family_feature_block(items_bench, variant, [bench]), 0.1

    if variant == "native_process":
        sub = items_bench[variant_mask(items_bench, "native_process")].copy()
        if sub.empty:
            return pd.DataFrame(), 1.0
        piv = sub.groupby(["marker", "process_family"])["score01"].mean().unstack()
        if not piv.empty:
            piv = piv.loc[_order_markers(list(piv.index)), piv.std(axis=0, skipna=True) > 1e-8]
        return piv, 1.0

    if variant == "reconstructed_process" and bench not in benches_with_det:
        return pd.DataFrame(), 1.0
    ks = picked_keys.get(variant, set())
    sub = items_bench[items_bench["item_key"].isin(ks) & items_bench["score01"].notna()]
    if sub.empty:
        return pd.DataFrame(), 1.0
    piv = sub.groupby(["marker", "item_key"])["score01"].mean().unstack()
    piv = piv.loc[_order_markers(list(piv.index))]
    if variant == "random_process_control" and not piv.empty:
        rng_cap = np.random.RandomState(9)
        take = min(200, piv.shape[1])
        piv = piv[rng_cap.choice(piv.columns.values, size=take, replace=False)]
    elif variant == "semantic_shuffle_control" and not piv.empty:
        rng2 = np.random.RandomState(43)
        piv = piv.apply(lambda col: pd.Series(rng2.permutation(col.values), index=col.index), axis=0)
    return piv, 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--clean_master", required=True)
    ap.add_argument("--model_panel", default="schemas/model_panel.csv")
    ap.add_argument("--alpha", type=float, default=None, help="Override Ridge penalty; defaults to canonical gate settings.")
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
    markers = _order_markers(list(set(items["marker"].unique()).union(set(final_df.index))))
    family_map = load_family_map(markers, args.model_panel)
    role_map = load_role_map(args.model_panel)

    export_neural_feature_panel(items, final_df, family_map, role_map, meta_dir / "feature_panel.csv")

    frozen_bank = is_frozen_publication_bank(items)
    picked_keys = _precompute_variant_keys(items)
    benches_with_det = set(items.loc[variant_mask(items, "recon_det"), "benchmark"].unique()) if frozen_bank else set(benchmarks)
    by_bench_df = {b: grp for b, grp in items.groupby("benchmark")}

    by_bench_rows = []
    pred_rows = []
    lofo_rows = []

    for var in VARIANTS:
        for bench in benchmarks:
            y = final_df[bench].dropna()
            X, default_alpha = _build_local_block(by_bench_df[bench], bench, var, frozen_bank, picked_keys, benches_with_det)
            if X.empty:
                continue
            alpha_use = float(args.alpha) if args.alpha is not None else default_alpha
            lomo = crossval_ridge(X, y, alpha=alpha_use, nested_alpha=False, groups=None)
            m_lomo = evaluate_predictions(lomo["y_true"], lomo["preds"], mask_intercept_artifact=True)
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
                pred_rows.append({
                    "benchmark": bench,
                    "variant": var,
                    "marker": mk,
                    "y_true": lomo["y_true"][mk],
                    "y_pred": pv,
                })

            if len(set(family_map.values())) >= 3:
                lofo = crossval_ridge(X, y, alpha=alpha_use, nested_alpha=False, groups=family_map)
                m_lofo = evaluate_predictions(lofo["y_true"], lofo["preds"], mask_intercept_artifact=True)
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
