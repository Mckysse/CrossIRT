#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _crossirt_core import (
    build_family_feature_block,
    build_scalar_target,
    center_task_difficulty,
    crossval_ridge,
    evaluate_predictions,
    exact_sign_flip_pvalue,
    family_cluster_bootstrap,
    load_family_map,
    load_final_scores,
    split_item_keys_by_benchmark,
    variant_mask,
)

PRIMARY_SOURCES = [
    "final",
    "native_process",
    "reconstructed_process",
    "recon_det",
    "sem_only",
    "final_plus_recon",
    "random_process_control",
    "semantic_shuffle_control",
]

PRIMARY_TARGETS = ["final", "native_process", "reconstructed_process"]


def _source_matrix(items: pd.DataFrame, final_df: pd.DataFrame, source_family: str, sources: list[str], exclude_keys: set[str] | None) -> pd.DataFrame:
    if source_family == "final":
        cols = [b for b in sources if b in final_df.columns]
        return final_df[cols].copy() if cols else pd.DataFrame()
    if source_family == "final_plus_recon":
        f_blk = _source_matrix(items, final_df, "final", sources, None)
        r_blk = build_family_feature_block(items, "reconstructed_process", sources, exclude_keys)
        if f_blk.empty:
            return r_blk
        if r_blk.empty:
            return f_blk
        f_blk = f_blk.add_prefix("final::")
        return f_blk.join(r_blk, how="outer")
    return build_family_feature_block(items, source_family, sources, exclude_keys)


def run_suite(
    items: pd.DataFrame,
    final_df: pd.DataFrame,
    benchmarks: list[str],
    family_map: dict[str, str],
    alpha: float,
    nested_alpha: bool,
    eval_mode: str,
    seed: int,
    heldout_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splits: dict[str, tuple[set[str], set[str]]] = {}
    for tf in ("native_process", "reconstructed_process"):
        splits[tf] = split_item_keys_by_benchmark(items, variant_mask(items, tf), seed=seed, heldout_frac=heldout_frac)

    edge_rows = []
    pred_rows = []
    groups = family_map if eval_mode == "lofo" else None

    for src_fam in PRIMARY_SOURCES:
        for tgt_fam in PRIMARY_TARGETS:
            same_proc = (
                (tgt_fam == "native_process" and src_fam == "native_process")
                or (tgt_fam == "reconstructed_process" and src_fam in {"reconstructed_process", "recon_det", "sem_only", "final_plus_recon", "random_process_control", "semantic_shuffle_control"})
            )
            held_keys = splits[tgt_fam][1] if tgt_fam in splits else None
            src_exclude = held_keys if same_proc else None

            for target in benchmarks:
                sources = [b for b in benchmarks if b != target]
                X = _source_matrix(items, final_df, src_fam, sources, src_exclude)
                y = build_scalar_target(items, final_df, tgt_fam, target, include_keys=held_keys)
                if X.empty or y.empty:
                    continue
                res = crossval_ridge(X, y, alpha=alpha, nested_alpha=nested_alpha, groups=groups)
                met = evaluate_predictions(res["y_true"], res["preds"])
                edge_rows.append({
                    "eval_mode": eval_mode,
                    "nested_alpha": nested_alpha,
                    "source_family": src_fam,
                    "target_family": tgt_fam,
                    "target": target,
                    "n_models": met["n_models"],
                    "n_features": res["n_features"],
                    "missing_rate": res["missing_rate"],
                    "mse": met["mse"],
                    "spearman": met["spearman"],
                    "pairwise_acc": met["pairwise_acc"],
                })
                for mk, pv in res["preds"].items():
                    pred_rows.append({
                        "eval_mode": eval_mode,
                        "nested_alpha": nested_alpha,
                        "source_family": src_fam,
                        "target_family": tgt_fam,
                        "target": target,
                        "marker": mk,
                        "y_true": res["y_true"][mk],
                        "y_pred": pv,
                    })
    return pd.DataFrame(edge_rows), pd.DataFrame(pred_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--clean_master", required=True)
    ap.add_argument("--model_panel", default="schemas/model_panel.csv")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--heldout_frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--run_robustness", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output).resolve()
    tr_dir = out_root / "transfer"
    tr_dir.mkdir(parents=True, exist_ok=True)

    items = pd.read_parquet(args.process_items)
    final_df = load_final_scores(Path(args.clean_master))
    benchmarks = sorted(set(items["benchmark"].unique()).intersection(set(final_df.columns)))
    if len(benchmarks) < 2:
        raise SystemExit("Cross-benchmark transfer requires at least 2 benchmarks.")
    markers = sorted(set(items["marker"].unique()).union(set(final_df.index)))
    family_map = load_family_map(markers, args.model_panel)

    edges_lomo, preds_lomo = run_suite(items, final_df, benchmarks, family_map, args.alpha, False, "lomo", args.seed, args.heldout_frac)
    edges_lomo.to_csv(tr_dir / "process_transfer_edges.csv", index=False)
    preds_lomo.to_csv(tr_dir / "process_transfer_predictions.csv", index=False)

    summary = (
        edges_lomo.groupby(["source_family", "target_family"], as_index=False)
        .agg(
            n_targets=("target", "nunique"),
            mean_mse=("mse", "mean"),
            mean_spearman=("spearman", "mean"),
            mean_pairwise_acc=("pairwise_acc", "mean"),
            max_missing_rate=("missing_rate", "max"),
        )
    )
    summary.to_csv(tr_dir / "process_transfer_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    sub_recon_tgt = edges_lomo[edges_lomo["target_family"] == "reconstructed_process"]
    nat_s = sub_recon_tgt[sub_recon_tgt["source_family"] == "native_process"].set_index("target")["spearman"]
    rec_s = sub_recon_tgt[sub_recon_tgt["source_family"] == "reconstructed_process"].set_index("target")["spearman"]
    common_t = sorted(set(nat_s.index).intersection(set(rec_s.index)))
    deltas = [float(rec_s[t] - nat_s[t]) for t in common_t]
    sign_p = exact_sign_flip_pvalue(deltas)
    fam_boot = family_cluster_bootstrap(preds_lomo, "native_process", "reconstructed_process", "reconstructed_process", family_map, n_boot=args.n_boot, seed=args.seed)

    stats = {
        "n_benchmarks": len(benchmarks),
        "n_models": len(markers),
        "alpha": args.alpha,
        "recon_minus_native_on_recon_target": {
            "per_target_deltas": dict(zip(common_t, deltas)),
            "positive_targets": int(sum(d > 0 for d in deltas)),
            "exact_sign_flip_p_one_sided": sign_p,
            "family_cluster_bootstrap": fam_boot,
        },
    }

    if args.run_robustness:
        edges_nested, preds_nested = run_suite(items, final_df, benchmarks, family_map, args.alpha, True, "lomo", args.seed, args.heldout_frac)
        edges_nested.to_csv(tr_dir / "process_transfer_edges_nested_alpha.csv", index=False)
        stats["nested_final_plus_recon_vs_final"] = family_cluster_bootstrap(
            preds_nested, "final", "final_plus_recon", "reconstructed_process", family_map, n_boot=args.n_boot, seed=args.seed
        )
        if len(set(family_map.values())) >= 3:
            edges_lofo, _ = run_suite(items, final_df, benchmarks, family_map, args.alpha, False, "lofo", args.seed, args.heldout_frac)
            edges_lofo.to_csv(tr_dir / "process_transfer_edges_lofo.csv", index=False)
        centered_items = center_task_difficulty(items)
        edges_dc, _ = run_suite(centered_items, final_df, benchmarks, family_map, args.alpha, False, "lomo", args.seed, args.heldout_frac)
        edges_dc.to_csv(tr_dir / "process_transfer_edges_difficulty_centered.csv", index=False)

    (tr_dir / "transfer_inference_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
