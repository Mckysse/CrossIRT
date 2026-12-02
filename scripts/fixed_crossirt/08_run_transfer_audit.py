#!/usr/bin/env python3
"""Gate 2: Cross-benchmark masked transfer audit, ablations, and robustness suite.

Corresponds to Paper Section 3.3 (Cross-Benchmark Predictive Validity), Section 4.2 (Table 4),
Section 5.2 (Table 5), and Technical Supplement Sections S5.3 & S6 (Tables 11–15).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _crossirt_core import (
    _fit_predict_fold_np,
    _order_markers,
    build_family_feature_block,
    build_scalar_target,
    center_task_difficulty,
    crossval_ridge,
    evaluate_predictions,
    exact_sign_flip_pvalue,
    family_cluster_bootstrap,
    load_family_map,
    load_final_scores,
    load_role_map,
    select_nested_alpha,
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

PRIMARY_TARGETS = ["final", "native_process", "reconstructed_process", "recon_det", "sem_only"]


class _PanelCache:
    """Pre-aggregates (marker, benchmark, process_family) blocks once per item split."""

    def __init__(self, items: pd.DataFrame, final_df: pd.DataFrame, benchmarks: list[str]):
        self.items = items
        self.final_df = final_df
        self.benchmarks = benchmarks
        self._feat_cache: dict[tuple[str, int], pd.DataFrame] = {}
        self._key_store: dict[int, set[str] | None] = {0: None}
        self._tgt_cache: dict[tuple[str, int], dict[str, pd.Series]] = {}

    def _reg_keys(self, keys: set[str] | None) -> int:
        if not keys:
            return 0
        kid = id(keys)
        self._key_store[kid] = keys
        return kid

    def _full_block(self, base_variant: str, kid: int) -> pd.DataFrame:
        ck = (base_variant, kid)
        if ck not in self._feat_cache:
            self._feat_cache[ck] = build_family_feature_block(
                self.items, base_variant, self.benchmarks, self._key_store[kid]
            )
        return self._feat_cache[ck]

    def source_matrix(self, source_family: str, sources: list[str], exclude_keys: set[str] | None) -> pd.DataFrame:
        src_set = set(sources)
        if source_family == "final":
            cols = [b for b in sources if b in self.final_df.columns]
            return self.final_df[cols].copy() if cols else pd.DataFrame()
        if source_family == "final_plus_recon":
            f_blk = self.source_matrix("final", sources, None)
            r_blk = self.source_matrix("reconstructed_process", sources, exclude_keys)
            if f_blk.empty:
                return r_blk
            if r_blk.empty:
                return f_blk
            return f_blk.add_prefix("final::").join(r_blk, how="outer")
        if source_family in {"random_process_control", "semantic_shuffle_control"}:
            base_v = "reconstructed_process" if source_family == "random_process_control" else "sem_only"
            full = self._full_block(base_v, 0)
            if full.empty:
                return pd.DataFrame()
            cols = [c for c in full.columns if c.split("::", 1)[0] in src_set]
            sub = full[cols].copy()
            rs = np.random.RandomState(11 if source_family == "random_process_control" else 29)
            return sub.apply(lambda col: pd.Series(rs.permutation(col.values), index=col.index), axis=0)
        kid = self._reg_keys(exclude_keys)
        full = self._full_block(source_family, kid)
        if full.empty:
            return pd.DataFrame()
        cols = [c for c in full.columns if c.split("::", 1)[0] in src_set]
        return full[cols].copy() if cols else pd.DataFrame()

    def scalar_target(self, target_family: str, benchmark: str, include_keys: set[str] | None) -> pd.Series:
        if target_family == "final":
            return self.final_df[benchmark].dropna() if benchmark in self.final_df.columns else pd.Series(dtype=float)
        kid = self._reg_keys(include_keys)
        ck = (target_family, kid)
        if ck not in self._tgt_cache:
            sub = self.items[variant_mask(self.items, target_family)]
            ks = self._key_store[kid]
            if ks:
                sub = sub[sub["item_key"].isin(ks)]
            by_b: dict[str, pd.Series] = {}
            if not sub.empty:
                grp = sub.groupby(["benchmark", "marker"])["score01"].mean()
                for b in self.benchmarks:
                    if b in grp.index.get_level_values(0):
                        s = grp.loc[b]
                        by_b[b] = s.loc[_order_markers(list(s.index))]
            self._tgt_cache[ck] = by_b
        return self._tgt_cache[ck].get(benchmark, pd.Series(dtype=float))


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
    marker_keep: set[str] | None = None,
    targets_to_run: list[str] | None = None,
    sources_to_run: list[str] | None = None,
    cache: _PanelCache | None = None,
    splits_override: dict[str, tuple[set[str], set[str]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tgt_list = targets_to_run or PRIMARY_TARGETS
    src_list = sources_to_run or PRIMARY_SOURCES
    panel_cache = cache or _PanelCache(items, final_df, benchmarks)
    splits: dict[str, tuple[set[str], set[str]]] = {}
    for tf in tgt_list:
        if tf != "final":
            if splits_override and tf in splits_override:
                splits[tf] = splits_override[tf]
            else:
                splits[tf] = split_item_keys_by_benchmark(items, variant_mask(items, tf), seed=seed, heldout_frac=heldout_frac)

    edge_rows = []
    pred_rows = []
    groups = family_map if eval_mode == "lofo" else None

    for src_fam in src_list:
        for tgt_fam in tgt_list:
            # Disjoint 50/50 item split whenever predictor and target share identical family
            # (or Final+Recon predicting Recon)
            same_proc = (src_fam == tgt_fam and tgt_fam != "final") or (
                src_fam == "final_plus_recon" and tgt_fam == "reconstructed_process"
            )
            held_keys = splits[tgt_fam][1] if tgt_fam in splits else None
            src_exclude = held_keys if same_proc else None

            for target in benchmarks:
                sources = [b for b in benchmarks if b != target]
                X = panel_cache.source_matrix(src_fam, sources, src_exclude)
                y = panel_cache.scalar_target(tgt_fam, target, include_keys=held_keys)
                if marker_keep is not None:
                    X = X.loc[[m for m in X.index if m in marker_keep]]
                    y = y.loc[[m for m in y.index if m in marker_keep]]
                if X.empty or y.empty:
                    continue
                res = crossval_ridge(X, y, alpha=alpha, nested_alpha=nested_alpha, groups=groups)
                met = evaluate_predictions(res["y_true"], res["preds"], mask_intercept_artifact=False)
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


def _evaluate_subpanel_from_preds(pred_df: pd.DataFrame, subset_markers: set[str]) -> dict[str, dict[str, float]]:
    sub = pred_df[(pred_df["target_family"] == "reconstructed_process") & (pred_df["marker"].isin(subset_markers))]
    out: dict[str, dict[str, float]] = {}
    for sf in ("native_process", "reconstructed_process", "final"):
        g = sub[sub["source_family"] == sf]
        if g.empty:
            continue
        rhos, mses = [], []
        for _, d in g.groupby("target"):
            if len(d) >= 4 and np.std(d["y_true"]) > 1e-12 and np.std(d["y_pred"]) > 1e-12:
                rhos.append(float(spearmanr(d["y_true"], d["y_pred"]).correlation))
                mses.append(float(np.mean((d["y_true"] - d["y_pred"]) ** 2)))
        if rhos:
            out[sf] = {"mean_spearman": float(np.mean(rhos)), "mean_mse": float(np.mean(mses))}
    return out


def _run_residualized_target_audit(
    panel_cache: _PanelCache,
    final_df: pd.DataFrame,
    benchmarks: list[str],
    family_map: dict[str, str],
    held_keys: set[str],
) -> dict[str, object]:
    """Residualize target Reconstructed Process against target Final strictly inside each outer fold."""
    out: dict[str, object] = {}
    for mode in ("lomo", "lofo"):
        deltas: dict[str, float] = {}
        for target in benchmarks:
            sources = [b for b in benchmarks if b != target]
            X_f = panel_cache.source_matrix("final", sources, None)
            X_fr = panel_cache.source_matrix("final_plus_recon", sources, held_keys)
            y_rec = panel_cache.scalar_target("reconstructed_process", target, include_keys=held_keys)
            y_fin = final_df[target].dropna()
            common = _order_markers(list(set(X_fr.index) & set(y_rec.index) & set(y_fin.index)))
            if len(common) < 6:
                continue
            Xf_arr = X_f.loc[common].values.astype(float)
            Xfr_arr = X_fr.loc[common].values.astype(float)
            yr_arr = y_rec.loc[common].values.astype(float)
            yf_arr = y_fin.loc[common].values.astype(float)
            # Quadratic target-final features [y_fin, y_fin^2] fit strictly on training fold
            Z_fin = np.column_stack([yf_arr, yf_arr ** 2])

            res_true: dict[str, float] = {}
            pred_f: dict[str, float] = {}
            pred_fr: dict[str, float] = {}
            if mode == "lomo":
                n = len(common)
                mask = np.ones(n, dtype=bool)
                for i, m in enumerate(common):
                    mask[i] = False
                    r_tr = yr_arr[mask] - _fit_predict_fold_np(Z_fin[mask], yr_arr[mask], Z_fin[mask], alpha=0.01)
                    r_te = float(yr_arr[i] - _fit_predict_fold_np(Z_fin[mask], yr_arr[mask], Z_fin[i : i + 1], alpha=0.01)[0])
                    res_true[m] = r_te
                    af = select_nested_alpha(Xf_arr[mask], r_tr)
                    afr = select_nested_alpha(Xfr_arr[mask], r_tr)
                    pred_f[m] = float(_fit_predict_fold_np(Xf_arr[mask], r_tr, Xf_arr[i : i + 1], af)[0])
                    pred_fr[m] = float(_fit_predict_fold_np(Xfr_arr[mask], r_tr, Xfr_arr[i : i + 1], afr)[0])
                    mask[i] = True
            else:
                g_arr = np.array([family_map[m] for m in common], dtype=object)
                for g_val in sorted(set(g_arr)):
                    te_m = g_arr == g_val
                    tr_m = ~te_m
                    if tr_m.sum() < 4 or te_m.sum() == 0:
                        continue
                    r_tr = yr_arr[tr_m] - _fit_predict_fold_np(Z_fin[tr_m], yr_arr[tr_m], Z_fin[tr_m], alpha=0.01)
                    r_te_vec = yr_arr[te_m] - _fit_predict_fold_np(Z_fin[tr_m], yr_arr[tr_m], Z_fin[te_m], alpha=0.01)
                    af = select_nested_alpha(Xf_arr[tr_m], r_tr)
                    afr = select_nested_alpha(Xfr_arr[tr_m], r_tr)
                    pf_vec = _fit_predict_fold_np(Xf_arr[tr_m], r_tr, Xf_arr[te_m], af)
                    pfr_vec = _fit_predict_fold_np(Xfr_arr[tr_m], r_tr, Xfr_arr[te_m], afr)
                    for idx_i, rt, pfv, pfrv in zip(np.where(te_m)[0], r_te_vec, pf_vec, pfr_vec):
                        mk = common[idx_i]
                        res_true[mk] = float(rt)
                        pred_f[mk] = float(pfv)
                        pred_fr[mk] = float(pfrv)

            mf = evaluate_predictions(res_true, pred_f, mask_intercept_artifact=False)
            mfr = evaluate_predictions(res_true, pred_fr, mask_intercept_artifact=False)
            deltas[target] = float(mfr["spearman"] - mf["spearman"])
        out[mode] = {
            "per_target_delta_spearman": deltas,
            "positive_targets": int(sum(v > 0 for v in deltas.values() if not np.isnan(v))),
            "n_targets": len(deltas),
        }
    return out


def _run_pairwise_7x7(
    panel_cache: _PanelCache,
    benchmarks: list[str],
    hk_rec: set[str],
) -> pd.DataFrame:
    """Single-source-benchmark to single-target-benchmark LOMO transfer (Supplement S6 / E10)."""
    rows = []
    setups = [
        ("final_to_final", "final", "final", None),
        ("native_to_recon", "native_process", "reconstructed_process", None),
        ("recon_to_recon", "reconstructed_process", "reconstructed_process", hk_rec),
    ]
    for label, sf, tf, excl in setups:
        inc = hk_rec if tf == "reconstructed_process" else None
        for s in benchmarks:
            for t in benchmarks:
                if s == t:
                    continue
                X = panel_cache.source_matrix(sf, [s], excl)
                y = panel_cache.scalar_target(tf, t, include_keys=inc)
                if X.empty or y.empty:
                    continue
                res = crossval_ridge(X, y, alpha=0.1, nested_alpha=True, groups=None)
                met = evaluate_predictions(res["y_true"], res["preds"], mask_intercept_artifact=True)
                rows.append({
                    "matrix": label,
                    "source_benchmark": s,
                    "target_benchmark": t,
                    "n_models": met["n_models"],
                    "mse": met["mse"],
                    "spearman": met["spearman"],
                    "pairwise_acc": met["pairwise_acc"],
                })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_items", required=True)
    ap.add_argument("--clean_master", required=True)
    ap.add_argument("--model_panel", default="schemas/model_panel.csv")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--heldout_frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20260727)
    ap.add_argument("--n_boot", type=int, default=500)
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
    markers = _order_markers(list(set(items["marker"].unique()).union(set(final_df.index))))
    family_map = load_family_map(markers, args.model_panel)
    role_map = load_role_map(args.model_panel)

    shared_cache = _PanelCache(items, final_df, benchmarks)
    shared_splits = {
        tf: split_item_keys_by_benchmark(items, variant_mask(items, tf), seed=args.seed, heldout_frac=args.heldout_frac)
        for tf in PRIMARY_TARGETS if tf != "final"
    }

    edges_lomo, preds_lomo = run_suite(
        items, final_df, benchmarks, family_map, args.alpha, False, "lomo", args.seed, args.heldout_frac,
        cache=shared_cache, splits_override=shared_splits,
    )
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
    sign_p_1s = exact_sign_flip_pvalue(deltas, two_sided=False)
    sign_p_2s = exact_sign_flip_pvalue(deltas, two_sided=True)
    fam_boot = family_cluster_bootstrap(
        preds_lomo, "native_process", "reconstructed_process", "reconstructed_process", family_map, n_boot=args.n_boot, seed=args.seed
    )

    stats: dict[str, object] = {
        "n_benchmarks": len(benchmarks),
        "n_models": len(markers),
        "alpha": args.alpha,
        "seed": args.seed,
        "recon_minus_native_on_recon_target": {
            "mean_delta_spearman": float(np.mean(deltas)) if deltas else float("nan"),
            "per_target_deltas": dict(zip(common_t, deltas)),
            "positive_targets": int(sum(d > 0 for d in deltas)),
            "exact_sign_flip_p_one_sided": sign_p_1s,
            "exact_sign_flip_p_two_sided": sign_p_2s,
            "family_cluster_bootstrap": fam_boot,
        },
    }

    if role_map:
        dense_set = {m for m, r in role_map.items() if r == "dense_anchor"}
        sparse_set = {m for m, r in role_map.items() if r != "dense_anchor"}
        if dense_set and sparse_set:
            stats["subset_confounding_controls"] = {
                "dense_13_identical_items_eval": _evaluate_subpanel_from_preds(preds_lomo, dense_set),
                "sparse_35_frozen_subsets_eval": _evaluate_subpanel_from_preds(preds_lomo, sparse_set),
            }

    if args.run_robustness:
        core_sources = ["final", "native_process", "reconstructed_process", "final_plus_recon"]
        edges_nested, preds_nested = run_suite(
            items, final_df, benchmarks, family_map, args.alpha, True, "lomo", args.seed, args.heldout_frac,
            targets_to_run=["final", "reconstructed_process"],
            sources_to_run=core_sources,
            cache=shared_cache, splits_override=shared_splits,
        )
        edges_nested.to_csv(tr_dir / "process_transfer_edges_nested_alpha.csv", index=False)
        stats["nested_final_plus_recon_vs_final"] = family_cluster_bootstrap(
            preds_nested, "final", "final_plus_recon", "reconstructed_process", family_map, n_boot=args.n_boot, seed=args.seed
        )

        if len(set(family_map.values())) >= 3:
            edges_lofo_fixed, _ = run_suite(
                items, final_df, benchmarks, family_map, args.alpha, False, "lofo", args.seed, args.heldout_frac,
                targets_to_run=["final", "native_process", "reconstructed_process"],
                sources_to_run=core_sources,
                cache=shared_cache, splits_override=shared_splits,
            )
            edges_lofo_fixed.to_csv(tr_dir / "process_transfer_edges_lofo_fixed_alpha.csv", index=False)

            edges_lofo, _ = run_suite(
                items, final_df, benchmarks, family_map, args.alpha, True, "lofo", args.seed, args.heldout_frac,
                targets_to_run=["final", "native_process", "reconstructed_process"],
                sources_to_run=core_sources,
                cache=shared_cache, splits_override=shared_splits,
            )
            edges_lofo.to_csv(tr_dir / "process_transfer_edges_lofo.csv", index=False)

        centered_items = center_task_difficulty(items)
        dc_cache = _PanelCache(centered_items, final_df, benchmarks)
        edges_dc, _ = run_suite(
            centered_items, final_df, benchmarks, family_map, args.alpha, False, "lomo", args.seed, args.heldout_frac,
            targets_to_run=["reconstructed_process"],
            sources_to_run=core_sources,
            cache=dc_cache, splits_override=shared_splits,
        )
        edges_dc.to_csv(tr_dir / "process_transfer_edges_difficulty_centered.csv", index=False)
        dc_macro = edges_dc.groupby("source_family")["spearman"].mean().to_dict()
        dc_mse = edges_dc.groupby("source_family")["mse"].mean().to_dict()
        stats["task_difficulty_centered"] = {
            "native_to_recon_spearman": dc_macro.get("native_process", float("nan")),
            "recon_to_recon_spearman": dc_macro.get("reconstructed_process", float("nan")),
            "native_to_recon_mse": dc_mse.get("native_process", float("nan")),
            "recon_to_recon_mse": dc_mse.get("reconstructed_process", float("nan")),
        }

        # Judge-family exclusion check (exclude Alibaba Qwen & DeepSeek evaluated markers)
        non_judge_markers = {m for m in markers if family_map.get(m) not in {"Alibaba Qwen", "DeepSeek"}}
        if len(non_judge_markers) >= 6 and len(non_judge_markers) < len(markers):
            edges_nj, _ = run_suite(
                items, final_df, benchmarks, family_map, args.alpha, False, "lomo", args.seed, args.heldout_frac,
                marker_keep=non_judge_markers, targets_to_run=["reconstructed_process", "final"],
                sources_to_run=core_sources,
                cache=shared_cache, splits_override=shared_splits,
            )
            edges_nj.to_csv(tr_dir / "process_transfer_edges_exclude_judge_families.csv", index=False)
            nj_macro = edges_nj[edges_nj["target_family"] == "reconstructed_process"].groupby("source_family")["spearman"].mean().to_dict()
            stats["exclude_qwen_deepseek_families"] = {
                "n_models_kept": len(non_judge_markers),
                "native_to_recon_spearman": nj_macro.get("native_process", float("nan")),
                "recon_to_recon_spearman": nj_macro.get("reconstructed_process", float("nan")),
            }

        # Residualized target incremental transfer
        hk_rec = shared_splits["reconstructed_process"][1]
        if len(set(family_map.values())) >= 3:
            stats["residualized_target_incremental_transfer"] = _run_residualized_target_audit(
                shared_cache, final_df, benchmarks, family_map, hk_rec
            )

        # Pairwise 7x7 single-source transfer matrices
        pw_df = _run_pairwise_7x7(shared_cache, benchmarks, hk_rec)
        pw_df.to_csv(tr_dir / "process_transfer_pairwise_7x7.csv", index=False)

    (tr_dir / "transfer_inference_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
