#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

TARGET_COL_MAP = {
    "linked_final": "linked_final_z",
    "native_final": "native_final_z",
    "old_process": "old_process_score_z",
    "new_process": "new_process_score_z",
}


def _fit_head(head: str, Xtr: np.ndarray, ytr: np.ndarray, seed: int):
    if head == "ridge":
        m = Ridge(alpha=1.0)
    elif head == "group_balanced_ridge":
        m = Ridge(alpha=10.0)
    else:
        m = MLPRegressor(hidden_layer_sizes=(16,), activation="relu", max_iter=500, random_state=seed)
    return m.fit(Xtr, ytr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measurement_dir", required=True)
    ap.add_argument("--feature_panel", required=True)
    ap.add_argument("--target_benchmark", required=True)
    ap.add_argument("--split_seed", type=int, default=20260724)
    ap.add_argument("--architecture", default="neural_2pl")
    ap.add_argument("--response_loss", default="soft_bce")
    ap.add_argument("--process_source_type", default="np2_hard_plus_semantic")
    ap.add_argument("--transfer_head", default="ridge", choices=["ridge", "group_balanced_ridge", "small_mlp"])
    ap.add_argument("--target_type", default="new_process", choices=list(TARGET_COL_MAP.keys()))
    ap.add_argument("--eval_mode", default="lomo", choices=["lomo", "lofo"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    job_id = f"{args.target_benchmark}__seed{args.split_seed}__{args.architecture}__{args.response_loss}__{args.process_source_type}"
    ab_path = Path(args.measurement_dir).resolve() / job_id / "abilities.parquet"
    if not ab_path.exists():
        raise FileNotFoundError(str(ab_path))

    ab = pd.read_parquet(ab_path)
    theta_cols = [c for c in ab.columns if c.startswith("theta_")]
    fp = pd.read_csv(args.feature_panel)
    tgt_col = TARGET_COL_MAP[args.target_type]
    fp_t = fp[(fp["benchmark"] == args.target_benchmark) & fp[tgt_col].notna()][["marker", "family", tgt_col]].copy()
    ds = fp_t.merge(ab[["marker"] + theta_cols], on="marker", how="inner")
    if len(ds) < 5:
        return

    X = ds[theta_cols].values.astype(np.float32)
    y = ds[tgt_col].values.astype(np.float32)
    markers = ds["marker"].astype(str).values
    groups = markers if args.eval_mode == "lomo" else ds["family"].astype(str).values

    yt_all, yp_all = [], []
    edges = []
    preds_rows = []
    for g in sorted(set(groups)):
        mask = groups == g
        if mask.sum() == 0 or (~mask).sum() < 3:
            continue
        reg = _fit_head(args.transfer_head, X[~mask], y[~mask], args.split_seed)
        yhat = reg.predict(X[mask])
        yt_all.append(y[mask])
        yp_all.append(yhat)
        for mk, yv, pv in zip(markers[mask], y[mask], yhat):
            preds_rows.append({
                "target_benchmark": args.target_benchmark,
                "split_seed": args.split_seed,
                "architecture": args.architecture,
                "response_loss": args.response_loss,
                "process_source_type": args.process_source_type,
                "transfer_head": args.transfer_head,
                "target_type": args.target_type,
                "eval_mode": args.eval_mode,
                "held_out_group": g,
                "marker": mk,
                "y_true": float(yv),
                "y_pred": float(pv),
            })

    if not yt_all:
        return
    yt = np.concatenate(yt_all)
    yp = np.concatenate(yp_all)
    ok_var = np.std(yt) > 1e-8 and np.std(yp) > 1e-8
    edges.append({
        "target_benchmark": args.target_benchmark,
        "split_seed": args.split_seed,
        "architecture": args.architecture,
        "response_loss": args.response_loss,
        "process_source_type": args.process_source_type,
        "transfer_head": args.transfer_head,
        "target_type": args.target_type,
        "eval_mode": args.eval_mode,
        "held_out_group": "__aggregated__",
        "n_models": int(len(yt)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
        "pearson": float(pearsonr(yt, yp)[0]) if ok_var else float("nan"),
        "spearman": float(spearmanr(yt, yp).correlation) if ok_var else float("nan"),
    })

    out_dir = Path(args.output).resolve() / "neural_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{job_id}__{args.transfer_head}__{args.target_type}__{args.eval_mode}"
    pd.DataFrame(edges).to_csv(out_dir / f"edges__{tag}.csv", index=False)
    pd.DataFrame(preds_rows).to_csv(out_dir / f"preds__{tag}.csv", index=False)


if __name__ == "__main__":
    main()
