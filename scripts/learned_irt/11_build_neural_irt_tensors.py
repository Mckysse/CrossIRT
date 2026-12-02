#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def _apply_item_splits(long_df: pd.DataFrame, seeds: list[int], train_frac: float, valid_frac: float) -> pd.DataFrame:
    grp_cols = ["benchmark", "process_source_type", "process_family"]
    all_parts = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        keys = long_df[["item_key"] + grp_cols].drop_duplicates()
        parts = []
        for _, sub in keys.groupby(grp_cols):
            uniq = sub["item_key"].values
            n = len(uniq)
            perm = rng.permutation(n)
            n_tr = max(1, int(round(n * train_frac))) if n >= 3 else max(1, n - 1)
            n_va = max(0, min(n - n_tr, int(round(n * valid_frac))))
            split_arr = np.full(n, "test", dtype=object)
            split_arr[perm[:n_tr]] = "train"
            split_arr[perm[n_tr : n_tr + n_va]] = "valid"
            if (split_arr == "valid").sum() == 0 and n >= 2:
                split_arr[perm[-1]] = "valid"
            parts.append(pd.DataFrame({"item_key": uniq, "item_split": split_arr}))
        manifest = pd.concat(parts, axis=0, ignore_index=True)
        manifest["split_seed"] = seed
        all_parts.append(manifest)
    return pd.concat(all_parts, axis=0, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--process_long", required=True)
    ap.add_argument("--feature_panel", required=True)
    ap.add_argument("--split_seeds", default="20260724")
    ap.add_argument("--train_frac", type=float, default=0.6)
    ap.add_argument("--valid_frac", type=float, default=0.2)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.split_seeds.split(",") if s.strip()]
    out_root = Path(args.output).resolve()
    tens_dir = out_root / "neural_tensors"
    meta_dir = out_root / "metadata"
    tens_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    long_all = pd.read_parquet(args.process_long)
    fp = pd.read_csv(args.feature_panel)
    role_map = fp[["marker", "role", "family", "provider"]].drop_duplicates(subset=["marker"]).rename(columns={"family": "model_family"})
    long_all = long_all.merge(role_map, on="marker", how="left", suffixes=("", "_fp"))
    long_all["role"] = long_all["role"].fillna("dense_anchor")
    long_all["model_family"] = long_all["model_family"].fillna("unknown")
    long_all["provider"] = np.where(long_all["provider"].astype(str).str.len() > 0, long_all["provider"], long_all["provider_fp"].fillna("unknown"))
    long_all = long_all.drop(columns=[c for c in long_all.columns if c.endswith("_fp")])

    long_all["score01"] = pd.to_numeric(long_all["score_raw"], errors="coerce").clip(1e-4, 1.0 - 1e-4)
    long_all = long_all.dropna(subset=["score01"]).reset_index(drop=True)
    med = long_all.groupby(["benchmark", "process_source_type"])["score01"].transform("median")
    long_all["score_bin"] = (long_all["score01"] >= med).astype(int)

    model_vocab = {m: i for i, m in enumerate(sorted(long_all["marker"].astype(str).unique()))}
    item_vocab = {k: i for i, k in enumerate(sorted(long_all["item_key"].astype(str).unique()))}
    feature_vocab = {
        c: {v: i for i, v in enumerate(sorted(long_all[c].astype(str).fillna("").unique()))}
        for c in ("benchmark", "process_source_type", "process_family", "step_group", "step_type", "dim")
    }

    long_all["marker_id"] = long_all["marker"].map(model_vocab).astype(int)
    long_all["item_id"] = long_all["item_key"].map(item_vocab).astype(int)
    long_all["source_or_target"] = "source"
    long_all.insert(0, "row_id", np.arange(len(long_all)))

    manifest = _apply_item_splits(long_all, seeds, args.train_frac, args.valid_frac)
    long_all.to_parquet(tens_dir / "process_response_long.parquet", index=False)
    manifest.to_parquet(tens_dir / "item_split_manifest.parquet", index=False)
    (tens_dir / "model_vocab.json").write_text(json.dumps(model_vocab, indent=2), encoding="utf-8")
    (tens_dir / "item_vocab.json").write_text(json.dumps(item_vocab), encoding="utf-8")
    (tens_dir / "feature_vocab.json").write_text(json.dumps(feature_vocab, indent=2), encoding="utf-8")

    audit = {
        "n_rows": int(len(long_all)),
        "n_models": len(model_vocab),
        "n_items": len(item_vocab),
        "by_ptype": {k: int(v) for k, v in long_all.groupby("process_source_type").size().items()},
    }
    (meta_dir / "neural_tensor_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[tensors] wrote {len(long_all):,} rows -> {tens_dir}", flush=True)


if __name__ == "__main__":
    main()
