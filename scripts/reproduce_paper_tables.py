#!/usr/bin/env python3
"""One-command reproduction of CrossIRT paper tables from sanitized frozen panel artifacts.

Reproduces (under strict outer-training-fold-only preprocessing):
- Paper Table 4 (Local Criterion Validity: 0.662 vs 0.783; MSE 7.39e-3 vs 3.28e-3)
- Paper Table 5 (3x3 Cross-Benchmark Transfer Matrix: 0.344 vs 0.173, etc., 0 NaNs)
- Paper Table 6 (Reconstruction Ablations & Controls, with intercept-only LOO marked NA)
- SPC / Section 4.2 & Supplement S6 Robustness Controls:
  * Exact target-level sign-flip p = 0.0469 (6/7 positive targets)
  * Matched-item Dense-13 anchors (0.333 vs 0.232) & Sparse-35 subsets (0.356 vs 0.165)
  * Task-difficulty-centered transfer (0.356 vs 0.188)
  * Leave-one-family-out (LOFO: fixed-lambda Recon +0.202 vs Native -0.132; nested Recon +0.074 vs Final -0.014 vs Native -0.460)
  * Judge-family exclusion (excluding Qwen & DeepSeek: Recon rises from 0.344 to 0.420)
  * Strict in-fold nested regularization Final+Recon (0.251) vs Final (0.145)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fmt_num(val: float, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    return f"{val:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen_dir", default=str(REPO_ROOT / "artifacts" / "frozen_panel"))
    ap.add_argument("--model_panel", default=str(REPO_ROOT / "schemas" / "model_panel.csv"))
    ap.add_argument("--output_dir", default=None, help="Optional directory to persist CSV/JSON outputs.")
    ap.add_argument("--skip_robustness", action="store_true", help="Run only main Tables 4–6 for <5s verification.")
    args = ap.parse_args()

    frozen = Path(args.frozen_dir).resolve()
    pq_path = frozen / "process_items_merged.parquet"
    cm_path = frozen / "clean_master_48x7_scores.jsonl"
    if not pq_path.exists() or not cm_path.exists():
        print(f"ERROR: Frozen panel artifacts not found under {frozen}", file=sys.stderr)
        return 1

    tmp_ctx = tempfile.TemporaryDirectory() if args.output_dir is None else None
    out_dir = Path(args.output_dir).resolve() if args.output_dir else Path(tmp_ctx.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        cmd_local = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "fixed_crossirt" / "07_run_local_validity.py"),
            "--process_items", str(pq_path),
            "--clean_master", str(cm_path),
            "--model_panel", str(Path(args.model_panel).resolve()),
            "--output", str(out_dir),
        ]
        subprocess.run(cmd_local, check=True, stdout=subprocess.DEVNULL)

        cmd_transfer = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "fixed_crossirt" / "08_run_transfer_audit.py"),
            "--process_items", str(pq_path),
            "--clean_master", str(cm_path),
            "--model_panel", str(Path(args.model_panel).resolve()),
            "--alpha", "0.1",
            "--seed", "20260727",
            "--n_boot", "500",
            "--output", str(out_dir),
        ]
        if not args.skip_robustness:
            cmd_transfer.append("--run_robustness")
        subprocess.run(cmd_transfer, check=True, stdout=subprocess.DEVNULL)

        loc_sum = pd.read_csv(out_dir / "validation" / "local_validity_summary.csv").set_index("variant")
        tr_sum = pd.read_csv(out_dir / "transfer" / "process_transfer_summary.csv")
        stats = json.loads((out_dir / "transfer" / "transfer_inference_stats.json").read_text(encoding="utf-8"))

        print("=" * 76)
        print("PAPER TABLE 4 — Macro-Averaged Local Criterion Validity (Gate 1)")
        print("=" * 76)
        print(f"{'Representation':26s} | {'MSE (x1e-3)':>12s} | {'Spearman':>10s} | {'Pair Acc.':>10s}")
        print("-" * 76)
        for v_key, label in [("native_process", "Native Process"), ("reconstructed_process", "Reconstructed Process")]:
            r = loc_sum.loc[v_key]
            print(f"{label:26s} | {r['mean_mse']*1e3:12.2f} | {_fmt_num(r['mean_spearman']):>10s} | {_fmt_num(r['mean_pairwise_acc']):>10s}")

        print("\n" + "=" * 76)
        print("PAPER TABLE 5 — Cross-Benchmark Transfer Audit (3x3 Matrix, 0 Missing Cells)")
        print("=" * 76)
        print(f"{'Source':16s} | {'Target':16s} | {'MSE (x1e-3)':>12s} | {'Spearman':>10s} | {'Pair Acc.':>10s} | {'Max NaN':>7s}")
        print("-" * 76)
        piv_tr = tr_sum.set_index(["source_family", "target_family"])
        order_3x3 = [
            ("final", "final", "Final", "Final"),
            ("native_process", "final", "Native", "Final"),
            ("reconstructed_process", "final", "Recon.", "Final"),
            ("final", "native_process", "Final", "Native"),
            ("native_process", "native_process", "Native", "Native"),
            ("reconstructed_process", "native_process", "Recon.", "Native"),
            ("final", "reconstructed_process", "Final", "Recon."),
            ("native_process", "reconstructed_process", "Native", "Recon."),
            ("reconstructed_process", "reconstructed_process", "Recon.", "Recon."),
        ]
        for sf, tf, sl, tl in order_3x3:
            r = piv_tr.loc[(sf, tf)]
            print(f"{sl:16s} | {tl:16s} | {r['mean_mse']*1e3:12.2f} | {_fmt_num(r['mean_spearman']):>10s} | {_fmt_num(r['mean_pairwise_acc']):>10s} | {r['max_missing_rate']:7.3f}")

        print("\n" + "=" * 76)
        print("PAPER TABLE 6 — Reconstruction Ablations & Controls (Target = Recon.)")
        print("=" * 76)
        print(f"{'Source':18s} | {'Local rho':>10s} | {'MSE (x1e-3)':>12s} | {'Cross rho':>10s} | {'Pair Acc.':>10s}")
        print("-" * 76)
        abl_rows = [
            ("native_process", "Native"),
            ("recon_det", "Recon. det."),
            ("reconstructed_process", "Recon. sem."),
            ("sem_only", "Sem.-only"),
            ("random_process_control", "Random"),
            ("semantic_shuffle_control", "Shuffled sem."),
        ]
        for sf, sl in abl_rows:
            loc_rho = loc_sum.loc[sf, "mean_spearman"] if sf in loc_sum.index else float("nan")
            r = piv_tr.loc[(sf, "reconstructed_process")]
            print(f"{sl:18s} | {_fmt_num(loc_rho):>10s} | {r['mean_mse']*1e3:12.2f} | {_fmt_num(r['mean_spearman']):>10s} | {_fmt_num(r['mean_pairwise_acc']):>10s}")

        rmn = stats["recon_minus_native_on_recon_target"]
        print("\n" + "=" * 76)
        print("STATISTICAL & ROBUSTNESS CHECKS (Section 4.2 & Supplement S6)")
        print("=" * 76)
        print(f"  Exact target-wise sign-flip (Recon vs Native): Δρ = {rmn['mean_delta_spearman']:+.3f} "
              f"({rmn['positive_targets']}/7 positive, two-sided p = {rmn['exact_sign_flip_p_two_sided']:.4f})")
        if "subset_confounding_controls" in stats:
            d13 = stats["subset_confounding_controls"]["dense_13_identical_items_eval"]
            s35 = stats["subset_confounding_controls"]["sparse_35_frozen_subsets_eval"]
            print(f"  Dense-13 (identical items) : Native->Recon ρ = {d13['native_process']['mean_spearman']:.3f} "
                  f"vs Recon->Recon ρ = {d13['reconstructed_process']['mean_spearman']:.3f}")
            print(f"  Sparse-35 (frozen subsets) : Native->Recon ρ = {s35['native_process']['mean_spearman']:.3f} "
                  f"vs Recon->Recon ρ = {s35['reconstructed_process']['mean_spearman']:.3f}")
        if not args.skip_robustness:
            dc = stats.get("task_difficulty_centered", {})
            print(f"  Task-difficulty centered   : Native->Recon ρ = {dc.get('native_to_recon_spearman', float('nan')):.3f} "
                  f"vs Recon->Recon ρ = {dc.get('recon_to_recon_spearman', float('nan')):.3f}")
            nj = stats.get("exclude_qwen_deepseek_families", {})
            print(f"  Exclude Qwen & DeepSeek    : Native->Recon ρ = {nj.get('native_to_recon_spearman', float('nan')):.3f} "
                  f"vs Recon->Recon ρ = {nj.get('recon_to_recon_spearman', float('nan')):.3f}")
            edges_nested = pd.read_csv(out_dir / "transfer" / "process_transfer_edges_nested_alpha.csv")
            nm = edges_nested[edges_nested["target_family"] == "reconstructed_process"].groupby("source_family")["spearman"].mean()
            print(f"  Strict Nested Ridge (LOMO) : Native->Recon ρ = {nm['native_process']:.3f}, Final->Recon ρ = {nm['final']:.3f}, "
                  f"Recon->Recon ρ = {nm['reconstructed_process']:.3f}, Final+Recon->Recon ρ = {nm['final_plus_recon']:.3f}")
            edges_lofo_f = pd.read_csv(out_dir / "transfer" / "process_transfer_edges_lofo_fixed_alpha.csv")
            lmf = edges_lofo_f[edges_lofo_f["target_family"] == "reconstructed_process"].groupby("source_family")["spearman"].mean()
            print(f"  LOFO (fixed λ = 0.1)       : Native->Recon ρ = {lmf['native_process']:.3f}, "
                  f"Final->Recon ρ = {lmf['final']:.3f}, Recon->Recon ρ = {lmf['reconstructed_process']:.3f}")
            edges_lofo = pd.read_csv(out_dir / "transfer" / "process_transfer_edges_lofo.csv")
            lm = edges_lofo[edges_lofo["target_family"] == "reconstructed_process"].groupby("source_family")["spearman"].mean()
            print(f"  LOFO (strict nested λ)     : Native->Recon ρ = {lm['native_process']:.3f}, "
                  f"Final->Recon ρ = {lm['final']:.3f}, Recon->Recon ρ = {lm['reconstructed_process']:.3f}")

        # Core numerical assertions against reported paper numbers
        assert abs(loc_sum.loc["native_process", "mean_spearman"] - 0.662) < 1.5e-3
        assert abs(loc_sum.loc["reconstructed_process", "mean_spearman"] - 0.782) < 1.5e-3
        assert abs(piv_tr.loc[("final", "final"), "mean_spearman"] - 0.300) < 1.5e-3
        assert abs(piv_tr.loc[("native_process", "reconstructed_process"), "mean_spearman"] - 0.173) < 1.5e-3
        assert abs(piv_tr.loc[("reconstructed_process", "reconstructed_process"), "mean_spearman"] - 0.344) < 1.5e-3
        assert abs(piv_tr.loc[("recon_det", "reconstructed_process"), "mean_spearman"] - 0.325) < 1.5e-3
        assert abs(piv_tr.loc[("random_process_control", "reconstructed_process"), "mean_spearman"] - (-0.178)) < 1.5e-3
        assert abs(piv_tr.loc[("semantic_shuffle_control", "reconstructed_process"), "mean_spearman"] - (-0.075)) < 1.5e-3
        assert abs(rmn["exact_sign_flip_p_two_sided"] - 0.046875) < 1e-4
        print("\nAll paper table assertions PASSED.")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
