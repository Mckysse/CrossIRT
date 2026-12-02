from __future__ import annotations

import json
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

PUBLIC_PREFIX_FAMILIES = (
    ("qwen", "Alibaba Qwen"),
    ("anthropic", "Anthropic Claude"),
    ("claude", "Anthropic Claude"),
    ("gpt-", "OpenAI GPT"),
    ("o1-", "OpenAI GPT"),
    ("o3-", "OpenAI GPT"),
    ("o4-", "OpenAI GPT"),
    ("ernie", "Baidu ERNIE"),
    ("deepseek", "DeepSeek"),
    ("doubao", "ByteDance Doubao"),
    ("minimax", "MiniMax"),
    ("kimi", "Moonshot Kimi"),
    ("moonshot", "Moonshot Kimi"),
    ("gemini", "Google Gemini"),
    ("hunyuan", "Tencent Hunyuan"),
    ("hy3", "Tencent Hunyuan"),
    ("grok", "xAI Grok"),
    ("mimo", "Xiaomi MiMo"),
    ("glm", "Zhipu GLM"),
)


def load_final_scores(clean_master: Path) -> pd.DataFrame:
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    with open(clean_master, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            bench = r.get("benchmark")
            model_id = r.get("marker") or r.get("model_id")
            sc = r.get("score01") if r.get("score01") is not None else r.get("score")
            if bench and model_id and sc is not None:
                agg[(str(bench), str(model_id))].append(float(sc))
    rows = [{"benchmark": b, "marker": m, "final_score": float(np.mean(v))} for (b, m), v in agg.items() if v]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot(index="marker", columns="benchmark", values="final_score")


def load_family_map(markers: list[str], model_panel: str | Path | None = None) -> dict[str, str]:
    explicit: dict[str, str] = {}
    if model_panel and Path(model_panel).exists():
        p = Path(model_panel)
        if p.suffix in {".yaml", ".yml"}:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            for m in cfg.get("models") or []:
                if "model_id" in m and "family" in m:
                    explicit[str(m["model_id"])] = str(m["family"])
        else:
            df = pd.read_csv(p)
            id_col = "model_id" if "model_id" in df.columns else "marker"
            if id_col in df.columns and "family" in df.columns:
                explicit = dict(zip(df[id_col].astype(str), df["family"].astype(str)))

    out: dict[str, str] = {}
    for m in markers:
        if m in explicit:
            out[m] = explicit[m]
            continue
        low = m.lower()
        matched = None
        for prefix, fam in PUBLIC_PREFIX_FAMILIES:
            if low.startswith(prefix) or f"/{prefix}" in low:
                matched = fam
                break
        out[m] = matched if matched else m.split("-")[0]
    return out


def variant_mask(items: pd.DataFrame, variant: str) -> pd.Series:
    ok_leak = items["leakage_risk"].astype(str) != "quarantine_final"
    ok_score = items["score01"].notna()
    ic = items["item_class"].astype(str)
    src = items["score_source"].astype(str)
    if variant in {"native_process", "old_process"}:
        return ok_leak & ok_score & (ic.isin(["native_aux"]) | src.isin(["native_aux", "merged_step_node"]))
    if variant in {"recon_det", "new_hard_anchor"}:
        return ok_leak & ok_score & (ic == "hard_anchor")
    if variant in {"sem_only", "new_semantic_blinded"}:
        return ok_leak & ok_score & (ic == "semantic_blinded")
    if variant in {"reconstructed_process", "new_hard_plus_semantic", "recon_profile"}:
        return ok_leak & ok_score & ic.isin(["hard_anchor", "semantic_blinded"])
    raise ValueError(f"Unknown variant: {variant}")


def center_task_difficulty(items: pd.DataFrame) -> pd.DataFrame:
    out = items.copy()
    valid = out["score01"].notna()
    task_means = out.loc[valid].groupby(["benchmark", "task_id"])["score01"].transform("mean")
    global_means = out.loc[valid].groupby("benchmark")["score01"].transform("mean")
    out.loc[valid, "score01"] = (out.loc[valid, "score01"] - task_means + global_means).clip(0.0, 1.0)
    return out


def split_item_keys_by_benchmark(items: pd.DataFrame, mask: pd.Series, seed: int = 20260724, heldout_frac: float = 0.5) -> tuple[set[str], set[str]]:
    rng = np.random.default_rng(seed)
    sub = items[mask]
    train_keys: set[str] = set()
    held_keys: set[str] = set()
    for _, grp in sub.groupby("benchmark"):
        keys = sorted(grp["item_key"].astype(str).unique().tolist())
        perm = rng.permutation(len(keys))
        n_hold = max(1, int(round(len(keys) * heldout_frac))) if len(keys) >= 2 else len(keys)
        for i in perm[:n_hold]:
            held_keys.add(keys[i])
        for i in perm[n_hold:]:
            train_keys.add(keys[i])
        if not train_keys and held_keys:
            train_keys.update(held_keys)
    return train_keys, held_keys


def build_family_feature_block(items: pd.DataFrame, variant: str, benchmarks: list[str], exclude_keys: set[str] | None = None, seed: int = 11) -> pd.DataFrame:
    base_variant = "reconstructed_process" if variant == "random_process_control" else ("sem_only" if variant == "semantic_shuffle_control" else variant)
    sub = items[variant_mask(items, base_variant) & items["benchmark"].isin(benchmarks)].copy()
    if exclude_keys:
        sub = sub[~sub["item_key"].isin(exclude_keys)]
    if sub.empty:
        return pd.DataFrame()
    sub["process_family"] = sub["process_family"].fillna("unknown").astype(str)
    piv = sub.groupby(["marker", "benchmark", "process_family"])["score01"].mean().unstack(["benchmark", "process_family"])
    piv.columns = [f"{b}::{f}" for b, f in piv.columns]
    if variant in {"random_process_control", "semantic_shuffle_control"}:
        rng = np.random.default_rng(seed if variant == "random_process_control" else seed + 18)
        for col in piv.columns:
            vals = piv[col].values.copy()
            rng.shuffle(vals)
            piv[col] = vals
    return piv


def build_scalar_target(items: pd.DataFrame, final_df: pd.DataFrame, target_family: str, benchmark: str, include_keys: set[str] | None = None) -> pd.Series:
    if target_family == "final":
        return final_df[benchmark].dropna() if benchmark in final_df.columns else pd.Series(dtype=float)
    sub = items[variant_mask(items, target_family) & (items["benchmark"] == benchmark)].copy()
    if include_keys:
        sub = sub[sub["item_key"].isin(include_keys)]
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.groupby("marker")["score01"].mean()


def pairwise_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(y_true)
    if n < 2 or np.nanstd(y_pred) < 1e-12:
        return float("nan")
    dy = y_true[:, None] - y_true[None, :]
    dp = y_pred[:, None] - y_pred[None, :]
    tri = np.triu(np.ones((n, n), dtype=bool), k=1)
    dy, dp = dy[tri], dp[tri]
    valid = np.abs(dy) > 1e-12
    if not valid.any():
        return float("nan")
    return float((np.sign(dy[valid]) == np.sign(dp[valid])).mean())


def evaluate_predictions(y_true: dict[str, float], y_pred: dict[str, float]) -> dict[str, float]:
    sy = pd.Series(y_true, dtype=float)
    sp = pd.Series(y_pred, dtype=float).reindex(sy.index)
    ok = sy.notna() & sp.notna()
    sy, sp = sy[ok], sp[ok]
    n = len(sy)
    if n < 3:
        return {"n_models": n, "mse": float("nan"), "spearman": float("nan"), "pairwise_acc": float("nan")}
    yv, pv = sy.values, sp.values
    mse = float(np.mean((yv - pv) ** 2))
    if np.std(yv) < 1e-12 or np.std(pv) < 1e-12:
        rho = float("nan")
        pw = float("nan")
    else:
        rho = float(spearmanr(yv, pv).correlation)
        pw = pairwise_accuracy(yv, pv)
    return {"n_models": n, "mse": mse, "spearman": rho, "pairwise_acc": pw}


def _fit_predict_fold_np(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    valid_mask = ~np.all(np.isnan(Xtr), axis=0)
    if not valid_mask.any():
        return np.full(len(Xte), float(np.mean(ytr)), dtype=float)
    Xtr_v = Xtr[:, valid_mask].copy()
    col_means = np.nanmean(Xtr_v, axis=0)
    inds = np.where(np.isnan(Xtr_v))
    if len(inds[0]) > 0:
        Xtr_v[inds] = np.take(col_means, inds[1])
    stds = np.std(Xtr_v, axis=0, ddof=0)
    keep = stds > 1e-12
    if not keep.any():
        return np.full(len(Xte), float(np.mean(ytr)), dtype=float)
    Xtr_k = Xtr_v[:, keep]
    Xte_v = Xte[:, valid_mask][:, keep].copy()
    means_k = col_means[keep]
    te_nan = np.where(np.isnan(Xte_v))
    if len(te_nan[0]) > 0:
        Xte_v[te_nan] = np.take(means_k, te_nan[1])
    x_mean = Xtr_k.mean(axis=0)
    y_mean = float(ytr.mean())
    Xc = Xtr_k - x_mean
    yc = ytr - y_mean
    p = Xc.shape[1]
    coef = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(p), Xc.T @ yc)
    return (Xte_v - x_mean) @ coef + y_mean


def select_nested_alpha(Xtr: np.ndarray, ytr: np.ndarray, alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)) -> float:
    n = len(Xtr)
    if n < 5:
        return 0.1
    errs = {a: 0.0 for a in alphas}
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        X_in, y_in = Xtr[mask], ytr[mask]
        X_ho = Xtr[i : i + 1]
        yi = float(ytr[i])
        for a in alphas:
            pred = float(_fit_predict_fold_np(X_in, y_in, X_ho, a)[0])
            errs[a] += (yi - pred) ** 2
        mask[i] = True
    return float(min(alphas, key=lambda a: errs[a]))


def crossval_ridge(
    X: pd.DataFrame,
    y: pd.Series,
    alpha: float = 0.1,
    nested_alpha: bool = False,
    groups: dict[str, str] | None = None,
    min_models: int = 5,
) -> dict[str, object]:
    common = sorted(set(X.index).intersection(set(y.dropna().index)))
    if len(common) < min_models or X.shape[1] < 1:
        return {"n_models": len(common), "n_features": int(X.shape[1]), "missing_rate": float("nan"), "preds": {}, "y_true": {}}
    Xc = X.loc[common]
    yc = y.loc[common].astype(float)
    X_arr = Xc.values.astype(float)
    y_arr = yc.values.astype(float)
    miss_rate = float(np.isnan(X_arr).mean())

    preds: dict[str, float] = {}
    n = len(common)
    if groups is None:
        mask = np.ones(n, dtype=bool)
        for i, m in enumerate(common):
            mask[i] = False
            Xtr, ytr = X_arr[mask], y_arr[mask]
            a_use = select_nested_alpha(Xtr, ytr) if nested_alpha else alpha
            preds[m] = float(_fit_predict_fold_np(Xtr, ytr, X_arr[i : i + 1], a_use)[0])
            mask[i] = True
    else:
        g_arr = np.array([groups[m] for m in common], dtype=object)
        for g_val in sorted(set(g_arr)):
            te_mask = g_arr == g_val
            tr_mask = ~te_mask
            if tr_mask.sum() < 3 or te_mask.sum() == 0:
                continue
            Xtr, ytr = X_arr[tr_mask], y_arr[tr_mask]
            a_use = select_nested_alpha(Xtr, ytr) if nested_alpha else alpha
            p_vals = _fit_predict_fold_np(Xtr, ytr, X_arr[te_mask], a_use)
            for idx_i, pv in zip(np.where(te_mask)[0], p_vals):
                preds[common[idx_i]] = float(pv)

    return {"n_models": len(common), "n_features": int(Xc.shape[1]), "missing_rate": miss_rate, "preds": preds, "y_true": yc.to_dict()}


def exact_sign_flip_pvalue(deltas: list[float]) -> float:
    arr = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
    k = len(arr)
    if k == 0:
        return float("nan")
    obs = float(np.mean(arr))
    signs = np.asarray(list(product([-1.0, 1.0], repeat=k)), dtype=float)
    null_means = (signs * arr[None, :]).mean(axis=1)
    return float((null_means >= obs - 1e-12).mean())


def family_cluster_bootstrap(
    pred_df: pd.DataFrame,
    source_a: str,
    source_b: str,
    target_family: str,
    family_map: dict[str, str],
    n_boot: int = 1000,
    seed: int = 20260724,
) -> dict[str, float]:
    sub = pred_df[(pred_df["target_family"] == target_family) & (pred_df["source_family"].isin([source_a, source_b]))].copy()
    if sub.empty:
        return {"delta_rho_mean": float("nan"), "delta_rho_ci_lo": float("nan"), "delta_rho_ci_hi": float("nan"), "delta_mse_ci_lo": float("nan"), "delta_mse_ci_hi": float("nan")}
    sub["model_family"] = sub["marker"].map(family_map).fillna("unknown")
    fams = sorted(sub["model_family"].unique())
    if len(fams) < 2:
        return {"delta_rho_mean": float("nan"), "delta_rho_ci_lo": float("nan"), "delta_rho_ci_hi": float("nan"), "delta_mse_ci_lo": float("nan"), "delta_mse_ci_hi": float("nan")}

    rng = np.random.default_rng(seed)
    d_rhos = []
    d_mses = []
    targets = sorted(sub["target"].unique())

    piv = sub.pivot_table(index=["target", "marker", "model_family"], columns="source_family", values=["y_true", "y_pred"]).reset_index()
    piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
    ya_col, pa_col, pb_col = f"y_true_{source_a}", f"y_pred_{source_a}", f"y_pred_{source_b}"
    if pa_col not in piv.columns or pb_col not in piv.columns:
        return {"delta_rho_mean": float("nan"), "delta_rho_ci_lo": float("nan"), "delta_rho_ci_hi": float("nan"), "delta_mse_ci_lo": float("nan"), "delta_mse_ci_hi": float("nan")}

    by_fam = {f: piv[piv["model_family"] == f] for f in fams}
    for _ in range(n_boot):
        picked = rng.choice(fams, size=len(fams), replace=True)
        boot = pd.concat([by_fam[f] for f in picked], axis=0, ignore_index=True)
        t_dr, t_dm = [], []
        for t in targets:
            bt = boot[boot["target"] == t]
            if len(bt) < 4:
                continue
            yt = bt[ya_col].values
            pa = bt[pa_col].values
            pb = bt[pb_col].values
            if np.std(yt) > 1e-12 and np.std(pa) > 1e-12 and np.std(pb) > 1e-12:
                ra = spearmanr(yt, pa).correlation
                rb = spearmanr(yt, pb).correlation
                t_dr.append(rb - ra)
            ma = np.mean((yt - pa) ** 2)
            mb = np.mean((yt - pb) ** 2)
            t_dm.append(mb - ma)
        if t_dr:
            d_rhos.append(float(np.mean(t_dr)))
        if t_dm:
            d_mses.append(float(np.mean(t_dm)))

    if not d_rhos:
        return {"delta_rho_mean": float("nan"), "delta_rho_ci_lo": float("nan"), "delta_rho_ci_hi": float("nan"), "delta_mse_ci_lo": float("nan"), "delta_mse_ci_hi": float("nan")}
    return {
        "delta_rho_mean": float(np.mean(d_rhos)),
        "delta_rho_ci_lo": float(np.percentile(d_rhos, 2.5)),
        "delta_rho_ci_hi": float(np.percentile(d_rhos, 97.5)),
        "delta_mse_ci_lo": float(np.percentile(d_mses, 2.5)) if d_mses else float("nan"),
        "delta_mse_ci_hi": float(np.percentile(d_mses, 97.5)) if d_mses else float("nan"),
    }


def export_neural_feature_panel(items: pd.DataFrame, final_df: pd.DataFrame, family_map: dict[str, str], role_map: dict[str, str], out_csv: Path) -> None:
    benchmarks = sorted(set(items["benchmark"].unique()).union(set(final_df.columns)))
    markers = sorted(set(items["marker"].unique()).union(set(final_df.index)))

    old_sub = items[variant_mask(items, "native_process")]
    new_sub = items[variant_mask(items, "reconstructed_process")]
    old_means = old_sub.groupby(["benchmark", "marker"])["score01"].mean() if not old_sub.empty else pd.Series(dtype=float)
    new_means = new_sub.groupby(["benchmark", "marker"])["score01"].mean() if not new_sub.empty else pd.Series(dtype=float)

    rows = []
    for b in benchmarks:
        f_ser = final_df[b] if b in final_df.columns else pd.Series(dtype=float)
        o_ser = old_means.loc[b] if (not old_means.empty and b in old_means.index.get_level_values(0)) else pd.Series(dtype=float)
        n_ser = new_means.loc[b] if (not new_means.empty and b in new_means.index.get_level_values(0)) else pd.Series(dtype=float)

        def _z(s: pd.Series) -> pd.Series:
            if len(s) < 2 or float(s.std(ddof=0)) < 1e-12:
                return pd.Series(0.0, index=s.index)
            return (s - float(s.mean())) / float(s.std(ddof=0))

        fz, oz, nz = _z(f_ser.dropna()), _z(o_ser.dropna()), _z(n_ser.dropna())
        for m in markers:
            fam = family_map.get(m, "unknown")
            rows.append({
                "marker": m,
                "benchmark": b,
                "role": role_map.get(m, "dense_anchor"),
                "family": fam,
                "provider": fam,
                "native_final_raw": float(f_ser.get(m, np.nan)),
                "native_final_z": float(fz.get(m, np.nan)),
                "linked_final_z": float(fz.get(m, np.nan)),
                "old_process_score_z": float(oz.get(m, np.nan)),
                "new_process_score_z": float(nz.get(m, np.nan)),
            })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
