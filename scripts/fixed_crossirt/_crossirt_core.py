"""Core CrossIRT linking, in-fold Ridge estimation, and statistical inference utilities.

Corresponds to Paper Section 3.2–3.4 (Formal Setup, Two Validity Gates, Evaluation Metrics)
and Technical Supplement Section S3 & Section S6.
"""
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

# Canonical 48-marker order (using Supplementary Table 3 publication names),
# preserving deterministic column-permutation seeds for negative controls.
CANONICAL_PUBLIC_PANEL_ORDER = (
    "qwen3-max", "qwen3.5-flash", "qwen3.5-plus", "qwen3.6-plus", "qwen3.7-plus",
    "anthropic-claude-haiku-4.5", "anthropic-claude-4.6", "anthropic-claude-4.7",
    "anthropic-claude-4.8", "anthropic-claude-sonnet-4.6",
    "GPT-5", "GPT-5.2", "GPT-5.5", "GPT-OSS-120B", "o4-mini",
    "ERNIE-5.0-Thinking-Preview", "ERNIE-5.1",
    "DeepSeek-Chat", "DeepSeek-Reasoner", "DeepSeek-v4-Flash", "DeepSeek-v4-Pro",
    "Doubao-Seed-1.6", "Doubao-Seed-1.6-Flash", "Doubao-Seed-1.6-Thinking",
    "Doubao-Seed-2.0-Lite", "Doubao-Seed-2.0-Pro",
    "MiniMax-M2.1", "MiniMax-M2.5", "MiniMax-M2.7", "MiniMax-M3",
    "Kimi-K2.5", "Kimi-K2.6",
    "Gemini-2.5-Flash", "Gemini-2.5-Pro", "Gemini-3.1-Flash-Lite",
    "Gemini-3.1-Pro-Preview", "Gemini-3.5-Flash",
    "Hunyuan-Hy3-Preview",
    "Grok-4-Fast-Non-Reasoning", "Grok-4", "Grok-4.20-beta-0309-Non-Reasoning",
    "MiMo-v2.5", "MiMo-v2.5-Pro",
    "GLM-4.5", "GLM-4.6", "GLM-4.7", "GLM-5", "GLM-5.1",
)
_CANONICAL_RANK = {m: i for i, m in enumerate(CANONICAL_PUBLIC_PANEL_ORDER)}


def _order_markers(index_vals: list[str]) -> list[str]:
    return sorted(index_vals, key=lambda m: (_CANONICAL_RANK.get(m, 10_000), m))


def is_frozen_publication_bank(items: pd.DataFrame) -> bool:
    if "score_source" not in items.columns:
        return False
    srcs = set(items["score_source"].dropna().astype(str).unique())
    return bool(srcs) and srcs.issubset({"merged_step_node", "native", "llm_judge_avg"})


def load_final_scores(clean_master: Path) -> pd.DataFrame:
    if clean_master.suffix.lower() == ".csv":
        df = pd.read_csv(clean_master)
        m_col = "marker" if "marker" in df.columns else "model_id"
        s_col = "score01" if "score01" in df.columns else ("final_score" if "final_score" in df.columns else "primary_score")
        piv = df.pivot_table(index=m_col, columns="benchmark", values=s_col, aggfunc="mean")
        return piv.loc[_order_markers(list(piv.index))]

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
    piv = pd.DataFrame(rows).pivot(index="marker", columns="benchmark", values="final_score")
    return piv.loc[_order_markers(list(piv.index))]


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


def load_role_map(model_panel: str | Path | None = None) -> dict[str, str]:
    if model_panel and Path(model_panel).exists() and Path(model_panel).suffix.lower() == ".csv":
        df = pd.read_csv(model_panel)
        id_col = "model_id" if "model_id" in df.columns else "marker"
        if id_col in df.columns and "coverage_role" in df.columns:
            return dict(zip(df[id_col].astype(str), df["coverage_role"].astype(str)))
    return {}


def variant_mask(items: pd.DataFrame, variant: str) -> pd.Series:
    ok_leak = items["leakage_risk"].astype(str) != "quarantine_final"
    ok_score = items["score01"].notna()
    src = items["score_source"].astype(str)
    if is_frozen_publication_bank(items):
        if variant in {"native_process", "old_process"}:
            return ok_leak & ok_score & (src == "merged_step_node")
        if variant in {"recon_det", "new_hard_anchor"}:
            return ok_leak & ok_score & (src == "native")
        if variant in {"sem_only", "new_semantic_blinded"}:
            return ok_score & (src == "llm_judge_avg")
        if variant in {"reconstructed_process", "new_hard_plus_semantic", "recon_profile"}:
            return ok_leak & ok_score & src.isin(["native", "llm_judge_avg"])
        raise ValueError(f"Unknown variant: {variant}")

    ic = items["item_class"].astype(str)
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
    """Subtract cross-model task difficulty before benchmark-level pooling (Section 4.2 / Supp. S6)."""
    out = items.copy()
    valid = out["score01"].notna() & (out["leakage_risk"].astype(str) != "quarantine_final")
    group_cols = ["benchmark", "score_source", "task_id"] if "score_source" in out.columns else ["benchmark", "task_id"]
    task_means = out.loc[valid].groupby(group_cols)["score01"].transform("mean")
    out.loc[valid, "score01"] = out.loc[valid, "score01"] - task_means
    return out


def split_item_keys_by_benchmark(
    items: pd.DataFrame,
    mask: pd.Series,
    seed: int = 20260727,
    heldout_frac: float = 0.5,
) -> tuple[set[str], set[str]]:
    sub = items[mask]
    train_keys: set[str] = set()
    held_keys: set[str] = set()
    if is_frozen_publication_bank(items):
        rng_legacy = np.random.RandomState(seed)
        for _, grp in sub.groupby("benchmark"):
            keys = list(grp["item_key"].unique())
            rng_legacy.shuffle(keys)
            n_hold = max(1, int(len(keys) * heldout_frac))
            held_keys.update(keys[:n_hold])
            train_keys.update(keys[n_hold:])
            if not train_keys and held_keys:
                train_keys.update(held_keys)
        return train_keys, held_keys

    rng = np.random.default_rng(seed)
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


def build_family_feature_block(
    items: pd.DataFrame,
    variant: str,
    benchmarks: list[str],
    exclude_keys: set[str] | None = None,
    seed: int = 11,
) -> pd.DataFrame:
    is_ctrl = variant in {"random_process_control", "semantic_shuffle_control"}
    base_variant = (
        "reconstructed_process"
        if variant == "random_process_control"
        else ("sem_only" if variant == "semantic_shuffle_control" else variant)
    )
    sub = items[variant_mask(items, base_variant) & items["benchmark"].isin(benchmarks)].copy()
    # Controls in the publication audit permute full source blocks without held_keys exclusion
    if exclude_keys and not is_ctrl:
        sub = sub[~sub["item_key"].isin(exclude_keys)]
    if sub.empty:
        return pd.DataFrame()
    sub["process_family"] = sub["process_family"].fillna("unknown").astype(str)
    piv = sub.groupby(["marker", "benchmark", "process_family"])["score01"].mean().unstack(["benchmark", "process_family"])
    piv.columns = [f"{b}::{f}" for b, f in piv.columns]
    piv = piv.loc[_order_markers(list(piv.index))]
    if is_ctrl:
        rs = np.random.RandomState(11 if variant == "random_process_control" else 29)
        piv = piv.apply(lambda col: pd.Series(rs.permutation(col.values), index=col.index), axis=0)
    return piv


def build_scalar_target(
    items: pd.DataFrame,
    final_df: pd.DataFrame,
    target_family: str,
    benchmark: str,
    include_keys: set[str] | None = None,
) -> pd.Series:
    if target_family == "final":
        return final_df[benchmark].dropna() if benchmark in final_df.columns else pd.Series(dtype=float)
    sub = items[variant_mask(items, target_family) & (items["benchmark"] == benchmark)].copy()
    if include_keys:
        sub = sub[sub["item_key"].isin(include_keys)]
    if sub.empty:
        return pd.Series(dtype=float)
    ser = sub.groupby("marker")["score01"].mean()
    return ser.loc[_order_markers(list(ser.index))]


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


def is_intercept_only_loo_artifact(y_true: np.ndarray, y_pred: np.ndarray, tol: float = 1e-5) -> bool:
    """Detect degenerate leave-one-out intercept predictions y_hat_m = (N*y_bar - y_m)/(N-1),
    which mechanically rank-correlate at -1.0 with y_m when slope weights vanish."""
    n = len(y_true)
    if n < 4:
        return False
    loo_means = (np.sum(y_true) - y_true) / float(n - 1)
    scale = max(float(np.std(loo_means)), 1e-12)
    return bool(np.max(np.abs(y_pred - loo_means)) / scale < tol)


def evaluate_predictions(
    y_true: dict[str, float],
    y_pred: dict[str, float],
    mask_intercept_artifact: bool = True,
) -> dict[str, float]:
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
    elif mask_intercept_artifact and is_intercept_only_loo_artifact(yv, pv):
        rho = float("nan")
        pw = float("nan")
    else:
        rho = float(spearmanr(yv, pv).correlation)
        pw = pairwise_accuracy(yv, pv)
    return {"n_models": n, "mse": mse, "spearman": rho, "pairwise_acc": pw}


def _fit_predict_fold_np(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    """Strict in-fold imputation, constant-feature filtering, and mean-centered Ridge (without variance scaling)."""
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
    n_tr, p = Xc.shape
    if p <= n_tr:
        coef = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(p), Xc.T @ yc)
        return (Xte_v - x_mean) @ coef + y_mean
    # Dual identity for wide per-item matrices (p > n_tr): identical to sklearn Ridge
    dual_w = np.linalg.solve(Xc @ Xc.T + float(alpha) * np.eye(n_tr), yc)
    return ((Xte_v - x_mean) @ Xc.T) @ dual_w + y_mean


def _fit_predict_multi_alpha_np(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alphas: tuple[float, ...]) -> dict[float, np.ndarray]:
    valid_mask = ~np.all(np.isnan(Xtr), axis=0)
    if not valid_mask.any():
        mu = np.full(len(Xte), float(np.mean(ytr)), dtype=float)
        return {a: mu.copy() for a in alphas}
    Xtr_v = Xtr[:, valid_mask].copy()
    col_means = np.nanmean(Xtr_v, axis=0)
    inds = np.where(np.isnan(Xtr_v))
    if len(inds[0]) > 0:
        Xtr_v[inds] = np.take(col_means, inds[1])
    keep = np.std(Xtr_v, axis=0, ddof=0) > 1e-12
    if not keep.any():
        mu = np.full(len(Xte), float(np.mean(ytr)), dtype=float)
        return {a: mu.copy() for a in alphas}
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
    Xte_c = Xte_v - x_mean
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    uty = u.T @ yc
    vx = vt @ Xte_c.T  # (r, n_te)
    s2 = s * s
    out: dict[float, np.ndarray] = {}
    for a in alphas:
        w = (s / (s2 + float(a))) * uty
        out[a] = (vx.T @ w) + y_mean
    return out


def select_nested_alpha(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
    groups_tr: np.ndarray | None = None,
) -> float:
    n = len(Xtr)
    if n < 5:
        return 0.1
    preds_by_a: dict[float, np.ndarray] = {a: np.zeros(n, dtype=float) for a in alphas}
    if groups_tr is None:
        mask = np.ones(n, dtype=bool)
        for i in range(n):
            mask[i] = False
            ma = _fit_predict_multi_alpha_np(Xtr[mask], ytr[mask], Xtr[i : i + 1], alphas)
            for a in alphas:
                preds_by_a[a][i] = float(ma[a][0])
            mask[i] = True
    else:
        uniq = sorted(set(groups_tr.tolist()))
        if len(uniq) < 3:
            return 0.1
        for g_val in uniq:
            te_m = groups_tr == g_val
            tr_m = ~te_m
            if tr_m.sum() < 3 or te_m.sum() == 0:
                continue
            ma = _fit_predict_multi_alpha_np(Xtr[tr_m], ytr[tr_m], Xtr[te_m], alphas)
            for a in alphas:
                preds_by_a[a][te_m] = ma[a]
    best_score = None
    best_a = float(alphas[0])
    for a in alphas:
        pv = preds_by_a[a]
        mse = float(np.mean((ytr - pv) ** 2))
        sp = float(spearmanr(ytr, pv).correlation) if np.std(pv) > 1e-12 and np.std(ytr) > 1e-12 else 0.0
        sc = (mse, -sp if np.isfinite(sp) else 0.0, float(a))
        if best_score is None or sc < best_score:
            best_score = sc
            best_a = float(a)
    return best_a


def crossval_ridge(
    X: pd.DataFrame,
    y: pd.Series,
    alpha: float = 0.1,
    nested_alpha: bool = False,
    groups: dict[str, str] | None = None,
    min_models: int = 5,
) -> dict[str, object]:
    common = _order_markers(list(set(X.index).intersection(set(y.dropna().index))))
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
            a_use = select_nested_alpha(Xtr, ytr, groups_tr=g_arr[tr_mask]) if nested_alpha else alpha
            p_vals = _fit_predict_fold_np(Xtr, ytr, X_arr[te_mask], a_use)
            for idx_i, pv in zip(np.where(te_mask)[0], p_vals):
                preds[common[idx_i]] = float(pv)

    return {"n_models": len(common), "n_features": int(Xc.shape[1]), "missing_rate": miss_rate, "preds": preds, "y_true": yc.to_dict()}


def exact_sign_flip_pvalue(deltas: list[float], two_sided: bool = False) -> float:
    arr = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
    k = len(arr)
    if k == 0:
        return float("nan")
    obs = float(np.mean(arr))
    signs = np.asarray(list(product([-1.0, 1.0], repeat=k)), dtype=float)
    null_means = (signs * arr[None, :]).mean(axis=1)
    if two_sided:
        return float((np.abs(null_means) >= abs(obs) - 1e-12).mean())
    return float((null_means >= obs - 1e-12).mean())


def family_cluster_bootstrap(
    pred_df: pd.DataFrame,
    source_a: str,
    source_b: str,
    target_family: str,
    family_map: dict[str, str],
    n_boot: int = 500,
    seed: int = 20260727,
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


def export_neural_feature_panel(
    items: pd.DataFrame,
    final_df: pd.DataFrame,
    family_map: dict[str, str],
    role_map: dict[str, str],
    out_csv: Path,
) -> None:
    benchmarks = sorted(set(items["benchmark"].unique()).union(set(final_df.columns)))
    markers = _order_markers(list(set(items["marker"].unique()).union(set(final_df.index))))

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
