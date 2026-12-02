#!/usr/bin/env python3
"""Train item-level Neural Process IRT models on source benchmarks B \\ {t}.

Corresponds to Paper Section 5.1 (Learning Item Parameters, Figure 4a)
and Technical Supplement Section S7 (Table 16).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _majority_baseline_acc(df: pd.DataFrame) -> float:
    if df.empty or "score_bin" not in df.columns:
        return float("nan")
    yb = df["score_bin"].dropna().values.astype(float)
    if len(yb) == 0:
        return float("nan")
    p1 = float(np.mean(yb >= 0.5))
    return float(max(p1, 1.0 - p1))


if HAS_TORCH:
    class Neural1PL(nn.Module):
        def __init__(self, n_models: int, n_items: int):
            super().__init__()
            self.theta = nn.Embedding(n_models, 1)
            self.b = nn.Embedding(n_items, 1)
            nn.init.normal_(self.theta.weight, std=0.1)
            nn.init.normal_(self.b.weight, std=0.1)

        def logit(self, marker_id: torch.Tensor, item_id: torch.Tensor, **_) -> torch.Tensor:
            return (self.theta(marker_id) - self.b(item_id)).squeeze(-1)

    class Neural2PL(nn.Module):
        def __init__(self, n_models: int, n_items: int):
            super().__init__()
            self.theta = nn.Embedding(n_models, 1)
            self.b = nn.Embedding(n_items, 1)
            self.a_raw = nn.Embedding(n_items, 1)
            nn.init.normal_(self.theta.weight, std=0.1)
            nn.init.normal_(self.b.weight, std=0.1)
            nn.init.zeros_(self.a_raw.weight)

        def logit(self, marker_id: torch.Tensor, item_id: torch.Tensor, **_) -> torch.Tensor:
            a = 0.1 + 3.0 * torch.sigmoid(self.a_raw(item_id)).squeeze(-1)
            return a * (self.theta(marker_id).squeeze(-1) - self.b(item_id).squeeze(-1))

    class ItemFeature2PL(nn.Module):
        def __init__(self, n_models: int, feat_sizes: dict[str, int], hidden: tuple[int, ...] = (64, 32), dropout: float = 0.1):
            super().__init__()
            self.theta = nn.Embedding(n_models, 1)
            nn.init.normal_(self.theta.weight, std=0.1)
            d_emb = 16
            self.embs = nn.ModuleDict({k: nn.Embedding(v + 1, d_emb) for k, v in feat_sizes.items()})
            layers: list[nn.Module] = []
            prev = d_emb * len(feat_sizes)
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            self.trunk = nn.Sequential(*layers)
            self.b_head = nn.Linear(prev, 1)
            self.a_head = nn.Linear(prev, 1)

        def logit(self, marker_id: torch.Tensor, feat_batch: dict[str, torch.Tensor], **_) -> torch.Tensor:
            h = self.trunk(torch.cat([self.embs[k](feat_batch[k]) for k in self.embs.keys()], dim=-1))
            b = self.b_head(h).squeeze(-1)
            a = 0.1 + 3.0 * torch.sigmoid(self.a_head(h)).squeeze(-1)
            return a * (self.theta(marker_id).squeeze(-1) - b)

    class NeuralMIRT(nn.Module):
        def __init__(self, n_models: int, n_items: int, n_families: int):
            super().__init__()
            self.n_fam = max(1, n_families)
            self.theta = nn.Embedding(n_models, self.n_fam)
            self.b = nn.Embedding(n_items, self.n_fam)
            self.a_raw = nn.Embedding(n_items, 1)
            nn.init.normal_(self.theta.weight, std=0.1)
            nn.init.normal_(self.b.weight, std=0.1)
            nn.init.zeros_(self.a_raw.weight)

        def logit(self, marker_id: torch.Tensor, item_id: torch.Tensor, family_ix: torch.Tensor, **_) -> torch.Tensor:
            diff = self.theta(marker_id) - self.b(item_id)
            idx = family_ix.clamp(min=0, max=self.n_fam - 1)
            picked = diff.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            a = 0.1 + 3.0 * torch.sigmoid(self.a_raw(item_id)).squeeze(-1)
            return a * picked

    class NeuralCDMMonotone(nn.Module):
        def __init__(self, n_models: int, n_items: int, n_families: int, hidden: int = 32):
            super().__init__()
            self.n_fam = max(1, n_families)
            self.theta = nn.Embedding(n_models, self.n_fam)
            self.b = nn.Embedding(n_items, self.n_fam)
            self.a_raw = nn.Embedding(n_items, self.n_fam)
            nn.init.normal_(self.theta.weight, std=0.1)
            nn.init.normal_(self.b.weight, std=0.1)
            nn.init.zeros_(self.a_raw.weight)
            self.w1 = nn.Parameter(torch.randn(self.n_fam, hidden) * 0.1)
            self.b1 = nn.Parameter(torch.zeros(hidden))
            self.w2 = nn.Parameter(torch.randn(hidden, 1) * 0.1)
            self.b2 = nn.Parameter(torch.zeros(1))

        def logit(self, marker_id: torch.Tensor, item_id: torch.Tensor, **_) -> torch.Tensor:
            a_i = 0.1 + 3.0 * torch.sigmoid(self.a_raw(item_id))
            x = a_i * (self.theta(marker_id) - self.b(item_id))
            h = F.relu(x @ F.softplus(self.w1) + self.b1)
            return (h @ F.softplus(self.w2) + self.b2).squeeze(-1)


def _eval_torch(model: "nn.Module", df: pd.DataFrame, feat_cols: list[str], loss_type: str, device: "torch.device") -> dict[str, float]:
    if df.empty:
        return {"bce": float("nan"), "mse": float("nan"), "acc": float("nan"), "majority_acc": float("nan")}
    model.eval()
    maj = _majority_baseline_acc(df)
    with torch.no_grad():
        mid = torch.tensor(df["marker_id"].values, dtype=torch.long, device=device)
        iid = torch.tensor(df["item_id"].values, dtype=torch.long, device=device)
        fix = torch.tensor(df["family_ix"].values, dtype=torch.long, device=device)
        fb = {c: torch.tensor(df[c].values, dtype=torch.long, device=device) for c in feat_cols}
        y = torch.tensor(df["score_bin" if loss_type == "bce" else "score01"].values, dtype=torch.float32, device=device)
        y_bin = torch.tensor(df["score_bin"].values, dtype=torch.float32, device=device)
        logits = model.logit(marker_id=mid, item_id=iid, family_ix=fix, feat_batch=fb)
        probs = torch.sigmoid(logits)
        bce = float(F.binary_cross_entropy_with_logits(logits, y).item())
        mse = float(F.mse_loss(probs, torch.tensor(df["score01"].values, dtype=torch.float32, device=device)).item())
        acc = float(((probs >= 0.5).float() == y_bin).float().mean().item())
    return {"bce": bce, "mse": mse, "acc": acc, "majority_acc": maj}


def _fit_numpy_irt(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    n_models: int,
    n_items: int,
    n_fams: int,
    architecture: str,
    loss_type: str,
    epochs: int,
    lr: float,
    seed: int,
) -> tuple[np.ndarray, int, dict[str, dict[str, float]]]:
    rng = np.random.default_rng(seed)
    dim = n_fams if architecture in {"neural_mirt", "ncdm_monotone"} else 1
    theta = rng.normal(0.0, 0.1, size=(n_models, dim))
    b = rng.normal(0.0, 0.1, size=(n_items, dim))
    a_raw = np.zeros(n_items, dtype=float)
    use_2pl = architecture != "neural_1pl"

    y_col = "score_bin" if loss_type == "bce" else "score01"
    mid = tr_df["marker_id"].values
    iid = tr_df["item_id"].values
    fix = np.clip(tr_df["family_ix"].values, 0, dim - 1) if dim > 1 else np.zeros(len(tr_df), dtype=int)
    y = tr_df[y_col].values.astype(float)

    def _pred_logits(df: pd.DataFrame) -> np.ndarray:
        m_i = df["marker_id"].values
        it_i = df["item_id"].values
        f_i = np.clip(df["family_ix"].values, 0, dim - 1) if dim > 1 else np.zeros(len(df), dtype=int)
        diff = theta[m_i, f_i] - b[it_i, f_i]
        a = (0.1 + 3.0 / (1.0 + np.exp(-np.clip(a_raw[it_i], -20, 20)))) if use_2pl else 1.0
        return a * diff

    def _metrics(df: pd.DataFrame) -> dict[str, float]:
        if df.empty:
            return {"bce": float("nan"), "mse": float("nan"), "acc": float("nan"), "majority_acc": float("nan")}
        lg = np.clip(_pred_logits(df), -20.0, 20.0)
        pr = 1.0 / (1.0 + np.exp(-lg))
        yt = df[y_col].values.astype(float)
        bce = float(np.mean(np.maximum(lg, 0) - lg * yt + np.log1p(np.exp(-np.abs(lg)))))
        mse = float(np.mean((pr - df["score01"].values.astype(float)) ** 2))
        acc = float(np.mean((pr >= 0.5).astype(int) == df["score_bin"].values.astype(int)))
        return {"bce": bce, "mse": mse, "acc": acc, "majority_acc": _majority_baseline_acc(df)}

    best_theta = theta.copy()
    best_val = float("inf")
    best_ep = 1
    for ep in range(1, epochs + 1):
        sig_a = 1.0 / (1.0 + np.exp(-np.clip(a_raw[iid], -20, 20)))
        a_val = (0.1 + 3.0 * sig_a) if use_2pl else np.ones(len(tr_df))
        diff = theta[mid, fix] - b[iid, fix]
        lg = np.clip(a_val * diff, -20.0, 20.0)
        err = (1.0 / (1.0 + np.exp(-lg))) - y

        g_th = np.zeros_like(theta)
        g_b = np.zeros_like(b)
        np.add.at(g_th, (mid, fix), err * a_val / max(1, len(tr_df)) * n_models)
        np.add.at(g_b, (iid, fix), -err * a_val / max(1, len(tr_df)) * min(200, n_items))
        theta -= lr * (g_th + 1e-3 * theta)
        b -= lr * (g_b + 1e-3 * b)
        if use_2pl:
            g_a = np.zeros_like(a_raw)
            np.add.at(g_a, iid, err * diff * 3.0 * sig_a * (1.0 - sig_a) / max(1, len(tr_df)) * min(200, n_items))
            a_raw -= lr * (g_a + 1e-3 * a_raw)

        vm = _metrics(va_df if not va_df.empty else tr_df)
        if vm["bce"] < best_val:
            best_val = vm["bce"]
            best_ep = ep
            best_theta = theta.copy()

    theta = best_theta
    return best_theta, best_ep, {"train_final": _metrics(tr_df), "valid_final": _metrics(va_df), "test_final": _metrics(te_df)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensor_dir", required=True)
    ap.add_argument("--target_benchmark", required=True)
    ap.add_argument("--split_seed", type=int, default=20260724)
    ap.add_argument("--architecture", default="neural_2pl", choices=["neural_1pl", "neural_2pl", "item_feature_2pl", "neural_mirt", "ncdm_monotone"])
    ap.add_argument("--response_loss", default="soft_bce", choices=["bce", "soft_bce"])
    ap.add_argument("--process_source_type", default="np2_hard_plus_semantic")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    tdir = Path(args.tensor_dir).resolve()
    long_df = pd.read_parquet(tdir / "process_response_long.parquet")
    manifest = pd.read_parquet(tdir / "item_split_manifest.parquet")
    manifest = manifest[manifest["split_seed"] == args.split_seed]
    feat_vocab = json.loads((tdir / "feature_vocab.json").read_text(encoding="utf-8"))
    model_vocab = json.loads((tdir / "model_vocab.json").read_text(encoding="utf-8"))

    src_df = long_df[(long_df["process_source_type"] == args.process_source_type) & (long_df["benchmark"] != args.target_benchmark)].copy()
    if src_df.empty:
        raise SystemExit(f"No source rows for ptype={args.process_source_type} excluding {args.target_benchmark}")

    split_map = manifest.set_index("item_key")["item_split"]
    src_df["item_split"] = src_df["item_key"].map(split_map).fillna("train")
    src_df["marker_id"] = src_df["marker"].map(model_vocab).astype(int)
    uniq_items = sorted(src_df["item_key"].unique())
    item_to_id = {k: i for i, k in enumerate(uniq_items)}
    src_df["item_id"] = src_df["item_key"].map(item_to_id).astype(int)

    feat_map = {
        "benchmark_ix": ("benchmark", "benchmark"),
        "family_ix": ("process_family", "process_family"),
        "stepg_ix": ("step_group", "step_group"),
        "stept_ix": ("step_type", "step_type"),
    }
    for col_out, (col_in, vkey) in feat_map.items():
        v = feat_vocab[vkey]
        src_df[col_out] = src_df[col_in].astype(str).map(v).fillna(len(v)).astype(int)
    feat_cols = list(feat_map.keys())
    feat_sizes = {c: len(feat_vocab[feat_map[c][1]]) for c in feat_cols}
    n_models = len(model_vocab)
    n_items = len(item_to_id)
    n_fams = max(1, len(feat_vocab["process_family"]))

    tr_df = src_df[src_df["item_split"] == "train"].reset_index(drop=True)
    va_df = src_df[src_df["item_split"] == "valid"].reset_index(drop=True)
    te_df = src_df[src_df["item_split"] == "test"].reset_index(drop=True)
    if tr_df.empty:
        tr_df = src_df.reset_index(drop=True)

    t0 = time.time()
    if HAS_TORCH:
        torch.manual_seed(args.split_seed)
        if args.device == "cpu":
            device = torch.device("cpu")
        elif args.device == "cuda":
            device = torch.device("cuda")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.architecture == "neural_1pl":
            model: nn.Module = Neural1PL(n_models, n_items)
        elif args.architecture == "neural_2pl":
            model = Neural2PL(n_models, n_items)
        elif args.architecture == "item_feature_2pl":
            model = ItemFeature2PL(n_models, feat_sizes)
        elif args.architecture == "neural_mirt":
            model = NeuralMIRT(n_models, n_items, n_fams)
        else:
            model = NeuralCDMMonotone(n_models, n_items, n_fams)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        y_col = "score_bin" if args.response_loss == "bce" else "score01"

        mid_all = torch.tensor(tr_df["marker_id"].values, dtype=torch.long, device=device)
        iid_all = torch.tensor(tr_df["item_id"].values, dtype=torch.long, device=device)
        fix_all = torch.tensor(tr_df["family_ix"].values, dtype=torch.long, device=device)
        fb_all = {c: torch.tensor(tr_df[c].values, dtype=torch.long, device=device) for c in feat_cols}
        y_all = torch.tensor(tr_df[y_col].values, dtype=torch.float32, device=device)

        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val = float("inf")
        best_epoch = 0
        n_tr = len(tr_df)
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, args.batch_size):
                idx = perm[start : start + args.batch_size]
                opt.zero_grad()
                logits = model.logit(marker_id=mid_all[idx], item_id=iid_all[idx], family_ix=fix_all[idx], feat_batch={c: fb_all[c][idx] for c in feat_cols})
                loss = F.binary_cross_entropy_with_logits(logits, y_all[idx])
                loss.backward()
                opt.step()
            va_m = _eval_torch(model, va_df if not va_df.empty else tr_df, feat_cols, args.response_loss, device)
            if va_m["bce"] < best_val:
                best_val = va_m["bce"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        theta_w = model.theta.weight.detach().cpu().numpy()
        split_metrics = {
            "train_final": _eval_torch(model, tr_df, feat_cols, args.response_loss, device),
            "valid_final": _eval_torch(model, va_df, feat_cols, args.response_loss, device),
            "test_final": _eval_torch(model, te_df, feat_cols, args.response_loss, device),
        }
    else:
        theta_w, best_epoch, split_metrics = _fit_numpy_irt(
            tr_df, va_df, te_df, n_models, n_items, n_fams, args.architecture, args.response_loss, args.epochs, args.lr, args.split_seed
        )

    job_id = f"{args.target_benchmark}__seed{args.split_seed}__{args.architecture}__{args.response_loss}__{args.process_source_type}"
    job_dir = Path(args.output).resolve() / "neural_measurement" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    inv_model = {v: k for k, v in model_vocab.items()}
    ab_rows = []
    for mid_i in range(n_models):
        vec = theta_w[mid_i]
        row = {"marker": inv_model[mid_i], "theta_mean": float(np.mean(vec))}
        for d_i, val in enumerate(vec):
            row[f"theta_d{d_i}"] = float(val)
        ab_rows.append(row)
    pd.DataFrame(ab_rows).to_parquet(job_dir / "abilities.parquet", index=False)

    metrics = {
        "job_id": job_id,
        "backend": "pytorch" if HAS_TORCH else "numpy_fallback",
        "architecture": args.architecture,
        "response_loss": args.response_loss,
        "target_benchmark": args.target_benchmark,
        "split_seed": args.split_seed,
        "process_source_type": args.process_source_type,
        "n_train_rows": int(len(tr_df)),
        "n_valid_rows": int(len(va_df)),
        "n_test_rows": int(len(te_df)),
        "best_epoch": best_epoch,
        "elapsed_sec": round(time.time() - t0, 3),
        **split_metrics,
    }
    (job_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[irt-train] {job_id} ({metrics['backend']}) valid_bce={metrics['valid_final']['bce']:.4f}", flush=True)


if __name__ == "__main__":
    main()
