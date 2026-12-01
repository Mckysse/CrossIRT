#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import urllib.request
from pathlib import Path
import yaml


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def setup_benchmark(name: str, cfg: dict, dest_root: Path, repo_root: Path, download_hf: bool) -> None:
    target = dest_root / cfg["local_dir"]
    if not (target / ".git").exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subpath = cfg.get("sparse_subpath")
        if subpath:
            _run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", cfg["repo_url"], str(target)])
            _run(["git", "sparse-checkout", "set", subpath], cwd=target)
        else:
            _run(["git", "clone", "--depth", "1", cfg["repo_url"], str(target)])
        patch_rel = cfg.get("patch")
        if patch_rel:
            patch_path = (repo_root / patch_rel).resolve()
            if patch_path.exists():
                _run(["git", "apply", str(patch_path)], cwd=target)

    for url in cfg.get("data_urls") or []:
        data_dir = target / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_file = data_dir / Path(url).name
        if not out_file.exists():
            urllib.request.urlretrieve(url, str(out_file))

    if download_hf and cfg.get("hf_dataset"):
        from huggingface_hub import snapshot_download
        hf_dir = target / "hf_data"
        hf_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=cfg["hf_dataset"], repo_type="dataset", local_dir=str(hf_dir))

    print(f"[setup] {name} -> {target}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmarks.yaml")
    ap.add_argument("--dest_dir", default="external_benchmarks")
    ap.add_argument("--benchmarks", default="all")
    ap.add_argument("--download_hf", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = (repo_root / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    spec = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["benchmarks"]
    wanted = list(spec.keys()) if args.benchmarks == "all" else [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    dest_root = Path(args.dest_dir).resolve()

    for name in wanted:
        if name not in spec:
            raise KeyError(f"Unknown benchmark: {name}")
        setup_benchmark(name, spec[name], dest_root, repo_root, args.download_hf)


if __name__ == "__main__":
    main()
