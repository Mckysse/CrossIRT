#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

_LEAK_RE = re.compile(r"\b(gpt-\d|claude-|gemini-|qwen|deepseek|hunyuan|ernie|doubao|minimax|kimi|glm-|grok-|mimo-)\S*", re.IGNORECASE)
_SCORE_RE = re.compile(r"\b(final_score|overall_score|reward|pass_k|task_sr)\s*[:=]\s*[-+]?\d*\.?\d+", re.IGNORECASE)


def _scrub(text: str) -> str:
    cleaned = _LEAK_RE.sub("[MODEL_REDACTED]", text or "")
    return _SCORE_RE.sub("[SCORE_REDACTED]", cleaned)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate_items", required=True)
    ap.add_argument("--max_per_benchmark", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20260724)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_root = Path(args.output).resolve()
    q_dir = out_root / "judge_queue"
    q_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "metadata").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.candidate_items)
    sem = df[(df["item_class"] == "semantic_candidate") & (df["leakage_risk"] == "ok")].copy()
    rng = np.random.default_rng(args.seed)

    manifest = {}
    for bench, grp in sem.groupby("benchmark"):
        if len(grp) > args.max_per_benchmark:
            idx = rng.choice(grp.index.values, size=args.max_per_benchmark, replace=False)
            grp = grp.loc[np.sort(idx)]
        q_file = q_dir / f"{bench}.queue.jsonl"
        with open(q_file, "w", encoding="utf-8") as f:
            for r in grp.itertuples(index=False):
                qid = hashlib.sha1(f"{r.benchmark}|{r.marker}|{r.item_key}|{r.turn_idx}".encode("utf-8")).hexdigest()[:16]
                rec = {
                    "queue_id": qid,
                    "benchmark": str(r.benchmark),
                    "marker": str(r.marker),
                    "task_id": str(r.task_id),
                    "trial": int(r.trial),
                    "turn_idx": int(r.turn_idx),
                    "step_idx": int(r.step_idx),
                    "item_key": str(r.item_key),
                    "process_family": str(r.process_family),
                    "judge_task": str(r.judge_task),
                    "evidence_snippet": _scrub(str(r.evidence_snippet)),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest[str(bench)] = int(len(grp))
        print(f"[queue] {bench}: {len(grp):,} items -> {q_file}", flush=True)

    (out_root / "metadata" / "judge_queue_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
