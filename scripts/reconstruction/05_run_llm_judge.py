#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _judge_client import judge_batch_async


def _load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                out[obj["queue_id"]] = obj
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue_dir", required=True)
    ap.add_argument("--primary_model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--primary_endpoint", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--secondary_model", default=None)
    ap.add_argument("--secondary_endpoint", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    q_dir = Path(args.queue_dir).resolve()
    out_root = Path(args.output).resolve()
    j_dir = out_root / "judge_outputs"
    j_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "validation").mkdir(parents=True, exist_ok=True)

    has_secondary = bool(args.secondary_model)
    agreement_rows = []

    for qf in sorted(q_dir.glob("*.queue.jsonl")):
        bench = qf.name.replace(".queue.jsonl", "")
        records = [json.loads(ln) for ln in qf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        blind_records = [{k: v for k, v in r.items() if k != "marker"} for r in records]

        merged_file = j_dir / f"{bench}.merged_judges.jsonl"
        done = _load_done(merged_file) if args.resume else {}
        todo_idx = [i for i, r in enumerate(records) if r["queue_id"] not in done]

        if todo_idx:
            sub_blind = [blind_records[i] for i in todo_idx]
            p_res = asyncio.run(judge_batch_async(sub_blind, args.primary_model, args.primary_endpoint, "judge_primary", args.concurrency))
            s_res = (
                asyncio.run(judge_batch_async(sub_blind, args.secondary_model, args.secondary_endpoint, "judge_secondary", args.concurrency))
                if has_secondary
                else [{"ok": False, "parsed": None, "error": "disabled"} for _ in sub_blind]
            )
            with open(merged_file, "a", encoding="utf-8") as f:
                for idx, pr, sr in zip(todo_idx, p_res, s_res):
                    orig = records[idx]
                    row = {**orig, "primary": pr, "secondary": sr}
                    done[orig["queue_id"]] = row
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        both_valid = 0
        exact_match = 0
        for row in done.values():
            pp = (row.get("primary") or {}).get("parsed")
            sp = (row.get("secondary") or {}).get("parsed")
            if pp and sp:
                both_valid += 1
                if pp.get("category") == sp.get("category"):
                    exact_match += 1
        agreement_rows.append({
            "benchmark": bench,
            "n_queued": len(records),
            "n_doubly_scored": both_valid,
            "exact_category_agreement": round(exact_match / both_valid, 4) if both_valid else None,
        })
        print(f"[judge] {bench}: total={len(records)} doubly_scored={both_valid}", flush=True)

    (out_root / "validation" / "semantic_judge_agreement.json").write_text(json.dumps(agreement_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
