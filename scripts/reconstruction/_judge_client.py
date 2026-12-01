from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
import httpx

TASK_CATEGORIES: dict[str, list[str]] = {
    "semantic_equivalence": ["correct", "partially_correct", "incorrect", "unclear"],
    "planning_quality": ["goal_aligned", "distracted", "missing_plan", "contradictory"],
    "evidence_use": ["uses_evidence", "ignores_evidence", "hallucinates", "no_evidence_needed"],
    "communication_quality": ["clear", "verbose", "ambiguous", "inappropriate"],
    "failure_taxonomy": ["tool_error", "planning_error", "state_error", "comm_error", "none"],
    "self_correction": ["recovers", "persists_error", "no_error"],
    "constraint_interpretation": ["follows", "violates", "partially_follows", "unclear"],
    "answer_span_alignment": ["aligned", "partial", "misaligned", "missing"],
    "subgoal_grouping": ["coherent", "fragmented", "missing"],
}

REQUIRED_KEYS = ("category", "score", "evidence_quote", "confidence", "rationale")
_WS_RE = re.compile(r"\s+")

SYSTEM_PROMPT = (
    "You are an impartial process-quality judge for agent trajectories. "
    "Evaluate ONLY the process aspect requested. Never infer model identity or final task pass/fail. "
    'Return a single JSON object with keys: "category", "score", "evidence_quote", "confidence", "rationale".'
)


def build_user_prompt(record: dict[str, Any]) -> str:
    jtask = record["judge_task"]
    allowed = TASK_CATEGORIES[jtask]
    return (
        f"Task: {jtask}\n"
        f"Process family: {record.get('process_family', '')}\n"
        f"Allowed categories: {allowed}\n"
        f"Evidence snippet:\n---\n{record.get('evidence_snippet', '')}\n---\n"
        "Respond with JSON only."
    )


def parse_and_validate(raw_text: str, judge_task: str, snippet: str) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text:
        return None, "empty_response"
    s, e = raw_text.find("{"), raw_text.rfind("}")
    if s < 0 or e <= s:
        return None, "no_json_object"
    try:
        obj = json.loads(raw_text[s : e + 1])
    except Exception as exc:
        return None, f"json_error:{exc}"
    if not isinstance(obj, dict):
        return None, "not_dict"
    for k in REQUIRED_KEYS:
        if k not in obj:
            return None, f"missing_key:{k}"
    cat = str(obj["category"]).strip()
    if cat not in TASK_CATEGORIES.get(judge_task, []):
        return None, f"invalid_category:{cat}"
    try:
        sc = float(obj["score"])
        conf = float(obj["confidence"])
    except Exception:
        return None, "non_numeric_score"
    if not (0.0 <= sc <= 1.0 and 0.0 <= conf <= 1.0):
        return None, "score_out_of_range"
    quote = _WS_RE.sub(" ", str(obj["evidence_quote"]).strip()).lower()
    norm_snip = _WS_RE.sub(" ", (snippet or "").strip()).lower()
    quote_ok = bool(quote) and (quote in norm_snip or quote[:24] in norm_snip)
    return {
        "category": cat,
        "score": round(sc, 4),
        "evidence_quote": str(obj["evidence_quote"])[:300],
        "quote_verified": quote_ok,
        "confidence": round(conf, 4),
        "rationale": str(obj["rationale"])[:400],
    }, None


def _extract_text(resp: dict[str, Any]) -> str:
    if "text" in resp:
        return str(resp["text"] or "")
    return str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")


async def judge_batch_async(
    records: list[dict[str, Any]],
    model_name: str,
    endpoint: str | None = None,
    purpose: str = "judge_primary",
    concurrency: int = 16,
    max_tokens: int = 512,
) -> list[dict[str, Any]]:
    backend_mod = os.environ.get("CROSSIRT_BACKEND", "").strip()
    if backend_mod:
        mod = importlib.import_module(backend_mod)
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            async def _via_adapter(rec: dict[str, Any]) -> dict[str, Any]:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(rec)},
                ]
                t0 = time.time()
                try:
                    raw = await loop.run_in_executor(
                        pool,
                        lambda: mod.chat(model=model_name, messages=msgs, max_tokens=max_tokens, temperature=0.0, purpose=purpose),
                    )
                    parsed, err = parse_and_validate(_extract_text(raw), rec["judge_task"], rec.get("evidence_snippet", ""))
                    return {"queue_id": rec["queue_id"], "ok": parsed is not None, "parsed": parsed, "error": err, "latency_sec": round(time.time() - t0, 3)}
                except Exception as exc:
                    return {"queue_id": rec["queue_id"], "ok": False, "parsed": None, "error": type(exc).__name__, "latency_sec": round(time.time() - t0, 3)}

            return await asyncio.gather(*[_via_adapter(r) for r in records])

    sem = asyncio.Semaphore(concurrency)
    target_url = f"{(endpoint or 'http://127.0.0.1:8001/v1').rstrip('/')}/chat/completions"
    token = os.environ.get("CROSSIRT_JUDGE_TOKEN", "EMPTY")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def _one(rec: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                body = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_user_prompt(rec)},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                t0 = time.time()
                for attempt in range(3):
                    try:
                        r = await client.post(target_url, headers=headers, json=body)
                        r.raise_for_status()
                        parsed, err = parse_and_validate(_extract_text(r.json()), rec["judge_task"], rec.get("evidence_snippet", ""))
                        return {"queue_id": rec["queue_id"], "ok": parsed is not None, "parsed": parsed, "error": err, "latency_sec": round(time.time() - t0, 3)}
                    except Exception as exc:
                        if attempt == 2:
                            return {"queue_id": rec["queue_id"], "ok": False, "parsed": None, "error": type(exc).__name__, "latency_sec": round(time.time() - t0, 3)}
                        await asyncio.sleep(1.0 * (attempt + 1))
                return {"queue_id": rec["queue_id"], "ok": False, "parsed": None, "error": "exhausted", "latency_sec": 0.0}

        return await asyncio.gather(*[_one(r) for r in records])
