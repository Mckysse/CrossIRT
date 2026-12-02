from __future__ import annotations

import importlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ModelSpec:
    model_id: str
    family: str
    invoke_model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    token_param: str = "max_tokens"
    timeout_sec: int = 180
    coverage_role: str = "dense_anchor"


def load_model_specs(config_path: str | Path, selected: set[str] | None = None) -> list[ModelSpec]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    defaults = cfg.get("defaults") or {}
    out: list[ModelSpec] = []
    for entry in cfg.get("models") or []:
        mid = str(entry["model_id"])
        if selected and mid not in selected:
            continue
        out.append(
            ModelSpec(
                model_id=mid,
                family=str(entry.get("family", "unknown")),
                invoke_model=str(entry.get("model", mid)),
                temperature=float(entry.get("temperature", defaults.get("temperature", 0.0))),
                max_tokens=int(entry.get("max_tokens", defaults.get("max_tokens", 4096))),
                token_param=str(entry.get("token_param", defaults.get("token_param", "max_tokens"))),
                timeout_sec=int(entry.get("timeout_sec", defaults.get("timeout_sec", 180))),
                coverage_role=str(entry.get("coverage_role", "dense_anchor")),
            )
        )
    return out


def _normalize_completion(raw: dict[str, Any], model_name: str) -> dict[str, Any]:
    if "choices" in raw and isinstance(raw["choices"], list):
        return raw
    msg: dict[str, Any] = {"role": "assistant", "content": raw.get("text", "")}
    if raw.get("tool_calls"):
        msg["tool_calls"] = raw["tool_calls"]
    return {
        "model": model_name,
        "choices": [{"index": 0, "finish_reason": "tool_calls" if raw.get("tool_calls") else "stop", "message": msg}],
        "usage": raw.get("usage") or {},
    }


def invoke_chat(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    token_param: str = "max_tokens",
    purpose: str = "rollout",
) -> dict[str, Any]:
    backend_mod = os.environ.get("CROSSIRT_BACKEND", "").strip()
    if backend_mod:
        mod = importlib.import_module(backend_mod)
        res = mod.chat(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            purpose=purpose,
        )
        return _normalize_completion(res, model)

    from openai import OpenAI
    client = OpenAI()
    tparams = [token_param, "max_completion_tokens" if token_param == "max_tokens" else "max_tokens"]
    last_err: Exception | None = None
    for tp in tparams:
        kwargs: dict[str, Any] = {"model": model, "messages": messages, tp: max_tokens, "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**kwargs)
                return resp.model_dump()
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "max_tokens" in msg or "max_completion_tokens" in msg:
                    break
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Model invocation failed for {model}: {type(last_err).__name__}")


class ModelAdapterClient:
    def __init__(self, spec: ModelSpec, trace_log: Path | None = None, purpose: str = "rollout"):
        self.spec = spec
        self.trace_log = trace_log
        self.purpose = purpose
        if self.trace_log:
            self.trace_log.parent.mkdir(parents=True, exist_ok=True)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        tok = max_tokens if max_tokens is not None else self.spec.max_tokens
        temp = temperature if temperature is not None else self.spec.temperature
        try:
            payload = invoke_chat(
                model=self.spec.invoke_model,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=tok,
                temperature=temp,
                token_param=self.spec.token_param,
                purpose=self.purpose,
            )
            self._record(messages, tools, payload, time.time() - t0, None, meta)
            return payload
        except Exception as exc:
            self._record(messages, tools, None, time.time() - t0, type(exc).__name__, meta)
            raise

    def _record(self, messages: Any, tools: Any, response: Any, elapsed: float, error: str | None, meta: dict[str, Any] | None) -> None:
        if not self.trace_log:
            return
        row = {
            "ts": time.time(),
            "model_id": self.spec.model_id,
            "elapsed_sec": round(elapsed, 4),
            "meta": meta or {},
            "request_messages": messages,
            "request_tools": tools,
            "response": response,
            "error": error,
        }
        with open(self.trace_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
