# External Model Adapter Contract

CrossIRT decouples measurement and trajectory reconstruction from provider-specific connection settings. Keep all endpoint URLs and credentials outside this repository.

You can connect models in two ways:

1. **Default OpenAI Python SDK** (when `CROSSIRT_BACKEND` is unset): CrossIRT calls `openai.OpenAI()` directly, which reads standard OpenAI SDK environment variables from your shell session.
2. **Custom Python Adapter Module** (`export CROSSIRT_BACKEND=my_model_backend`): Install or place a lightweight Python module on `PYTHONPATH` that implements `chat(...)` to route model identifiers from `configs/models.yaml` to any vendor SDK, vLLM server, or router.

## Required Function Signature

```python
def chat(
    *,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    purpose: str = "rollout",
) -> dict:
    """Return an OpenAI-style chat completion mapping or {"text": str, "tool_calls": list, "usage": dict}."""
```

- `model`: Model identifier from `configs/models.yaml` (e.g., `qwen3-max`, `GPT-5.2`, `anthropic-claude-4.8`) or judge model name.
- `purpose`: One of `"rollout"`, `"grader"`, `"judge_primary"`, or `"judge_secondary"`.
- Return value: Either a standard OpenAI `chat.completion` dictionary (`{"choices": [{"message": {"content": ..., "tool_calls": ...}}], "usage": ...}`) or a compact dictionary `{"text": "...", "tool_calls": [...], "usage": {...}}`.

## Minimal Adapter Example

```python
# my_model_backend.py (kept outside this repository)
from openai import OpenAI

_CLIENT = OpenAI()

def chat(*, model, messages, tools=None, tool_choice=None, max_tokens=4096, temperature=0.0, purpose="rollout"):
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if tools:
        kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
    return _CLIENT.chat.completions.create(**kwargs).model_dump()
```

## Offline Testing

Unit tests and `scripts/demo_quickstart.py` run entirely offline using in-memory mocked adapters and synthetic trajectories—no network access or credentials are required:

```bash
python -m unittest discover -s tests -v
python scripts/demo_quickstart.py --work_dir /tmp/crossirt_demo
```
