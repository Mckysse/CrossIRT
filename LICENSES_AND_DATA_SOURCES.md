# Licenses and Upstream Data Sources

CrossIRT does not redistribute third-party benchmark datasets, closed-model trajectories, or proprietary model outputs. Users download the official open-source benchmarks directly from their upstream repositories via `scripts/rollout/00_setup_benchmarks.py`:

- **HealthBench (`R1_HealthBench`)**: `https://github.com/openai/simple-evals` (MIT License)
- **ToolSandbox (`T1_ToolSandbox`)**: `https://github.com/apple/ToolSandbox` (Apple Sample Code License)
- **$\tau^2$-Bench (`T2_tau2`)**: `https://github.com/sierra-research/tau2-bench` (MIT License)
- **AgentBoard (`T5_AgentBoard`)**: `https://github.com/hkust-nlp/AgentBoard` (Apache-2.0 License)
- **BFCL (`T8_BFCL`)**: `https://github.com/ShishirPatil/gorilla` (`berkeley-function-call-leaderboard`, Apache-2.0 License)
- **API-Bank (`T9_API-Bank`)**: `https://github.com/AlibabaResearch/DAMO-ConvAI` (`api-bank`, MIT License)
- **Mind2Web (`W1_Mind2Web`)**: `https://github.com/OSU-NLP-Group/Mind2Web` and `https://huggingface.co/datasets/osunlp/Mind2Web` (MIT / CC-BY-4.0)

Open-weight semantic judge checkpoints referenced in the paper (`Qwen/Qwen3.6-35B-A3B` and `deepseek-ai/DeepSeek-V4-Flash`) are governed by their respective upstream model licenses. Users may connect any judge backend via `CROSSIRT_BACKEND` (see `docs/backend.md`) or run deterministic-only reconstruction (`--deterministic_only`) without an LLM judge.
