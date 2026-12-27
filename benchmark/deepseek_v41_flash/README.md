# DeepSeek-V4.1-Flash-1214 24×H200 Benchmark, Reviews & Technical Report Archive

This directory archives the complete reproducible benchmark suite, compact JSON results, 3-harness architectural/kernel reviews, rjob H200 environment provenance manifests, visual architecture dashboard, and technical report for **LMDeploy × DeepSeek-V4.1-Flash-1214** (2026-12-27).

## Branch Map on `silencelamb/lmdeploy` (Base: `upstream/main` @ `00cfa72b`)

| Branch | Tip / Role | Purpose |
|---|---|---|
| `feat/deepseek-v4.1-flash` | `61efef8b` (6 atomic commits) | **PR Stack 1** — Pure upstream-ready base model, SM90 kernels (`Humming`/`MegaMoE`/Block-32 FP8/CuTe Sparse MLA/FlashInfer AR), Single-Forward Internal Checkpointing, S3/VL/R3/RL hooks |
| `feat/deepseek-v4.1-flash-dspark` | `9fcc1fa3` (4 atomic commits on `61efef8b`) | **PR Stack 2** — Pure upstream-ready Bundled `mtp.0..2` DSpark (`128+8=136` ring) + Zero-Sync Confidence-Gated AV (`spec_decode/` diff `+125/-48`) |
| `bench/deepseek-v4.1-flash-dspark-overlay-20261227` | `9fcc1fa3` + `#5384` (`0e9c3108`) + `#5383` (`82b05131`) | **Benchmark Overlay** — Exact 3-stack codebase matching our full 96m/90m Official Final AgentX & Static/8-Turn benchmarks |
| `reports/deepseek-v4.1-flash-h200-20261227` | This branch | **Permanent Archive** — Technical report, visual HTML/SVG diagrams, 3-harness reviews, scripts, env manifests & compact JSON results |

- Live Feishu Cloud Document (rev 10): https://aicarrier.feishu.cn/docx/CX8IdGwwWoflDexqUxacvRIjnDx

## Contents

- `TECHNICAL_REPORT.md` — Full Chinese technical report with Mermaid diagrams, commit stack tables, 24×H200 head-to-head benchmarks (`Static 8K/32K`, `Dynamic 8-Turn`, `Official Final AgentX 96m/90m`, `GSM8K 200`, `S3/VL/R3/RL`), and 3-harness review closure.
- `visual_architecture.html` — Interactive 5-tab visual architecture & benchmark dashboard.
- `diagrams/` — SVG & Mermaid architecture/benchmark diagrams (`wb1..wb4`).
- `reviews/` — Independent cold-eye reviews from Claude Opus 5.6 XHigh (`opus56_design_review.md`, `opus56_final_review.md`), Codex GPT-6.3-Astra XHigh (`codex63_final_review.md`), and AGY Gemini Neon XHigh (`neon_final_review.md`).
- `scripts/` — All Static/Dynamic 8-Turn, GSM8K 200, AgentX scoring/runner, and competitor baseline scripts.
- `env_manifests/` — Exact hardware, CUDA, Python, and `pip freeze` provenance snapshots captured from `rjob-dev-1` and `rjob-dev-2` prior to shutdown.
- `results/` — Compact verified JSON benchmark outputs (`0` errors across all runs) and `COMPETITOR_BASELINES_README.md`. Full multi-GB raw server/router/pytest logs and SM90 JIT kernel tarballs are archived locally on `LMD-1` (`/nvme1/home/daixu/daixu_v41_work/`).
