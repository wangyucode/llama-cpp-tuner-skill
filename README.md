<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/platform-Windows%20|%20Linux%20|%20macOS-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License MIT">
</p>

# llama-cpp-tuner 🎯

> An AI agent skill that automatically tunes llama.cpp inference parameters for your GGUF model on your exact hardware.

Give your AI agent this skill, point it at a GGUF model, and it will run an iterative grid search to find the optimal `-ngl`, `-t`, `-b`, `--flash-attn`, KV-cache quantization, and more — producing a ranked report with ready-to-use CLI commands.

---

**English** | [中文](#llama-cpp-tuner-中文)

---

## What It Does

Your agent will:

1. Auto-detect CPU, RAM, GPU specs on Windows / Linux / macOS
2. Scan the model directory for GGUF files (and `mmproj` for multimodal models)
3. Run an iterative grid search with early-stopping — coarse scan first, then fine-tune
4. Handle OOM crashes gracefully (auto-reduce GPU layers, retry)
5. Save results to `llama_tuning_log.json` — interrupt and resume anytime
6. Generate `llama_tuning_report.md` with Top 5 configs and the best CLI command

## Supported AI Agents

Works with any agent platform that supports custom skills via `SKILL.md`:

- **WorkBuddy** / **CodeBuddy** — place in `~/.workbuddy/skills/`
- **Claude Code** — place in `~/.claude/skills/`
- **OpenClaw** / **Hermes Agent** — see their skill directory docs

## Install

Pick the directory your agent uses for custom skills, then:

```bash
# Option A: clone directly
git clone https://github.com/YOUR_USER/llama-cpp-tuner.git ~/.workbuddy/skills/llama-cpp-tuner

# Option B: download + extract
# Drop the llama-cpp-tuner/ folder into your agent's skills directory
```

That's it. Your agent will pick up `SKILL.md` on the next session.

## Usage

Once installed, just ask your agent:

> "Tune this model for my hardware: `/path/to/model.gguf`, llama.cpp is at `/path/to/llama.cpp/build/bin/`"

The agent will follow the workflow defined in `SKILL.md` and handle everything from hardware detection to report generation.

### Requirements

- **Python 3.8+** (zero pip dependencies)
- **llama.cpp** pre-built with `llama-cli` (`llama-bench` recommended but optional)
- A GGUF model file

## Project Structure

```
llama-cpp-tuner/
├── SKILL.md                    # AI agent workflow definition
├── README.md                   # This file
├── LICENSE                     # MIT
├── .gitignore
└── scripts/
    ├── detect_hardware.py      # Cross-platform hardware detection
    └── run_tuner.py            # Grid search orchestrator + report generator
```

## License

MIT

---

# llama-cpp-tuner (中文)

> 一个 AI 智能体技能——在你的硬件上为你的 GGUF 模型自动调优 llama.cpp 推理参数。

把这个技能交给你的 AI 智能体，指向一个 GGUF 模型，它就会自动运行迭代网格搜索，找到最优的 `-ngl`、`-t`、`-b`、`--flash-attn`、KV 缓存量化等参数组合，并生成带排行榜和现成命令行的报告。

## 它能做什么

你的智能体会：

1. 自动检测 CPU、内存、GPU 信息（Windows / Linux / macOS）
2. 扫描模型目录中的 GGUF 文件（并自动识别多模态模型的 `mmproj`）
3. 运行迭代式网格搜索 + 早停——先粗扫再细搜
4. 遇到显存溢出自动降低 GPU 层数重试
5. 所有结果写入 `llama_tuning_log.json`，随时中断随时恢复
6. 生成 `llama_tuning_report.md`，包含 Top 5 配置和最佳命令行

## 支持的 AI 智能体

适用于任何支持通过 `SKILL.md` 加载自定义技能的平台：

- **WorkBuddy** / **CodeBuddy** — 放到 `~/.workbuddy/skills/`
- **Claude Code** — 放到 `~/.claude/skills/`
- **OpenClaw** / **Hermes Agent** — 参照其技能目录文档

## 安装

找到你的智能体存放自定义技能的目录，然后：

```bash
# 方式 A：直接克隆
git clone https://github.com/YOUR_USER/llama-cpp-tuner.git ~/.workbuddy/skills/llama-cpp-tuner

# 方式 B：下载解压
# 将 llama-cpp-tuner/ 文件夹放入智能体的 skills 目录即可
```

搞定。下次会话你的智能体就会加载 `SKILL.md`。

## 使用

安装后，直接告诉你的智能体：

> "帮我调优这个模型：`/path/to/model.gguf`，llama.cpp 在 `/path/to/llama.cpp/build/bin/`"

智能体会按照 `SKILL.md` 定义的工作流，自动完成硬件检测到报告生成的全过程。

### 运行要求

- **Python 3.8+**（无需 pip 安装任何包）
- **llama.cpp** 编译好的 `llama-cli`（推荐同时有 `llama-bench`）
- 一个 GGUF 模型文件

## 项目结构

```
llama-cpp-tuner/
├── SKILL.md                    # AI 智能体工作流定义
├── README.md                   # 本文件
├── LICENSE                     # MIT
├── .gitignore
└── scripts/
    ├── detect_hardware.py      # 跨平台硬件检测
    └── run_tuner.py            # 网格搜索编排器 + 报告生成
```

## 许可证

MIT
