<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/platform-Windows%20|%20Linux%20|%20macOS-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License MIT">
</p>

# llama-cpp-tuner 🎯

> Automated parameter tuning for llama.cpp — find your optimal tokens/s with zero guesswork.

**llama-cpp-tuner** is a cross-platform tool that automatically discovers the best `llama-cli` inference parameters for your specific GGUF model **on your exact hardware**. It runs an iterative grid search with early-stopping, handles OOM recovery, supports multimodal models (LLaVA, etc.), and produces a ranked Markdown report with ready-to-use command lines.

---

**English** | [中文](#llama-cpp-tuner-中文)

---

## Why?

Every GGUF model behaves differently on every machine. GPU layers, thread count, batch size, flash attention, KV cache quantization — the combinatorial space is too large to explore manually. This tool does the heavy lifting so you don't have to.

## Features

- **Auto-detects hardware** — CPU cores, RAM, GPU vendor + VRAM on Windows/Linux/macOS
- **Iterative grid search** — Coarse scan first, then fine-tune the best candidate
- **Early-stopping** — Stops when 5 consecutive tests show no improvement
- **Crash recovery** — Handles OOM gracefully, auto-reduces GPU layers and retries
- **Resumable** — All results saved to `llama_tuning_log.json` (JSON Lines); restart anytime
- **Multimodal support** — Auto-detects `mmproj` files alongside GGUF models
- **Comprehensive report** — Top 5 configs, best CLI command, performance breakdown
- **Prefers `llama-bench`** — Falls back to `llama-cli` if not available

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USER/llama-cpp-tuner.git
cd llama-cpp-tuner

# 2. Run (no dependencies beyond Python 3.8+)
python scripts/run_tuner.py \
  --llama-cli /path/to/llama.cpp/build/bin/llama-cli \
  --model /path/to/model.gguf

# Or point to a directory (auto-detect GGUF + mmproj):
python scripts/run_tuner.py \
  --llama-cli /path/to/llama.cpp/build/bin/llama-cli \
  --model /path/to/model_dir/

# 3. Read the report
cat llama_tuning_report.md
```

## Usage

```
python scripts/run_tuner.py \
  --llama-cli PATH            # Path to llama-cli executable (required)
  --model PATH_OR_DIR         # Path to .gguf file or directory (required)
  [--llama-bench PATH]        # Path to llama-bench (optional, auto-detected)
  [--max-tests 50]            # Max test iterations (default: 50)
  [--target balanced]         # balanced | throughput | latency
```

### Optimize for throughput

```bash
python scripts/run_tuner.py --llama-cli ... --model ... --target throughput
```

### Optimize for low latency (TTFT)

```bash
python scripts/run_tuner.py --llama-cli ... --model ... --target latency
```

### Resume an interrupted run

Just re-run the same command — existing results in `llama_tuning_log.json` are automatically skipped.

## What Gets Tuned

| Parameter | Search range | Note |
|---|---|---|
| `-ngl` (GPU layers) | 0 → all layers, step 5 | Capped by VRAM |
| `-t` (threads) | cores-2, cores, cores+2 | |
| `-b` (batch size) | 64, 128, 256, 512, 1024 | |
| `--flash-attn` | on / off | If supported |
| `--cache-type-k/v` | f16, q8_0, q4_0 | If supported |
| `--mlock` | on / off | If supported |

The actual search space adapts to your llama.cpp build — only flags present in `--help` output are tested.

## Sample Report Output

```markdown
# llama.cpp Tuning Report

## Best Parameters
llama-cli -m <model_path> \
  -ngl 20 \
  -t 8 \
  -b 512 \
  --flash-attn

- Prompt processing: 420.5 tokens/s
- Generation: 52.3 tokens/s
```

## Hardware Detection (standalone)

```bash
python scripts/detect_hardware.py
```

Outputs a JSON object with CPU, RAM, GPU, NUMA topology, and recommended thread count.

## Requirements

- **Python 3.8+** (no pip packages required)
- **llama.cpp** (pre-built with `llama-cli`, `llama-bench` recommended)
- A GGUF model file

## Project Structure

```
llama-cpp-tuner/
├── README.md
├── LICENSE
├── SKILL.md                    # WorkBuddy AI skill definition
├── scripts/
│   ├── detect_hardware.py      # Cross-platform hardware detection
│   └── run_tuner.py            # Main tuner orchestrator
└── .gitignore
```

## License

MIT — see [LICENSE](LICENSE) for details.

---

# llama-cpp-tuner (中文)

> llama.cpp 自动推理参数调优工具 — 在你的硬件上找到最优 tokens/s，零猜测成本。

**llama-cpp-tuner** 是一个跨平台工具，能在**你的具体硬件**上为指定的 GGUF 模型自动发现最优的 `llama-cli` 推理参数。它通过迭代式网格搜索 + 早停策略来测试参数组合，自动处理显存溢出恢复，支持多模态模型（LLaVA 等），并生成带排行榜的 Markdown 报告。

## 为什么需要它？

每个 GGUF 模型在不同机器上的表现截然不同。GPU 层数、线程数、批大小、Flash Attention、KV 缓存量化 —— 组合空间太大，手动测试不现实。这个工具替你完成繁重的基准测试工作。

## 功能亮点

- **自动硬件检测** — CPU 核心数、内存、GPU 厂商 + 显存，支持 Win/Linux/macOS
- **迭代网格搜索** — 先大步粗扫，再对最优区间精细搜索
- **智能早停** — 连续 5 次无提升自动终止
- **崩溃恢复** — 遇到 OOM 自动降低 GPU 层数重试
- **可中断恢复** — 所有结果写入 `llama_tuning_log.json`，随时重启继续
- **多模态支持** — 自动检测 GGUF 同目录下的 `mmproj` 投影文件
- **详尽报告** — Top 5 配置、最佳命令行、性能分解
- **优先用 llama-bench** — 不可用时回退到 llama-cli

## 快速开始

```bash
# 1. 克隆
git clone https://github.com/YOUR_USER/llama-cpp-tuner.git
cd llama-cpp-tuner

# 2. 运行（Python 3.8+ 即可，无第三方依赖）
python scripts/run_tuner.py \
  --llama-cli /path/to/llama.cpp/build/bin/llama-cli \
  --model /path/to/model.gguf

# 也可以传目录（自动识别 GGUF + mmproj）：
python scripts/run_tuner.py \
  --llama-cli /path/to/llama.cpp/build/bin/llama-cli \
  --model /path/to/model_dir/

# 3. 查看报告
cat llama_tuning_report.md
```

## 参数说明

```
python scripts/run_tuner.py \
  --llama-cli PATH            # llama-cli 可执行文件路径（必填）
  --model PATH_OR_DIR         # .gguf 文件路径或包含它的目录（必填）
  [--llama-bench PATH]        # llama-bench 路径（可选，自动检测）
  [--max-tests 50]            # 最大测试迭代次数（默认: 50）
  [--target balanced]         # balanced | throughput | latency
```

### 优化吞吐量

```bash
python scripts/run_tuner.py --llama-cli ... --model ... --target throughput
```

### 优化首 token 延迟

```bash
python scripts/run_tuner.py --llama-cli ... --model ... --target latency
```

### 恢复中断的运行

直接重新运行相同命令即可 —— `llama_tuning_log.json` 中已完成的测试会自动跳过。

## 调优的参数

| 参数 | 搜索范围 | 说明 |
|---|---|---|
| `-ngl` (GPU 层数) | 0 → 全部层, 步长 5 | 受显存限制 |
| `-t` (线程数) | 核心数-2, 核心数, 核心数+2 | |
| `-b` (批大小) | 64, 128, 256, 512, 1024 | |
| `--flash-attn` | 开 / 关 | 编译时支持才测试 |
| `--cache-type-k/v` | f16, q8_0, q4_0 | 编译时支持才测试 |
| `--mlock` | 开 / 关 | 编译时支持才测试 |

实际搜索空间会根据你的 llama.cpp 版本自动适配 —— 只测试 `--help` 中存在的参数。

## 报告示例

```markdown
# llama.cpp Tuning Report

## Best Parameters
llama-cli -m <model_path> \
  -ngl 20 \
  -t 8 \
  -b 512 \
  --flash-attn

- Prompt processing: 420.5 tokens/s
- Generation: 52.3 tokens/s
```

## 硬件检测（独立使用）

```bash
python scripts/detect_hardware.py
```

输出 JSON 格式，包含 CPU、内存、GPU、NUMA 拓扑和推荐线程数。

## 运行要求

- **Python 3.8+**（无需 pip 安装任何包）
- **llama.cpp**（需编译好的 `llama-cli`，推荐同时有 `llama-bench`）
- 一个 GGUF 模型文件

## 项目结构

```
llama-cpp-tuner/
├── README.md
├── LICENSE
├── SKILL.md                    # WorkBuddy AI 技能定义
├── scripts/
│   ├── detect_hardware.py      # 跨平台硬件检测
│   └── run_tuner.py            # 主调优编排器
└── .gitignore
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)
