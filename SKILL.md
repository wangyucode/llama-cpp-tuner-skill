---
name: llama-cpp-tuner
description: Automated llama.cpp inference parameter tuning. Finds optimal ngl, threads, batch-size, flash-attn, KV-cache quantization, and other flags to maximize tokens per second and minimize TTFT on the current hardware. Use when benchmarking or tuning llama.cpp for a GGUF model.
agent_created: true
---

# llama-cpp-tuner

Automatically discover the optimal llama.cpp inference parameters for a GGUF model on the current
hardware. Uses iterative grid search with early-stopping and produces a ranked report.

## Required Inputs

Before tuning begins, collect and validate these inputs. Ask the user directly for any missing item —
never guess a value.

| Input | How to obtain |
|---|---|
| `llama_cpp_path` | User provides the dir containing `llama-cli` (and `llama-bench`, if available), or the full path to `llama-cli`. |
| `model_path` | Path to a `.gguf` file, or a directory containing one. For multimodal models (LLaVA etc.), the directory should also contain the `mmproj` projector file — the tuner auto-detects it. |
| Hardware info | Run `scripts/detect_hardware.py` for cross-platform auto-detection, then confirm with the user. |
| Tuning target | Ask: optimize for **tokens/s** (throughput), **TTFT** (latency), or balanced. Default: balanced. |

## Workflow

### Phase 1 — Pre-checks

1. Verify `llama-cli` is executable. If the user gave a directory path, search for `llama-cli`
   (or `llama-cli.exe` on Windows) inside it. Also note whether `llama-bench` exists in the same
   directory — if present, prefer it for benchmarking.
2. Validate model path and resolve GGUF file:
   - If `model_path` is a directory, scan for `*.gguf` files inside it. If exactly one is found,
     use it as the model. If multiple are found, ask the user to choose. If none, abort.
   - If `model_path` is a `.gguf` file, use it directly.
   - In the same directory, scan for `*mmproj*` files (e.g. `mmproj-model-f16.gguf`).
     If found, record the path — it will be passed to benchmark commands via `--mmproj`.
   - Record the resolved paths as `resolved_gguf` and `resolved_mmproj`.
3. Run `llama-cli --help` (or `-h`) and record every parameter relevant to performance.
   Key parameters to scan for:
   - `-ngl` / `--n-gpu-layers`, `-t` / `--threads`, `-tb` / `--threads-batch`
   - `-b` / `--batch-size`, `-ub` / `--ubatch-size`
   - `-c` / `--ctx-size`
   - `-fa` / `--flash-attn`, `--mla`
   - `--cache-type-k`, `--cache-type-v`
   - `--mlock`, `--no-mmap`, `--numa`
   - MTP-related flags (e.g. `--mla`, `--draft-model`, `-mmp`)
   - Any flag described as "speed" or "performance" in help output.
4. Run `scripts/detect_hardware.py` and confirm the detected specs with the user.
5. Run `llama-cli -m RESOLVED_GGUF --metadata` (redirect stderr to stdout) to extract model layer count, parameter count,
   and quantization type. Parse from the header block.

### Phase 2 — Build the Search Space

Construct the parameter grid from hardware constraints and available flags.

| Parameter | Search values | Constraint |
|---|---|---|
| `-ngl` | 0, then steps of 5 up to `total_layers` | Capped by GPU VRAM |
| `-t` | `physical_cores - 2`, `physical_cores`, `physical_cores + 2` | Never exceed total logical cores |
| `-b` | 64, 128, 256, 512, 1024 | Not exceeding `--help` max |
| `-fa` / flash-attn | on, off | Only if supported |
| `--cache-type-{k,v}` | f16, q8_0, q4_0 | Only if supported |
| Boolean flags | on, off | `--mlock`, `--no-mmap`, `--numa` if listed in help |
| MTP | on, off | Only if supported flags present |

**Grid strategy:** Coarse scan first (large steps), then fine-tune around the top candidate. For
`-ngl`, start with steps of 5; once the best range is identified, narrow to steps of 1.

### Phase 3 — Benchmark Execution

All results are saved to `llama_tuning_log.json` in the current working directory (JSON Lines
format). On restart, read existing entries and skip already-tested parameter combinations.

#### Using llama-bench (preferred)

```bash
llama-bench -m RESOLVED_GGUF [--mmproj RESOLVED_MMPROJ] -p NGL T B KV BOOL_FLAGS -n 128 -pg 1,512 -o json
```

Parse the JSON output to extract:
- `avg_pp_tokens_per_second` (prompt processing speed)
- `avg_tg_tokens_per_second` (generation speed)
- If available: `first_token_ms` (TTFT)

#### Fallback to llama-cli

If `llama-bench` is not available, use `llama-cli` with a fixed prompt:

```bash
llama-cli -m RESOLVED_GGUF [--mmproj RESOLVED_MMPROJ] PARAMS --prompt "Benchmarking test." -n 100 --log-disable --no-display-prompt
```

Parse stderr/stdout for `eval time` and token counts. Compute `tokens/s = generated_tokens / eval_time`.

#### Error Recovery

If a test crashes with OOM or allocation failure:
1. Record the combination as failed (`{"error": "OOM"}`) in the log.
2. Reduce `-ngl` by 5 or `-b` by one step, then retry.
3. Skip the combination if it fails twice.

#### Progress Reporting

After every 5 test completions, report current best to the user:

```
[Progress] 15/40 tests done. Best so far: tokens/s=52.3, TTFT=198ms
(params: -ngl 20 -b 512 -t 8 --flash-attn)
```

### Phase 4 — Stopping Conditions

Stop the search when **any** of these conditions is met:

1. The best `tokens/s` has not improved for 5 consecutive tests (and TTFT has not improved either).
2. Total test count reaches 50.
3. All candidate parameter combinations have been exhausted.
4. User manually interrupts (still produce a partial report).

### Phase 5 — Generate Report

Produce `llama_tuning_report.md` with these sections:

1. **System Info** — CPU model, physical/logical cores, total RAM, GPU model + VRAM.
2. **Model Info** — Path, parameter count, quantization type (from GGUF metadata).
3. **llama.cpp Version** — Output of `llama-cli --version`.
4. **Search Summary** — Total combinations tested, elapsed time, skipped/errored count.
5. **Best Parameters** — Full `llama-cli` command line (including `--mmproj` if multimodal), with `tokens/s` (prompt + generation) and TTFT in ms.
6. **Top 5 Configurations** — Table sorted by `tokens/s`, showing parameters and metrics.
7. **Tuning Notes** — Brief explanation of why key parameters were chosen (e.g., GPU layer limit due to VRAM, flash-attn impact).

## Bundled Scripts

### `scripts/detect_hardware.py`

Cross-platform hardware detector. Run it to auto-detect CPU, RAM, and GPU specs. Outputs a
JSON object. **Always confirm the detected values with the user before proceeding.**

### `scripts/run_tuner.py`

Orchestrator script that automates the full tuning loop: reads/writes `llama_tuning_log.json`,
iterates through the search grid, runs benchmarks, and generates `llama_tuning_report.md`.

Usage:

```bash
python scripts/run_tuner.py \
  --llama-cli PATH \
  --model PATH_OR_DIR \
  [--llama-bench PATH] \
  [--max-tests 50] \
  [--target balanced|throughput|latency]
```

`--model` accepts a `.gguf` file path or a directory containing GGUF files.
If a `*mmproj*` file is found alongside the model, it is automatically included
in benchmark commands.

## Safety Rules

- Never install software without explicit user permission.
- Only write `llama_tuning_log.json` and `llama_tuning_report.md` in the working directory.
- If any command produces no output for 5 minutes, terminate it, record the failure, and continue.
- Do not modify system files, environment variables, or GPU driver settings.
