#!/usr/bin/env python3
"""llama-cpp-tuner — Automated grid-search tuner for llama.cpp inference parameters.

Usage:
    python run_tuner.py --llama-cli <path> --model <path> [--llama-bench <path>] [...]

Reads/writes llama_tuning_log.json (JSON Lines) for resume support.
Produces llama_tuning_report.md on completion.
"""

import argparse
import glob
import itertools
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def parse_llama_bench_json(stdout):
    """Parse llama-bench JSON output. Returns dict or None."""
    try:
        # llama-bench -o json may produce multiple JSON objects; take the last
        lines = [l.strip() for l in stdout.splitlines() if l.strip()]
        for line in reversed(lines):
            try:
                data = json.loads(line)
                if isinstance(data, dict) and "avg_ts" in data:
                    return {
                        "tokens_per_sec": round(data.get("avg_ts", 0), 2),
                        "pp_tokens_per_sec": round(data.get("avg_pp", 0), 2),
                        "tg_tokens_per_sec": round(data.get("avg_tg", 0), 2),
                    }
            except json.JSONDecodeError:
                continue
    except Exception:
        pass
    return None


def parse_llama_bench_text(stdout):
    """Parse llama-bench text output. Returns dict or None."""
    result = {}
    for line in stdout.splitlines():
        # Look for tokens/s patterns
        m = re.search(r"pp\s+(\d+)\s+.*?(\d+\.\d+)\s+t/s", line)
        if m:
            result["pp_tokens_per_sec"] = round(float(m.group(2)), 2)
        m = re.search(r"tg\s+(\d+)\s+.*?(\d+\.\d+)\s+t/s", line)
        if m:
            result["tg_tokens_per_sec"] = round(float(m.group(2)), 2)
        m = re.search(r"total\s+.*?(\d+\.\d+)\s+t/s", line.lower())
        if m:
            result["tokens_per_sec"] = round(float(m.group(1)), 2)
    return result if result else None


def parse_llama_cli_output(stdout, stderr):
    """Parse llama-cli inference output. Returns dict or None."""
    combined = (stdout or "") + "\n" + (stderr or "")

    result = {}

    # Pattern: "eval time = 1234.56 ms / 100 runs"
    m = re.search(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", combined)
    if m:
        eval_ms = float(m.group(1))
        tokens = int(m.group(2))
        if tokens > 0:
            result["tokens_per_sec"] = round(tokens / (eval_ms / 1000), 2)

    # Pattern: "llama_print_timings: prompt eval time = ..."
    m = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", combined)
    if m:
        prompt_ms = float(m.group(1))
        prompt_tokens = int(m.group(2))
        if prompt_tokens > 0:
            result["pp_tokens_per_sec"] = round(prompt_tokens / (prompt_ms / 1000), 2)

    # Pattern: "llama_print_timings:        eval time = ..."
    m = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", combined)
    if m and "tokens_per_sec" not in result:
        eval_ms = float(m.group(1))
        tokens = int(m.group(2))
        if tokens > 0:
            result["tokens_per_sec"] = round(tokens / (eval_ms / 1000), 2)

    return result if result else None


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------

def resolve_model(model_path):
    """Resolve model path to a GGUF file and optional mmproj.

    Returns (gguf_path, mmproj_path) tuple. mmproj_path may be None.
    Raises SystemExit if no valid GGUF is found.
    """
    if os.path.isfile(model_path):
        if model_path.endswith('.gguf'):
            model_dir = os.path.dirname(model_path) or '.'
            return model_path, _find_mmproj(model_dir)
        else:
            print(f"Error: File exists but is not a .gguf file: {model_path}", file=sys.stderr)
            sys.exit(1)

    if os.path.isdir(model_path):
        gguf_files = sorted(
            [f for f in glob.glob(os.path.join(model_path, '*.gguf'))
             if 'mmproj' not in os.path.basename(f).lower()]
        )
        if not gguf_files:
            print(f"Error: No .gguf files found in {model_path}", file=sys.stderr)
            sys.exit(1)
        if len(gguf_files) == 1:
            gguf = gguf_files[0]
        else:
            print(f"Multiple .gguf files found in {model_path}:")
            for i, f in enumerate(gguf_files):
                print(f"  [{i}] {os.path.basename(f)}")
            print("Please specify the exact .gguf file path instead of the directory.")
            sys.exit(1)
        return gguf, _find_mmproj(model_path)

    print(f"Error: model path not found: {model_path}", file=sys.stderr)
    sys.exit(1)


def _find_mmproj(directory):
    """Scan directory for a *mmproj* file. Returns path or None."""
    candidates = sorted(glob.glob(os.path.join(directory, '*mmproj*')))
    if candidates:
        found = candidates[0]
        print(f"  Detected mmproj: {os.path.basename(found)}")
        return found
    return None


# ---------------------------------------------------------------------------
# Parameter handling
# ---------------------------------------------------------------------------

def parse_llama_help(llama_cli_path):
    """Run --help and extract supported performance flags."""
    try:
        result = subprocess.run(
            [llama_cli_path, "--help"], capture_output=True, text=True, timeout=30
        )
        return result.stdout + "\n" + result.stderr
    except Exception as e:
        print(f"Warning: Failed to run --help: {e}", file=sys.stderr)
        return ""


def detect_supported_flags(help_text):
    """Detect which flags are supported by this llama.cpp build."""
    flags = {
        "flash_attn": "--flash-attn" in help_text or "-fa" in help_text,
        "mla": "--mla" in help_text,
        "cache_type_k": "--cache-type-k" in help_text,
        "cache_type_v": "--cache-type-v" in help_text,
        "mlock": "--mlock" in help_text,
        "no_mmap": "--no-mmap" in help_text,
        "numa": "--numa" in help_text,
        "ubatch_size": "--ubatch-size" in help_text or "-ub" in help_text,
    }
    return flags


def get_model_layers(llama_cli_path, model_path):
    """Extract total layer count from GGUF metadata."""
    try:
        result = subprocess.run(
            [llama_cli_path, "-m", model_path, "--metadata"],
            capture_output=True, text=True, timeout=30
        )
        output = result.stdout + result.stderr

        # Look for "n_layer" or "block_count" in metadata
        m = re.search(r'(?:n_layer|block_count)\s*[:=]\s*(\d+)', output)
        if m:
            return int(m.group(1))

        # Fallback: count "layer" entries
        layers = re.findall(r'layer\.(\d+)', output)
        if layers:
            return max(int(l) for l in layers) + 1
    except Exception as e:
        print(f"Warning: Could not get model layers: {e}", file=sys.stderr)
    return 0


def get_model_info(llama_cli_path, model_path):
    """Extract model info: total layers, param count, quant type."""
    info = {"layers": 0, "params": "", "quant": ""}
    try:
        result = subprocess.run(
            [llama_cli_path, "-m", model_path, "--metadata"],
            capture_output=True, text=True, timeout=30
        )
        output = result.stdout + result.stderr

        # Layers
        m = re.search(r'(?:n_layer|block_count)\s*[:=]\s*(\d+)', output)
        if m:
            info["layers"] = int(m.group(1))
        else:
            layers = re.findall(r'layer\.(\d+)', output)
            info["layers"] = max(int(l) for l in layers) + 1 if layers else 0

        # Model name / size
        m = re.search(r'general\.name\s*=\s*(\S+)', output)
        if m:
            info["name"] = m.group(1)

        # Quantization
        m = re.search(r'general\.file_type\s*=\s*(\d+)', output)
        if m:
            quant_map = {
                "1": "F16", "2": "F32", "3": "Q4_0", "4": "Q4_0", "5": "Q4_1",
                "6": "Q4_1", "7": "Q8_0", "8": "Q8_1", "9": "Q2_K", "10": "Q3_K_S",
                "11": "Q3_K_M", "12": "Q3_K_L", "13": "Q4_K_S", "14": "Q4_K_M",
                "15": "Q5_K_S", "16": "Q5_K_M", "17": "Q6_K", "18": "IQ2_XXS",
                "19": "IQ2_XS", "20": "IQ3_XXS", "21": "IQ3_S", "22": "IQ2_S",
                "23": "IQ1_S", "24": "IQ1_M", "25": "BF16",
            }
            info["quant"] = quant_map.get(m.group(1), f"type_{m.group(1)}")
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------

def build_search_grid(flags, num_layers, physical_cores, usable_vram_mb, target):
    """Build parameter grid based on hardware and supported flags."""
    grid = {}

    # GPU layers
    if num_layers > 0 and usable_vram_mb > 0:
        max_gl = num_layers
        # Coarse scan
        grid["ngl"] = list(range(0, max_gl + 1, 5))
        if max_gl not in grid["ngl"]:
            grid["ngl"].append(max_gl)
    else:
        grid["ngl"] = [0]

    # Threads
    grid["threads"] = sorted(set([
        max(2, physical_cores - 2),
        physical_cores,
        physical_cores + 2,
    ]))

    # Batch size
    grid["batch"] = [64, 128, 256, 512]
    if usable_vram_mb > 4096:
        grid["batch"].append(1024)

    # Boolean flags
    if flags["flash_attn"]:
        grid["flash_attn"] = [False, True]

    if flags["mlock"]:
        grid["mlock"] = [False, True]

    # KV cache quant
    if flags["cache_type_k"]:
        grid["cache_kv"] = ["f16", "q8_0", "q4_0"]

    # Remove empty groups
    return {k: v for k, v in grid.items() if v}


def grid_to_cli_args(combo, llama_cli, model, flags, mmproj=None):
    """Convert a parameter combination dict to command-line args list."""
    args = [llama_cli, "-m", model, "--no-display-prompt"]
    if mmproj:
        args.extend(["--mmproj", mmproj])

    if "ngl" in combo:
        args.extend(["-ngl", str(combo["ngl"])])
    if "threads" in combo:
        args.extend(["-t", str(combo["threads"])])
    if "batch" in combo:
        args.extend(["-b", str(combo["batch"])])
    if combo.get("flash_attn"):
        args.append("--flash-attn")
    if combo.get("mlock"):
        args.append("--mlock")
    if "cache_kv" in combo:
        args.extend(["--cache-type-k", combo["cache_kv"]])
        args.extend(["--cache-type-v", combo["cache_kv"]])

    return args


def grid_to_bench_args(combo, llama_bench, model, mmproj=None):
    """Convert a parameter combination dict to llama-bench args."""
    args = [llama_bench, "-m", model, "-n", "128", "-pg", "1,512", "-o", "json"]
    if mmproj:
        args.extend(["--mmproj", mmproj])

    if "ngl" in combo:
        args.extend(["-ngl", str(combo["ngl"])])
    if "threads" in combo:
        args.extend(["-t", str(combo["threads"])])
    if "batch" in combo:
        args.extend(["-b", str(combo["batch"])])
    if combo.get("flash_attn"):
        args.append("-fa")
    if combo.get("mlock"):
        args.append("--mlock")
    if "cache_kv" in combo:
        args.extend(["--cache-type-k", combo["cache_kv"]])
        args.extend(["--cache-type-v", combo["cache_kv"]])

    return args


def combo_key(combo):
    """Generate a deterministic string key for a parameter combo."""
    return json.dumps(combo, sort_keys=True)


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def load_log(log_path):
    """Load existing tuning log. Returns list of result dicts."""
    results = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return results


def save_result(log_path, combo, metrics, error=None):
    """Append a result to the log file."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "params": combo,
        "metrics": metrics or {},
        "error": error,
    }
    with open(log_path, "r+" if os.path.exists(log_path) else "w", encoding="utf-8") as f:
        # Read existing content to check if file ends with newline
        existing = f.read()
        if existing and not existing.endswith("\n"):
            f.write("\n")
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def tested_keys(log_entries):
    """Return set of already-tested parameter keys."""
    return {combo_key(e["params"]) for e in log_entries}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_report(log_entries, system_info, model_info, llama_version,
                    elapsed, target, log_path, report_path, mmproj_path=None):
    """Generate llama_tuning_report.md."""
    successful = [e for e in log_entries if e.get("error") is None and e.get("metrics")]
    failed = [e for e in log_entries if e.get("error")]

    if not successful:
        print("No successful benchmarks to report.", file=sys.stderr)
        return

    # Sort by tokens/s descending
    sorted_results = sorted(
        successful,
        key=lambda e: e["metrics"].get("tokens_per_sec", 0),
        reverse=True,
    )
    best = sorted_results[0]
    top5 = sorted_results[:5]

    lines = []
    lines.append("# llama.cpp Tuning Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Total time:** {elapsed}")
    lines.append("")

    # System info
    lines.append("## System Information")
    lines.append("")
    cpu = system_info.get("cpu", {})
    ram = system_info.get("ram", {})
    gpus = system_info.get("gpus", [])
    lines.append(f"- **CPU:** {cpu.get('model', 'Unknown')}")
    lines.append(f"- **Cores:** {cpu.get('physical_cores', '?')} physical / {cpu.get('logical_cores', '?')} logical")
    lines.append(f"- **RAM:** {ram.get('total_gb', 0)} GB")
    if gpus:
        for g in gpus:
            lines.append(f"- **GPU:** {g.get('vendor', '?').upper()} {g.get('model', '?')} ({g.get('vram_gb', 0)} GB VRAM)")
    else:
        lines.append("- **GPU:** None detected (CPU-only)")
    lines.append("")

    # Model info
    lines.append("## Model Information")
    lines.append("")
    lines.append(f"- **Name:** {model_info.get('name', 'Unknown')}")
    lines.append(f"- **Layers:** {model_info.get('layers', '?')}")
    lines.append(f"- **Quantization:** {model_info.get('quant', 'Unknown')}")
    if mmproj_path:
        lines.append(f"- **mmproj:** {mmproj_path}")
    lines.append(f"- **Version:** {llama_version}")
    lines.append("")

    # Summary
    lines.append("## Search Summary")
    lines.append("")
    lines.append(f"- **Total tests:** {len(log_entries)}")
    lines.append(f"- **Successful:** {len(successful)}")
    lines.append(f"- **Failed:** {len(failed)}")
    lines.append(f"- **Target:** {target}")
    lines.append("")

    # Best params
    lines.append("## Best Parameters")
    lines.append("")
    bp = best["params"]
    lines.append("```bash")
    cmd_parts = ["llama-cli", "-m", "<model_path>"]
    if mmproj_path:
        cmd_parts.extend(["--mmproj", "<mmproj_path>"])
    if "ngl" in bp:
        cmd_parts.extend(["-ngl", str(bp["ngl"])])
    if "threads" in bp:
        cmd_parts.extend(["-t", str(bp["threads"])])
    if "batch" in bp:
        cmd_parts.extend(["-b", str(bp["batch"])])
    if bp.get("flash_attn"):
        cmd_parts.append("--flash-attn")
    if bp.get("mlock"):
        cmd_parts.append("--mlock")
    if "cache_kv" in bp:
        cmd_parts.extend(["--cache-type-k", bp["cache_kv"]])
        cmd_parts.extend(["--cache-type-v", bp["cache_kv"]])
    lines.append(" \\\n  ".join(cmd_parts))
    lines.append("```")
    lines.append("")

    bm = best["metrics"]
    lines.append(f"- **Prompt processing:** {bm.get('pp_tokens_per_sec', 'N/A')} tokens/s")
    lines.append(f"- **Generation:** {bm.get('tg_tokens_per_sec', bm.get('tokens_per_sec', 'N/A'))} tokens/s")
    lines.append("")

    # Top 5 table
    lines.append("## Top 5 Configurations")
    lines.append("")
    lines.append("| # | tokens/s | PP t/s | TG t/s | -ngl | -t | -b | FA | Cache KV | mlock |")
    lines.append("|---|----------|--------|--------|------|----|----|----|----------|-------|")
    for i, entry in enumerate(top5, 1):
        p = entry["params"]
        m = entry["metrics"]
        fa = "Yes" if p.get("flash_attn") else "No"
        ml = "Yes" if p.get("mlock") else "No"
        kv = p.get("cache_kv", "-")
        lines.append(
            f"| {i} | {m.get('tokens_per_sec', '-')} | "
            f"{m.get('pp_tokens_per_sec', '-')} | "
            f"{m.get('tg_tokens_per_sec', '-')} | "
            f"{p.get('ngl', 0)} | {p.get('threads', '-')} | "
            f"{p.get('batch', '-')} | {fa} | {kv} | {ml} |"
        )
    lines.append("")

    # Tuning notes
    lines.append("## Tuning Notes")
    lines.append("")
    lines.append(f"- Best result achieved with `-ngl {bp.get('ngl', 0)}` GPU layers." +
                 (" Flash Attention enabled." if bp.get("flash_attn") else ""))
    if "ngl" in bp and bp["ngl"] == 0:
        lines.append("- Pure CPU inference was optimal — no GPU acceleration used.")
    if bp.get("cache_kv"):
        lines.append(f"- KV cache quantization set to `{bp['cache_kv']}`.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Report written to {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="llama-cpp-tuner")
    parser.add_argument("--llama-cli", required=True, help="Path to llama-cli executable")
    parser.add_argument("--model", required=True, help="Path to .gguf file, or directory containing one")
    parser.add_argument("--llama-bench", help="Path to llama-bench executable (optional)")
    parser.add_argument("--max-tests", type=int, default=50, help="Max test iterations")
    parser.add_argument("--target", choices=["balanced", "throughput", "latency"], default="balanced")
    parser.add_argument("--log", default="llama_tuning_log.json", help="Log file path")
    parser.add_argument("--report", default="llama_tuning_report.md", help="Report file path")
    args = parser.parse_args()

    # Validate paths
    if not os.path.isfile(args.llama_cli):
        print(f"Error: llama-cli not found at {args.llama_cli}", file=sys.stderr)
        sys.exit(1)

    gguf_path, mmproj_path = resolve_model(args.model)

    use_bench = args.llama_bench and os.path.isfile(args.llama_bench)

    print(f"llama-cpp-tuner starting...")
    print(f"  llama-cli: {args.llama_cli}")
    print(f"  model: {gguf_path}")
    if mmproj_path:
        print(f"  mmproj: {mmproj_path}")
    print(f"  bench: {'llama-bench' if use_bench else 'llama-cli (fallback)'}")
    print(f"  target: {args.target}")
    print(f"  max tests: {args.max_tests}")

    # Pre-checks
    help_text = parse_llama_help(args.llama_cli)
    flags = detect_supported_flags(help_text)
    print(f"  supported flags: {json.dumps(flags)}")

    model_info = get_model_info(args.llama_cli, gguf_path)
    print(f"  model: {model_info}")

    # Get version
    try:
        ver = subprocess.run([args.llama_cli, "--version"], capture_output=True, text=True, timeout=10)
        llama_version = ver.stdout.strip() or ver.stderr.strip()
    except Exception:
        llama_version = "unknown"

    # Load hardware info
    script_dir = os.path.dirname(os.path.abspath(__file__))
    detect_script = os.path.join(script_dir, "detect_hardware.py")
    if os.path.exists(detect_script):
        try:
            hw = subprocess.run(
                [sys.executable, detect_script],
                capture_output=True, text=True, timeout=30
            )
            system_info = json.loads(hw.stdout)
        except Exception:
            system_info = {}
    else:
        system_info = {}

    # Build search grid
    physical_cores = system_info.get("recommended_threads", os.cpu_count() or 4)
    usable_vram = system_info.get("usable_vram_mb", 0)

    grid = build_search_grid(flags, model_info.get("layers", 0), physical_cores, usable_vram, args.target)

    # Expand grid into list of combos
    keys = list(grid.keys())
    values = list(grid.values())
    combos = [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    print(f"  search space: {len(combos)} combinations")
    print(f"  grid: {json.dumps(grid)}")
    print()

    # Load existing results
    log_entries = load_log(args.log)
    tested = tested_keys(log_entries)
    pending = [c for c in combos if combo_key(c) not in tested]
    print(f"  already tested: {len(tested)}, remaining: {len(pending)}")
    print()

    start_time = time.time()

    # Benchmark loop
    best_tokens_s = max(
        (e["metrics"].get("tokens_per_sec", 0) for e in log_entries if e.get("metrics")),
        default=0
    )
    best_combo = None
    no_improvement_count = 0
    test_count = len(tested)

    for combo in pending:
        if test_count >= args.max_tests:
            print(f"Reached max test count ({args.max_tests}). Stopping.")
            break
        if no_improvement_count >= 5:
            print(f"No improvement for 5 consecutive tests. Stopping early.")
            break

        test_count += 1
        metrics = None
        error = None

        try:
            if use_bench:
                cmd = grid_to_bench_args(combo, args.llama_bench, gguf_path, mmproj_path)
            else:
                cmd = grid_to_cli_args(combo, args.llama_cli, gguf_path, flags, mmproj_path)
                cmd.extend(["--prompt", "Benchmarking test.", "-n", "100", "--log-disable"])

            print(f"[{test_count}/{min(len(combos), args.max_tests)}] Testing: {combo_key(combo)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            output = result.stdout + "\n" + result.stderr

            if use_bench:
                metrics = parse_llama_bench_json(output) or parse_llama_bench_text(output)
            else:
                metrics = parse_llama_cli_output(result.stdout, result.stderr)

            if metrics:
                tps = metrics.get("tokens_per_sec", 0)
                print(f"  -> tokens/s={tps}")
                if tps > best_tokens_s:
                    best_tokens_s = tps
                    best_combo = combo
                    no_improvement_count = 0
                    print(f"  -> NEW BEST!")
                else:
                    no_improvement_count += 1
            else:
                error = "Failed to parse output"
                no_improvement_count += 1
                print(f"  -> parse error")

        except subprocess.TimeoutExpired:
            error = "timeout"
            no_improvement_count += 1
            print(f"  -> timeout")
        except Exception as e:
            error = str(e)
            no_improvement_count += 1
            print(f"  -> error: {e}")

        save_result(args.log, combo, metrics, error)

        # Progress report every 5 tests
        if test_count % 5 == 0:
            print(f"\n  [Progress] {test_count}/{min(len(combos), args.max_tests)} tests done. "
                  f"Best: tokens/s={best_tokens_s}")
            if best_combo:
                print(f"  Best params: {combo_key(best_combo)}")
            print()

    elapsed = timedelta(seconds=int(time.time() - start_time))

    # Reload full log for report
    log_entries = load_log(args.log)

    print(f"\nSearch complete. {len(log_entries)} tests in {elapsed}.")
    print(f"Best tokens/s: {best_tokens_s}")

    generate_report(log_entries, system_info, model_info, llama_version,
                   str(elapsed), args.target, args.log, args.report, mmproj_path)


if __name__ == "__main__":
    main()
