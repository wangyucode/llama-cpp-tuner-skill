#!/usr/bin/env python3
"""Cross-platform hardware detection for llama.cpp tuning.

Outputs JSON with CPU, RAM, and GPU specs. Platform-agnostic — works on
Windows, Linux, and macOS.
"""

import json
import platform
import subprocess
import sys
import os


def run(args, timeout=15):
    """Run a command and return stripped stdout, or None on failure."""
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def detect_cpu():
    """Return dict with CPU model, physical cores, logical cores."""
    system = platform.system()
    info = {"model": "", "physical_cores": 0, "logical_cores": 0}

    if system == "Windows":
        # CPU model and logical cores via WMIC
        wmic = run(["wmic", "cpu", "get", "Name,NumberOfCores,NumberOfLogicalProcessors", "/format:csv"])
        if wmic:
            lines = [l.strip() for l in wmic.splitlines() if l.strip()]
            if len(lines) >= 2:
                fields = lines[1].split(",")
                if len(fields) >= 4:
                    info["model"] = fields[2].strip()
                    try:
                        info["physical_cores"] = int(fields[1].strip())
                    except ValueError:
                        pass
                    try:
                        info["logical_cores"] = int(fields[3].strip())
                    except ValueError:
                        pass

        # Fallback: use Python's os.cpu_count for logical cores
        if info["logical_cores"] == 0:
            info["logical_cores"] = os.cpu_count() or 0

    elif system == "Linux":
        lscpu = run(["lscpu"])
        if lscpu:
            for line in lscpu.splitlines():
                low = line.lower()
                if "model name" in low:
                    info["model"] = line.split(":", 1)[1].strip()
                elif "cpu(s):" == low.strip().split(":")[0].strip() and info["logical_cores"] == 0:
                    try:
                        info["logical_cores"] = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif "core(s) per socket" in low:
                    try:
                        cores_per = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        cores_per = 0
                elif "socket(s)" in low:
                    try:
                        sockets = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        sockets = 0

        # Physical cores = cores per socket * sockets (from lscpu context)
        if "cores_per" in dir() and "sockets" in dir():
            info["physical_cores"] = cores_per * sockets

        if info["physical_cores"] == 0 and info["logical_cores"] > 0:
            info["physical_cores"] = max(1, info["logical_cores"] // 2)

        # NUMA check
        numa = run(["lscpu"])
        info["numa_nodes"] = 0
        if numa:
            for line in numa.splitlines():
                if "NUMA node(s)" in line:
                    try:
                        info["numa_nodes"] = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass

    elif system == "Darwin":
        sysctl_cpu = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if sysctl_cpu:
            info["model"] = sysctl_cpu.strip()

        perf_cores = run(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
        eff_cores = run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
        logical = run(["sysctl", "-n", "hw.logicalcpu"])

        try:
            p = int(perf_cores) if perf_cores else 0
            e = int(eff_cores) if eff_cores else 0
            info["physical_cores"] = p + e
        except (ValueError, TypeError):
            pass
        try:
            info["logical_cores"] = int(logical) if logical else 0
        except (ValueError, TypeError):
            pass

    return info


def detect_ram():
    """Return dict with total RAM in GB and in bytes."""
    info = {"total_gb": 0.0, "total_bytes": 0}
    system = platform.system()

    if system == "Windows":
        wmic = run(["wmic", "memorychip", "get", "Capacity", "/format:csv"])
        if wmic:
            total = 0
            for line in wmic.splitlines()[1:]:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    try:
                        total += int(parts[1].strip())
                    except ValueError:
                        pass
            info["total_bytes"] = total
            info["total_gb"] = round(total / (1024 ** 3), 1)

    elif system == "Linux":
        meminfo = run(["cat", "/proc/meminfo"])
        if meminfo:
            for line in meminfo.splitlines():
                if "MemTotal" in line:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            kb = int(parts[1])
                            info["total_bytes"] = kb * 1024
                            info["total_gb"] = round(kb / (1024 ** 2), 1)
                        except ValueError:
                            pass
                    break

    elif system == "Darwin":
        mem = run(["sysctl", "-n", "hw.memsize"])
        if mem:
            try:
                info["total_bytes"] = int(mem.strip())
                info["total_gb"] = round(info["total_bytes"] / (1024 ** 3), 1)
            except ValueError:
                pass

    return info


def detect_gpu():
    """Return list of GPU dicts with vendor, model, and VRAM in MB."""
    gpus = []
    system = platform.system()

    if system == "Windows":
        wmic = run(["wmic", "path", "win32_videocontroller", "get", "Name,AdapterRAM", "/format:csv"])
        if wmic:
            for line in wmic.splitlines()[1:]:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    name = parts[2].strip() if len(parts) > 2 else ""
                    try:
                        vram = int(parts[1].strip()) if parts[1].strip() else 0
                    except ValueError:
                        vram = 0
                    if name:
                        vendor = "nvidia" if "nvidia" in name.lower() else \
                                 "amd" if ("amd" in name.lower() or "radeon" in name.lower()) else \
                                 "intel" if "intel" in name.lower() else \
                                 "apple" if "apple" in name.lower() else "unknown"
                        gpus.append({
                            "vendor": vendor,
                            "model": name,
                            "vram_mb": vram // (1024 * 1024) if vram > 1024 * 1024 else vram,
                            "vram_gb": round(vram / (1024 ** 3), 1) if vram > 0 else 0.0
                        })

        # Also check nvidia-smi for dedicated NVIDIA GPUs
        nvidia = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        if nvidia:
            for line in nvidia.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        vram_mb = int(parts[1].strip())
                    except ValueError:
                        vram_mb = 0
                    existing = next((g for g in gpus if g["vendor"] == "nvidia"), None)
                    if existing:
                        existing["vram_mb"] = vram_mb
                        existing["vram_gb"] = round(vram_mb / 1024, 1)
                    else:
                        gpus.append({
                            "vendor": "nvidia",
                            "model": parts[0].strip(),
                            "vram_mb": vram_mb,
                            "vram_gb": round(vram_mb / 1024, 1)
                        })

    elif system == "Linux":
        # nvidia-smi
        nvidia = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        if nvidia:
            for line in nvidia.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        vram_mb = int(parts[1].strip())
                    except ValueError:
                        vram_mb = 0
                    gpus.append({
                        "vendor": "nvidia",
                        "model": parts[0].strip(),
                        "vram_mb": vram_mb,
                        "vram_gb": round(vram_mb / 1024, 1)
                    })

        # rocm-smi for AMD
        rocm = run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"])
        if rocm:
            for line in rocm.splitlines():
                if line.startswith("GPU") or not line.strip():
                    continue
                gpus.append({"vendor": "amd", "model": line, "vram_mb": 0, "vram_gb": 0.0})

    elif system == "Darwin":
        sp = run(["system_profiler", "SPDisplaysDataType"])
        if sp:
            current_vendor = "apple"
            for line in sp.splitlines():
                stripped = line.strip()
                if "Chipset Model:" in stripped:
                    gpus.append({
                        "vendor": "apple",
                        "model": stripped.split(":", 1)[1].strip(),
                        "vram_mb": 0,
                        "vram_gb": 0.0
                    })
                elif "VRAM" in stripped or "Total Number of Cores" in stripped:
                    # Apple Silicon unified memory — VRAM is shared
                    pass

    return gpus


def main():
    result = {
        "system": platform.system(),
        "platform": platform.platform(),
        "cpu": detect_cpu(),
        "ram": detect_ram(),
        "gpus": detect_gpu(),
    }

    # Summary decisions
    physical = result["cpu"]["physical_cores"]
    logical = result["cpu"]["logical_cores"]

    # Recommended thread count
    result["recommended_threads"] = max(2, physical) if physical > 0 else max(2, logical)

    # Has discrete GPU
    has_dgpu = any(
        g["vendor"] in ("nvidia", "amd") and g["vram_mb"] > 0
        for g in result["gpus"]
    )
    result["has_discrete_gpu"] = has_dgpu

    # Max usable VRAM for offloading (leave ~1GB headroom)
    total_vram = sum(g["vram_mb"] for g in result["gpus"])
    result["total_vram_mb"] = total_vram
    result["usable_vram_mb"] = max(0, total_vram - 1024) if total_vram > 0 else 0

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
