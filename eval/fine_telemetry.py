#!/usr/bin/env python3
# Uses ctypes against `libnvidia-ml.so.1` + `/sys/class/powercap/intel-rapl` so the daemon runs on
# the host Python without extra packages (<0.02% CPU, 0% GPU). For windows > ~18 min, unwrap 1Hz
# `fast_1hz_energy_clocks.tsv` via `qwen38_quant.rapl_unwrap` rather than two-snapshot `diff`.
from __future__ import annotations

import argparse
import contextlib
import ctypes
import glob
import json
import math
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

A100_PCIE_PEAK_BW_GBS = 1935.0
A100_PCIE_PEAK_TFLOPS_BF16 = 312.0


class NVMLProbe:
    """Direct ctypes wrapper around libnvidia-ml.so.1 (zero external Python dependencies)."""

    def __init__(self, device_index: int = 0) -> None:
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._check(self.lib.nvmlInit_v2(), "nvmlInit_v2")
        self.handle = ctypes.c_void_p()
        self._check(
            self.lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint(device_index), ctypes.byref(self.handle)
            ),
            "nvmlDeviceGetHandleByIndex_v2",
        )

    @staticmethod
    def _check(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with NVML rc={rc}")

    def read_fast(self) -> dict[str, Any]:
        # 1. Total energy consumption in millijoules since driver load
        energy_mj = ctypes.c_ulonglong(0)
        self.lib.nvmlDeviceGetTotalEnergyConsumption(
            self.handle, ctypes.byref(energy_mj)
        )

        # 2. Instantaneous power in milliwatts
        power_mw = ctypes.c_uint(0)
        self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(power_mw))

        # 3. Current clock throttle event bitmask
        reasons = ctypes.c_ulonglong(0)
        fn_reasons = getattr(
            self.lib,
            "nvmlDeviceGetCurrentClocksEventReasons",
            getattr(self.lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None),
        )
        if fn_reasons is not None:
            fn_reasons(self.handle, ctypes.byref(reasons))

        # 4. Clocks (0 = Graphics/SM, 2 = Memory)
        sm_mhz = ctypes.c_uint(0)
        mem_mhz = ctypes.c_uint(0)
        self.lib.nvmlDeviceGetClockInfo(
            self.handle, ctypes.c_uint(0), ctypes.byref(sm_mhz)
        )
        self.lib.nvmlDeviceGetClockInfo(
            self.handle, ctypes.c_uint(2), ctypes.byref(mem_mhz)
        )

        # 5. GPU core temperature (0 = NVML_TEMPERATURE_GPU)
        temp_c = ctypes.c_uint(0)
        self.lib.nvmlDeviceGetTemperature(
            self.handle, ctypes.c_uint(0), ctypes.byref(temp_c)
        )

        # 6. Utilization rates (struct { uint gpu; uint memory; })
        class _Util(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        util = _Util()
        self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util))

        # 7. Memory info (struct { ull total; ull free; ull used; })
        class _Mem(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong),
            ]

        mem = _Mem()
        self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(mem))

        return {
            "gpu_energy_mj": int(energy_mj.value),
            "gpu_power_w": round(power_mw.value / 1000.0, 3),
            "throttle_bitmask": hex(int(reasons.value)),
            "throttle_sw_power_cap": bool(reasons.value & 0x4),
            "throttle_thermal": bool(reasons.value & (0x20 | 0x40)),
            "sm_clock_mhz": int(sm_mhz.value),
            "mem_clock_mhz": int(mem_mhz.value),
            "gpu_temp_c": int(temp_c.value),
            "gpu_util_pct": int(util.gpu),
            "mem_ctrl_util_pct": int(util.memory),
            "vram_used_mib": round(mem.used / (1024.0 * 1024.0), 1),
            "vram_free_mib": round(mem.free / (1024.0 * 1024.0), 1),
        }

    def read_pcie(self) -> dict[str, Any]:
        # 0 = NVML_PCIE_UTIL_TX_BYTES (KB/s, GPU->Host D2H), 1 = RX_BYTES (KB/s, Host->GPU H2D)
        tx_kbs = ctypes.c_uint(0)
        rx_kbs = ctypes.c_uint(0)
        self.lib.nvmlDeviceGetPcieThroughput(
            self.handle, ctypes.c_uint(0), ctypes.byref(tx_kbs)
        )
        self.lib.nvmlDeviceGetPcieThroughput(
            self.handle, ctypes.c_uint(1), ctypes.byref(rx_kbs)
        )
        replay = ctypes.c_uint(0)
        self.lib.nvmlDeviceGetPcieReplayCounter(self.handle, ctypes.byref(replay))
        return {
            "pcie_tx_d2h_mbs": round(tx_kbs.value / 1024.0, 3),
            "pcie_rx_h2d_mbs": round(rx_kbs.value / 1024.0, 3),
            "pcie_replay_count": int(replay.value),
        }


def read_rapl_domains() -> dict[str, dict[str, int]]:
    """Read Intel RAPL CPU package & DRAM microjoule counters + max_energy_range_uj."""
    out: dict[str, dict[str, int]] = {}
    base = Path("/sys/class/powercap/intel-rapl")
    if not base.exists():
        return out
    for dom in sorted(base.glob("intel-rapl:*")):
        for candidate in [dom] + sorted(dom.glob("intel-rapl:*:*")):
            e_file = candidate / "energy_uj"
            m_file = candidate / "max_energy_range_uj"
            n_file = candidate / "name"
            if e_file.is_file() and os.access(e_file, os.R_OK):
                with contextlib.suppress(OSError, ValueError):
                    name = (
                        n_file.read_text().strip()
                        if n_file.exists()
                        else candidate.name
                    )
                    key = f"{candidate.name}_{name}"
                    out[key] = {
                        "energy_uj": int(e_file.read_text().strip()),
                        "max_uj": int(m_file.read_text().strip())
                        if m_file.exists()
                        else (1 << 63),
                    }
    return out


def diff_rapl_joules(
    r0: dict[str, dict[str, int]], r1: dict[str, dict[str, int]]
) -> dict[str, float]:
    pkg_j = 0.0
    dram_j = 0.0
    for k, v1 in r1.items():
        if k not in r0:
            continue
        v0 = r0[k]
        delta_uj = (v1["energy_uj"] - v0["energy_uj"]) % v1["max_uj"]
        j = delta_uj / 1e6
        if "dram" in k.lower():
            dram_j += j
        elif "package" in k.lower():
            pkg_j += j
    return {"cpu_pkg_energy_j": round(pkg_j, 3), "dram_energy_j": round(dram_j, 3)}


def read_host_numa_and_vmstat(
    container_name: str = "qwen38-chat-ssd",
) -> dict[str, Any]:
    info: dict[str, Any] = {}
    # 1. /proc/vmstat key counters
    vm_keys = {
        "numa_hit",
        "numa_miss",
        "numa_foreign",
        "numa_pages_migrated",
        "numa_hint_faults",
        "numa_hint_faults_local",
        "thp_fault_alloc",
        "thp_fault_fallback",
        "thp_split_pmd",
        "pgscan_direct",
        "compact_stall",
        "pgmajfault",
        "pswpin",
        "pswpout",
    }
    vm: dict[str, int] = {}
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/vmstat").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in vm_keys:
                vm[parts[0]] = int(parts[1])
    info["vmstat"] = vm

    # 2. Per-node numastat
    nodes: dict[str, dict[str, int]] = {}
    for n_idx in (0, 1):
        p = Path(f"/sys/devices/system/node/node{n_idx}/numastat")
        if p.exists():
            nd: dict[str, int] = {}
            for line in p.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    nd[parts[0]] = int(parts[1])
            nodes[f"node{n_idx}"] = nd
    info["node_numastat"] = nodes

    # 3. /proc/meminfo hugepages & shmem
    meminfo: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        for k in ("MemAvailable:", "Shmem:", "AnonHugePages:", "ShmemHugePages:"):
            if line.startswith(k):
                meminfo[k[:-1]] = int(line.split()[1])  # kB
    info["meminfo_kb"] = meminfo

    # 4. Container cgroup v1 memory.numa_stat
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        cid = (
            subprocess.check_output(
                ["docker", "inspect", "--format", "{{.Id}}", container_name],
                timeout=3.0,
            )
            .decode()
            .strip()
        )
        matches = glob.glob(
            f"/sys/fs/cgroup/memory/docker/{cid}*/memory.numa_stat"
        ) + glob.glob(
            f"/sys/fs/cgroup/memory/system.slice/docker-{cid}*/memory.numa_stat"
        )
        if matches:
            nstat_txt = Path(matches[0]).read_text()
            c_numa: dict[str, Any] = {}
            for line in nstat_txt.splitlines():
                if line.startswith(("total=", "anon=", "file=", "unevictable=")):
                    tokens = line.split()
                    kind = tokens[0].split("=")[0]
                    vals = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in tokens}
                    c_numa[kind] = vals
            if "total" in c_numa:
                n0_gib = c_numa["total"].get("N0", 0) * 4096 / (1024**3)
                n1_gib = c_numa["total"].get("N1", 0) * 4096 / (1024**3)
                tot_gib = n0_gib + n1_gib
                c_numa["summary_gib"] = {
                    "node0_remote_gib": round(n0_gib, 2),
                    "node1_local_gib": round(n1_gib, 2),
                    "remote_fraction_pct": round(100.0 * n0_gib / tot_gib, 2)
                    if tot_gib > 0
                    else 0.0,
                }
            info["container_numa"] = c_numa
    return info


def scrape_vllm_prometheus(
    metrics_url: str = "http://127.0.0.1:6004/metrics",
) -> dict[str, Any]:
    """Parse all vllm:* gauges, counters, and histogram buckets into structured JSON."""
    gauges_counters: dict[str, float] = {}
    hist_buckets: dict[str, dict[str, float]] = {}
    hist_sum_count: dict[str, dict[str, float]] = {}
    try:
        with urllib.request.urlopen(metrics_url, timeout=10.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}

    le_pat = re.compile(
        r'^(vllm:[a-zA-Z0-9_:]+)_bucket\{(.*le="([^"]+)".*)\}\s+([0-9.eE+-]+)$'
    )
    sc_pat = re.compile(
        r"^(vllm:[a-zA-Z0-9_:]+)_(sum|count)(?:\{.*\})?\s+([0-9.eE+-]+)$"
    )

    for line in raw.splitlines():
        if not line or line.startswith("#") or not line.startswith("vllm:"):
            continue
        m_b = le_pat.match(line)
        if m_b:
            h_name, _, le_val, val_s = m_b.groups()
            bmap = hist_buckets.setdefault(h_name, {})
            bmap[le_val] = bmap.get(le_val, 0.0) + float(val_s)
            continue
        m_sc = sc_pat.match(line)
        if m_sc:
            h_name, kind, val_s = m_sc.groups()
            smap = hist_sum_count.setdefault(h_name, {"sum": 0.0, "count": 0.0})
            smap[kind] = smap.get(kind, 0.0) + float(val_s)
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                gauges_counters[parts[0].strip()] = float(parts[1].strip())
            except ValueError:
                pass
    return {
        "gauges_counters": gauges_counters,
        "hist_buckets": hist_buckets,
        "hist_sum_count": hist_sum_count,
    }


def quantile_from_cum_buckets(
    delta_buckets: dict[str, float], q: float
) -> float | None:
    """Estimate quantile q in [0,1] from cumulative Prometheus histogram bucket diffs."""
    finite_pairs: list[tuple[float, float]] = []
    inf_count = 0.0
    for le_str, cum_val in delta_buckets.items():
        if le_str == "+Inf":
            inf_count = cum_val
        else:
            try:
                finite_pairs.append((float(le_str), cum_val))
            except ValueError:
                pass
    finite_pairs.sort(key=lambda x: x[0])
    total = max(inf_count, finite_pairs[-1][1] if finite_pairs else 0.0)
    if total <= 0 or not finite_pairs:
        return None
    target = q * total
    prev_le = 0.0
    prev_c = 0.0
    for le, c in finite_pairs:
        if c >= target:
            if c <= prev_c:
                return round(le, 6)
            frac = (target - prev_c) / (c - prev_c)
            return round(prev_le + frac * (le - prev_le), 6)
        prev_le = le
        prev_c = c
    return round(finite_pairs[-1][0], 6)


def take_snapshot(metrics_url: str) -> dict[str, Any]:
    nvml = NVMLProbe(0)
    return {
        "utc_epoch": time.time(),
        "utc_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nvml_fast": nvml.read_fast(),
        "nvml_pcie": nvml.read_pcie(),
        "rapl": read_rapl_domains(),
        "host_mem": read_host_numa_and_vmstat(),
        "vllm_prom": scrape_vllm_prometheus(metrics_url),
    }


def diff_snapshots(s0: dict[str, Any], s1: dict[str, Any]) -> dict[str, Any]:
    """Compute rigorous physical & engine efficiency metrics between two snapshots s0 and s1."""
    dt = max(1e-6, float(s1["utc_epoch"]) - float(s0["utc_epoch"]))
    gpu_j = max(
        0.0,
        (s1["nvml_fast"]["gpu_energy_mj"] - s0["nvml_fast"]["gpu_energy_mj"]) / 1000.0,
    )
    rapl_j = diff_rapl_joules(s0.get("rapl", {}), s1.get("rapl", {}))
    sys_j = gpu_j + rapl_j["cpu_pkg_energy_j"] + rapl_j["dram_energy_j"]

    gc0 = s0.get("vllm_prom", {}).get("gauges_counters", {})
    gc1 = s1.get("vllm_prom", {}).get("gauges_counters", {})

    def sum_sub(d: dict[str, float], pat: str) -> float:
        return sum(v for k, v in d.items() if pat in k)

    in_tok = max(
        0.0, sum_sub(gc1, "prompt_tokens_total") - sum_sub(gc0, "prompt_tokens_total")
    )
    out_tok = max(
        0.0,
        sum_sub(gc1, "generation_tokens_total")
        - sum_sub(gc0, "generation_tokens_total"),
    )
    preempt = max(
        0.0,
        sum_sub(gc1, "num_preemptions_total") - sum_sub(gc0, "num_preemptions_total"),
    )
    kv_store_b = max(
        0.0,
        sum_sub(gc1, "kv_offload_store_bytes_total")
        - sum_sub(gc0, "kv_offload_store_bytes_total"),
    )
    kv_store_t = max(
        0.0,
        sum_sub(gc1, "kv_offload_store_time_total")
        - sum_sub(gc0, "kv_offload_store_time_total"),
    )
    kv_load_b = max(
        0.0,
        sum_sub(gc1, "kv_offload_load_bytes_total")
        - sum_sub(gc0, "kv_offload_load_bytes_total"),
    )

    req_stop = max(
        0.0,
        sum(
            v
            for k, v in gc1.items()
            if "request_success_total" in k and 'finished_reason="stop"' in k
        )
        - sum(
            v
            for k, v in gc0.items()
            if "request_success_total" in k and 'finished_reason="stop"' in k
        ),
    )
    req_len = max(
        0.0,
        sum(
            v
            for k, v in gc1.items()
            if "request_success_total" in k and 'finished_reason="length"' in k
        )
        - sum(
            v
            for k, v in gc0.items()
            if "request_success_total" in k and 'finished_reason="length"' in k
        ),
    )
    req_tot = req_stop + req_len

    # Speculative decoding counters (present when MTP-3 is active)
    drafts = max(
        0.0,
        sum_sub(gc1, "spec_decode_num_drafts") - sum_sub(gc0, "spec_decode_num_drafts"),
    )
    draft_tok = max(
        0.0,
        sum_sub(gc1, "spec_decode_num_draft_tokens")
        - sum_sub(gc0, "spec_decode_num_draft_tokens"),
    )
    acc_tok = max(
        0.0,
        sum_sub(gc1, "spec_decode_num_accepted_tokens_total")
        - sum_sub(gc0, "spec_decode_num_accepted_tokens_total"),
    )
    pos_rates: dict[str, float] = {}
    if drafts > 0:
        for pos in ("0", "1", "2"):
            pv = sum(
                v
                for k, v in gc1.items()
                if "accepted_tokens_per_pos" in k and f'pos="{pos}"' in k
            ) - sum(
                v
                for k, v in gc0.items()
                if "accepted_tokens_per_pos" in k and f'pos="{pos}"' in k
            )
            pos_rates[f"p{pos}_pct"] = round(100.0 * max(0.0, pv) / drafts, 2)

    # Histogram quantiles (t1 - t0 bucket diffs)
    hb0 = s0.get("vllm_prom", {}).get("hist_buckets", {})
    hb1 = s1.get("vllm_prom", {}).get("hist_buckets", {})
    hsc0 = s0.get("vllm_prom", {}).get("hist_sum_count", {})
    hsc1 = s1.get("vllm_prom", {}).get("hist_sum_count", {})

    hist_summary: dict[str, Any] = {}
    for h_key in (
        "vllm:time_to_first_token_seconds",
        "vllm:request_time_per_output_token_seconds",
        "vllm:inter_token_latency_seconds",
        "vllm:request_queue_time_seconds",
        "vllm:request_prefill_time_seconds",
        "vllm:request_decode_time_seconds",
        "vllm:e2e_request_latency_seconds",
        "vllm:iteration_tokens_total",
    ):
        if h_key in hb1:
            b0 = hb0.get(h_key, {})
            b1 = hb1[h_key]
            db = {le: max(0.0, val - b0.get(le, 0.0)) for le, val in b1.items()}
            d_sum = hsc1.get(h_key, {}).get("sum", 0.0) - hsc0.get(h_key, {}).get(
                "sum", 0.0
            )
            d_cnt = hsc1.get(h_key, {}).get("count", 0.0) - hsc0.get(h_key, {}).get(
                "count", 0.0
            )
            if d_cnt > 0:
                short_name = h_key.replace("vllm:", "")
                hist_summary[short_name] = {
                    "count": round(d_cnt),
                    "mean": round(d_sum / d_cnt, 6),
                    "p50": quantile_from_cum_buckets(db, 0.50),
                    "p95": quantile_from_cum_buckets(db, 0.95),
                    "p99": quantile_from_cum_buckets(db, 0.99),
                }

    # Sparse MoE Effective MBU estimate on A100 80GB PCIe (1,935 GB/s peak HBM2e):
    # Qwen3.8-Flash-Next main weights in HBM2e:
    #   - 48 layers x 512 routed experts (~62.0 GiB W4A16 total => ~0.121 GiB per expert slice across 48 layers,
    #     10 routed experts activated per token => K/E = 10/512)
    #   - Dense + shared_expert + lm_head + embed + attention/GDN weights read every step:
    #     ~6.97 GiB on Intel lossless (BF16 attn), ~4.54 GiB on Attn8 + ~1.39 GiB W4A16 MTP head when MTP-3 active.
    iter_mean = hist_summary.get("iteration_tokens_total", {}).get("mean") or 1.0
    b_eff = max(1.0, float(iter_mean))
    uniq_expert_frac = 1.0 - math.pow(1.0 - 10.0 / 512.0, b_eff)
    routed_read_gib = 62.0 * uniq_expert_frac
    dense_read_gib = (4.54 + 1.39) if drafts > 0 else 6.97
    bytes_per_step_gb = (routed_read_gib + dense_read_gib) * (1024.0**3) / 1e9
    itl_mean_s = hist_summary.get("inter_token_latency_seconds", {}).get("mean")
    est_mbu_pct = (
        round(100.0 * (bytes_per_step_gb / itl_mean_s) / A100_PCIE_PEAK_BW_GBS, 2)
        if itl_mean_s and itl_mean_s > 0
        else None
    )

    # VMStat deltas
    vm0 = s0.get("host_mem", {}).get("vmstat", {})
    vm1 = s1.get("host_mem", {}).get("vmstat", {})
    vm_delta = {k: vm1[k] - vm0.get(k, 0) for k in vm1}

    return {
        "window_s": round(dt, 2),
        "tokens": {
            "prompt_tokens": round(in_tok),
            "output_tokens": round(out_tok),
            "output_tok_per_s": round(out_tok / dt, 2),
            "completed_requests": round(req_tot),
            "truncated_length_requests": round(req_len),
            "request_truncation_pct": round(100.0 * req_len / req_tot, 2)
            if req_tot > 0
            else 0.0,
            "preemptions": round(preempt),
        },
        "energy_and_power": {
            "gpu_energy_j": round(gpu_j, 2),
            "cpu_pkg_energy_j": rapl_j["cpu_pkg_energy_j"],
            "dram_energy_j": rapl_j["dram_energy_j"],
            "system_total_energy_j": round(sys_j, 2),
            "avg_gpu_power_w": round(gpu_j / dt, 2),
            "avg_system_power_w": round(sys_j / dt, 2),
            "gpu_j_per_out_tok": round(gpu_j / out_tok, 4) if out_tok > 0 else None,
            "sys_j_per_out_tok": round(sys_j / out_tok, 4) if out_tok > 0 else None,
            "gpu_wh_per_1m_out_tok": round((gpu_j * 1e6) / (3600.0 * out_tok), 2)
            if out_tok > 0
            else None,
            "sys_wh_per_1m_out_tok": round((sys_j * 1e6) / (3600.0 * out_tok), 2)
            if out_tok > 0
            else None,
            "out_tok_per_gpu_joule": round(out_tok / gpu_j, 4) if gpu_j > 0 else None,
        },
        "roofline_and_bus": {
            "a100_pcie_peak_hbm_gbs": A100_PCIE_PEAK_BW_GBS,
            "mean_batch_tokens_per_step": round(b_eff, 2),
            "expected_unique_expert_fraction_pct": round(100.0 * uniq_expert_frac, 2),
            "estimated_decode_mbu_pct": est_mbu_pct,
            "kv_offload_d2h_gb": round(kv_store_b / 1e9, 3),
            "kv_offload_d2h_bw_gbs": round((kv_store_b / 1e9) / kv_store_t, 2)
            if kv_store_t > 0
            else None,
            "kv_offload_h2d_gb": round(kv_load_b / 1e9, 3),
        },
        "speculative_decoding": {
            "active": drafts > 0,
            "draft_steps": round(drafts),
            "draft_tokens": round(draft_tok),
            "accepted_tokens": round(acc_tok),
            "acceptance_pct": round(100.0 * acc_tok / draft_tok, 2)
            if draft_tok > 0
            else None,
            "mean_tokens_per_step_tau": round(1.0 + acc_tok / drafts, 3)
            if drafts > 0
            else None,
            "per_position": pos_rates,
        },
        "vllm_histograms": hist_summary,
        "numa_and_thp": {
            "container_numa_end": s1.get("host_mem", {})
            .get("container_numa", {})
            .get("summary_gib"),
            "vmstat_delta": vm_delta,
        },
    }


def run_daemon(
    out_dir: Path, metrics_url: str, fast_interval_s: float = 1.0, med_every: int = 5
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nvml = NVMLProbe(0)
    fast_tsv = out_dir / "fast_1hz_energy_clocks.tsv"
    med_jsonl = out_dir / "medium_5s_bus_vllm_numa.jsonl"

    if not fast_tsv.exists():
        fast_tsv.write_text(
            "utc_epoch\tgpu_energy_mj\tgpu_power_w\tthrottle_hex\tsm_mhz\tmem_mhz\tgpu_temp_c\t"
            "gpu_util_pct\tmem_util_pct\tvram_used_mib\trapl_pkg_uj\trapl_dram_uj\n",
            encoding="utf-8",
        )

    step = 0
    pcie_tx_bytes_int = 0.0
    pcie_rx_bytes_int = 0.0
    last_med_t = time.time()

    while True:
        t0 = time.time()
        fast = nvml.read_fast()
        rapl = read_rapl_domains()
        pkg_uj = sum(v["energy_uj"] for k, v in rapl.items() if "package" in k.lower())
        dram_uj = sum(v["energy_uj"] for k, v in rapl.items() if "dram" in k.lower())

        with fast_tsv.open("a", encoding="utf-8") as f:
            f.write(
                f"{t0:.3f}\t{fast['gpu_energy_mj']}\t{fast['gpu_power_w']}\t{fast['throttle_bitmask']}\t"
                f"{fast['sm_clock_mhz']}\t{fast['mem_clock_mhz']}\t{fast['gpu_temp_c']}\t"
                f"{fast['gpu_util_pct']}\t{fast['mem_ctrl_util_pct']}\t{fast['vram_used_mib']}\t"
                f"{pkg_uj}\t{dram_uj}\n"
            )

        if step % med_every == 0:
            now_t = time.time()
            dt_med = max(0.0, now_t - last_med_t) if step > 0 else 0.0
            last_med_t = now_t
            pcie = nvml.read_pcie()
            pcie_tx_bytes_int += pcie["pcie_tx_d2h_mbs"] * 1048576.0 * dt_med
            pcie_rx_bytes_int += pcie["pcie_rx_h2d_mbs"] * 1048576.0 * dt_med
            prom = scrape_vllm_prometheus(metrics_url)
            gc = prom.get("gauges_counters", {})
            kv_perc = next(
                (v for k, v in gc.items() if "kv_cache_usage_perc" in k), 0.0
            )
            running = next(
                (v for k, v in gc.items() if "num_requests_running" in k), 0.0
            )
            waiting = next(
                (v for k, v in gc.items() if "num_requests_waiting{" in k), 0.0
            )
            hmem = read_host_numa_and_vmstat()
            rec = {
                "utc_epoch": round(now_t, 3),
                "pcie": pcie,
                "pcie_integrated_d2h_gib": round(pcie_tx_bytes_int / (1024**3), 4),
                "pcie_integrated_h2d_gib": round(pcie_rx_bytes_int / (1024**3), 4),
                "kv_cache_usage_perc": round(kv_perc, 5),
                "num_requests_running": running,
                "num_requests_waiting": waiting,
                "container_numa": hmem.get("container_numa", {}).get("summary_gib"),
                "vmstat": hmem.get("vmstat"),
            }
            with med_jsonl.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, separators=(",", ":")) + "\n")

        step += 1
        elapsed = time.time() - t0
        time.sleep(max(0.05, fast_interval_s - elapsed))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_snap = sub.add_parser("snapshot")
    p_snap.add_argument("--out", type=Path, required=True)
    p_snap.add_argument(
        "--metrics-url", type=str, default="http://127.0.0.1:6004/metrics"
    )

    p_diff = sub.add_parser("diff")
    p_diff.add_argument("--s0", type=Path, required=True)
    p_diff.add_argument("--s1", type=Path, required=True)
    p_diff.add_argument("--out", type=Path, required=True)

    p_daem = sub.add_parser("daemon")
    p_daem.add_argument("--out-dir", type=Path, required=True)
    p_daem.add_argument(
        "--metrics-url", type=str, default="http://127.0.0.1:6004/metrics"
    )

    args = parser.parse_args()
    if args.cmd == "snapshot":
        snap = take_snapshot(args.metrics_url)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "utc_iso": snap["utc_iso"],
                    "nvml_fast": snap["nvml_fast"],
                    "nvml_pcie": snap["nvml_pcie"],
                    "rapl_domains": list(snap["rapl"].keys()),
                    "container_numa": snap["host_mem"]
                    .get("container_numa", {})
                    .get("summary_gib"),
                },
                indent=2,
            )
        )
    elif args.cmd == "diff":
        s0 = json.loads(args.s0.read_text(encoding="utf-8"))
        s1 = json.loads(args.s1.read_text(encoding="utf-8"))
        res = diff_snapshots(s0, s1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
    elif args.cmd == "daemon":
        run_daemon(args.out_dir, args.metrics_url)


if __name__ == "__main__":
    main()
