from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

# Measured from `/sys/class/powercap/intel-rapl/*/max_energy_range_uj` on dual-socket Xeon:
# each package counter wraps at 262.143 kJ (~18 min under load) and each DRAM counter wraps at
# 65.713 kJ. Two-endpoint subtraction (`s1 - s0`) silently undercounts stages longer than ~18 min.
# Because `fast_1hz_energy_clocks.tsv` records the two-socket sum every 1 s (< 0.6 kJ/s << 65.7 kJ),
# each socket wraps at most once per 1 s step, producing a negative jump of ~1x or ~2x single-socket max.
INTEL_XEON_PKG_SINGLE_MAX_UJ = 262_143_328_850
INTEL_XEON_DRAM_SINGLE_MAX_UJ = 65_712_999_613


def unwrap_summed_rapl_series_uj(
    samples_uj: Iterable[int],
    single_socket_max_uj: int,
    max_sockets: int = 2,
) -> tuple[int, int]:
    it = iter(samples_uj)
    try:
        prev = int(next(it))
    except StopIteration:
        return 0, 0

    total_uj = 0
    wrap_events = 0
    for raw in it:
        curr = int(raw)
        delta = curr - prev
        if delta < 0:
            wraps = min(
                max_sockets,
                max(1, round((-delta) / float(single_socket_max_uj))),
            )
            delta += wraps * single_socket_max_uj
            wrap_events += wraps
        if delta > 0:
            total_uj += delta
        prev = curr
    return total_uj, wrap_events


def integrate_1hz_tsv_window(
    tsv_path: Path,
    t0_epoch: float,
    t1_epoch: float,
    *,
    pkg_single_max_uj: int = INTEL_XEON_PKG_SINGLE_MAX_UJ,
    dram_single_max_uj: int = INTEL_XEON_DRAM_SINGLE_MAX_UJ,
) -> dict[str, float | int]:
    epochs: list[float] = []
    gpu_mj: list[int] = []
    pkg_uj: list[int] = []
    dram_uj: list[int] = []

    with tsv_path.open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx_t = header.index("utc_epoch")
        idx_gpu = header.index("gpu_energy_mj")
        idx_pkg = header.index("rapl_pkg_uj")
        idx_dram = header.index("rapl_dram_uj")

        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            ts = float(parts[idx_t])
            if ts < t0_epoch:
                continue
            if ts > t1_epoch:
                break
            epochs.append(ts)
            gpu_mj.append(int(parts[idx_gpu]))
            pkg_uj.append(int(parts[idx_pkg]))
            dram_uj.append(int(parts[idx_dram]))

    if len(epochs) < 2:
        return {
            "sample_count": len(epochs),
            "window_s": 0.0,
            "gpu_energy_j": 0.0,
            "cpu_pkg_energy_j": 0.0,
            "dram_energy_j": 0.0,
            "system_total_energy_j": 0.0,
            "pkg_wrap_events": 0,
            "dram_wrap_events": 0,
        }

    tot_pkg_uj, pkg_wraps = unwrap_summed_rapl_series_uj(pkg_uj, pkg_single_max_uj)
    tot_dram_uj, dram_wraps = unwrap_summed_rapl_series_uj(dram_uj, dram_single_max_uj)
    gpu_j = max(0, gpu_mj[-1] - gpu_mj[0]) / 1000.0
    pkg_j = tot_pkg_uj / 1_000_000.0
    dram_j = tot_dram_uj / 1_000_000.0
    return {
        "sample_count": len(epochs),
        "window_s": round(epochs[-1] - epochs[0], 3),
        "gpu_energy_j": round(gpu_j, 3),
        "cpu_pkg_energy_j": round(pkg_j, 3),
        "dram_energy_j": round(dram_j, 3),
        "system_total_energy_j": round(gpu_j + pkg_j + dram_j, 3),
        "pkg_wrap_events": pkg_wraps,
        "dram_wrap_events": dram_wraps,
    }
