#!/usr/bin/env python3
"""Activation-Aware GPTQ W8A16 Quantizer with BF16-Aligned Scales & Within-Group Act-Order.

Designed for `Qwen3.8-Flash-Next` (`vLLM v0.35.0` `INCLinearMethod` -> `GPTQMarlin` `uint8b128`):
1. Exact inverse-Hessian upper-Cholesky GPTQ compensation: U = chol_upper((H + lambda*I)^{-1}).
2. Exact `torch.bfloat16`-snapped group scale search (`group_size=128`, symmetric `[-128, 127]`)
   weighted by input channel activation energy `diag(H)` BEFORE error propagation, eliminating
   vLLM's `float16 -> bfloat16` load-time secondary scale rounding.
3. Within-group static activation ordering (`desc_act=False` compatible!): sorts the 128 columns
   inside each 128-channel group by descending `diag(H)` so 20x-100x outlier channels are
   quantized first and compensated by quieter channels, then restores original column order
   before packing (zero `g_idx` overhead, 100% compatible with vLLM Marlin W8A16).
4. Bit-exact `auto_round:auto_gptq` W8A16 packer (`qweight [K/4, N] int32`,
   `scales [K/128, N] bfloat16`, `qzeros [K/128, N/4] int32 = 0x7f7f7f7f`) with mandatory
   zero-discrepancy round-trip unpack verification.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch

GROUP_SIZE = 128
QMIN = -128
QMAX = 127
QZERO_PACKED_SYM8 = 0x7F7F7F7F


def build_within_group_act_perm(
    h_diag: torch.Tensor, group_size: int = GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute columns ONLY within each `group_size` slice by descending `h_diag`.

    Preserves 100% of static group membership (`desc_act=False`), requiring no runtime `g_idx`.
    """
    k = h_diag.numel()
    if k % group_size != 0:
        raise ValueError(
            f"in_features K={k} is not divisible by group_size={group_size}"
        )
    num_groups = k // group_size
    grouped = h_diag.view(num_groups, group_size)
    local_order = torch.argsort(grouped, dim=1, descending=True)
    offsets = (
        torch.arange(num_groups, device=h_diag.device, dtype=torch.long).unsqueeze(1)
        * group_size
    )
    perm = (offsets + local_order).reshape(-1)
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def compute_upper_inv_cholesky(
    gram_f32: torch.Tensor, damp_percent: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute U = chol_upper((H + lambda*I)^{-1}) in float64 -> float32, plus dead-column mask."""
    h = 0.5 * (gram_f32.to(torch.float64) + gram_f32.to(torch.float64).T)
    diag = torch.diagonal(h)
    dead = diag <= 0.0
    if dead.any():
        h[dead, :] = 0.0
        h[:, dead] = 0.0
        h[dead, dead] = 1.0

    pos_diag = torch.diagonal(h)
    mean_diag = float(pos_diag.mean().item())
    if not (mean_diag > 0.0):
        mean_diag = 1.0

    k = h.shape[0]
    eye = torch.eye(k, dtype=torch.float64, device=h.device)
    used_damp = damp_percent
    for mult in (1.0, 3.0, 10.0, 30.0):
        used_damp = damp_percent * mult
        lam = used_damp * mean_diag
        l_low, info = torch.linalg.cholesky_ex(h + lam * eye)
        if int(info.item()) == 0:
            h_inv = torch.cholesky_inverse(l_low)
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_up, info_inv = torch.linalg.cholesky_ex(h_inv, upper=True)
            if int(info_inv.item()) == 0:
                return u_up.to(torch.float32), dead, used_damp
    raise RuntimeError("Cholesky factorization failed even at 30x damping")


def find_bf16_aligned_group_scale(
    w_group: torch.Tensor,
    h_diag_group: torch.Tensor,
    n_grid: int = 25,
    min_shrink: float = 0.88,
) -> torch.Tensor:
    """Search optimal per-row BF16-snapped symmetric scale minimizing activation-weighted MSE.

    `w_group`: `[N, G]` float32
    `h_diag_group`: `[G]` float32 (>= 0)
    Returns `best_scale_bf16`: `[N]` torch.bfloat16.
    """
    n_rows = w_group.shape[0]
    amax = w_group.abs().amax(dim=1).clamp(min=1e-8)  # [N]
    base_scale = amax / float(QMAX)
    chan_w = (h_diag_group / h_diag_group.mean().clamp(min=1e-12)).unsqueeze(
        0
    )  # [1, G]

    best_err = torch.full(
        (n_rows,), float("inf"), dtype=torch.float32, device=w_group.device
    )
    best_sb = base_scale.to(torch.bfloat16)

    for step in range(n_grid):
        alpha = 1.0 - (1.0 - min_shrink) * (step / max(1, n_grid - 1))
        cand_sb = (base_scale * alpha).clamp(min=1e-8).to(torch.bfloat16)
        s32 = cand_sb.to(torch.float32).unsqueeze(1).clamp(min=1e-12)
        q = torch.clamp(torch.round(w_group / s32), QMIN, QMAX)
        w_hat = q * s32
        err = ((w_group - w_hat).square() * chan_w).sum(dim=1)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_sb = torch.where(improved, cand_sb, best_sb)

    return best_sb


@torch.no_grad()
def gptq_quantize_w8_bf16scale(
    weight_bf16: torch.Tensor,
    gram_f32: torch.Tensor,
    group_size: int = GROUP_SIZE,
    block_size: int = 128,
    damp_percent: float = 0.01,
    within_group_act_order: bool = True,
) -> dict[str, Any]:
    """Quantize `[N, K]` BF16 weight matrix using GPTQ + BF16-aligned scales.

    Returns dict with `q_int` (`[N, K]` int32 in `[-128, 127]`),
    `scales_bf16` (`[N, K // group_size]` bfloat16), `w_hat_f32` (`[N, K]` float32),
    and diagnostic error metrics.
    """
    n_rows, k_cols = weight_bf16.shape
    if k_cols % group_size != 0 or n_rows % 4 != 0:
        raise ValueError(
            f"Unsupported shape [{n_rows}, {k_cols}] for group_size={group_size}"
        )

    w_orig = weight_bf16.to(torch.float32).clone()
    g_orig = 0.5 * (gram_f32.to(torch.float32) + gram_f32.to(torch.float32).T)
    h_diag_orig = torch.diagonal(g_orig).clamp(min=0.0)

    if within_group_act_order:
        perm, inv_perm = build_within_group_act_perm(h_diag_orig, group_size=group_size)
        w_work = w_orig[:, perm].clone()
        g_work = g_orig[perm][:, perm].clone()
    else:
        perm = torch.arange(k_cols, device=w_orig.device)
        inv_perm = perm
        w_work = w_orig.clone()
        g_work = g_orig.clone()

    u_inv, dead, used_damp = compute_upper_inv_cholesky(
        g_work, damp_percent=damp_percent
    )
    if dead.any():
        w_work[:, dead] = 0.0
    h_diag_work = torch.diagonal(g_work).clamp(min=1e-12)

    num_groups = k_cols // group_size
    scales_bf16 = torch.empty(
        (n_rows, num_groups), dtype=torch.bfloat16, device=w_orig.device
    )
    q_work = torch.empty((n_rows, k_cols), dtype=torch.int32, device=w_orig.device)
    w_hat_work = torch.empty_like(w_work)

    for i1 in range(0, k_cols, block_size):
        i2 = min(i1 + block_size, k_cols)
        cnt = i2 - i1
        w_blk = w_work[:, i1:i2].clone()
        q_blk = torch.empty((n_rows, cnt), dtype=torch.int32, device=w_orig.device)
        what_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        u_blk = u_inv[i1:i2, i1:i2]

        cur_s32: torch.Tensor | None = None
        for i in range(cnt):
            col_idx = i1 + i
            if col_idx % group_size == 0:
                g_idx = col_idx // group_size
                g_end = i + group_size
                # Note: block_size is a multiple of group_size (128)
                sb = find_bf16_aligned_group_scale(
                    w_blk[:, i:g_end], h_diag_work[col_idx : col_idx + group_size]
                )
                scales_bf16[:, g_idx] = sb
                cur_s32 = sb.to(torch.float32).clamp(min=1e-12)

            assert cur_s32 is not None
            w_col = w_blk[:, i]
            d_ii = u_blk[i, i].clamp(min=1e-12)
            q_col = torch.clamp(torch.round(w_col / cur_s32), QMIN, QMAX)
            what_col = q_col * cur_s32
            err_col = (w_col - what_col) / d_ii

            q_blk[:, i] = q_col.to(torch.int32)
            what_blk[:, i] = what_col
            err_blk[:, i] = err_col
            if i + 1 < cnt:
                w_blk[:, i + 1 :] -= err_col.unsqueeze(1) * u_blk[i, i + 1 :].unsqueeze(
                    0
                )

        q_work[:, i1:i2] = q_blk
        w_hat_work[:, i1:i2] = what_blk
        if i2 < k_cols:
            w_work[:, i2:] -= err_blk @ u_inv[i1:i2, i2:]

    # Restore original column order (group scales are invariant because permutation stayed within each group!)
    q_final = q_work[:, inv_perm].contiguous()
    w_hat_final = w_hat_work[:, inv_perm].contiguous()

    # Exact activation-weighted relative output error: tr(DeltaW * G * DeltaW^T) / tr(W * G * W^T)
    dw = w_orig - w_hat_final
    num_out_mse = float(((dw @ g_orig) * dw).sum().item())
    den_out_mse = max(1e-12, float(((w_orig @ g_orig) * w_orig).sum().item()))
    rel_out_mse = num_out_mse / den_out_mse
    weight_snr_db = (
        10.0
        * torch.log10(w_orig.square().sum() / dw.square().sum().clamp(min=1e-12)).item()
    )
    out_snr_db = -10.0 * torch.log10(torch.tensor(max(1e-12, rel_out_mse))).item()

    return {
        "q_int": q_final,
        "scales_bf16": scales_bf16,
        "w_hat_f32": w_hat_final,
        "metrics": {
            "rel_output_mse": rel_out_mse,
            "output_snr_db": round(out_snr_db, 3),
            "weight_snr_db": round(weight_snr_db, 3),
            "used_damp": used_damp,
            "within_group_act_order": within_group_act_order,
        },
    }


def pack_autogptq_w8_sym(
    q_int: torch.Tensor, scales_bf16: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Pack `[N, K]` signed int32 `[-128, 127]` + `[N, K/128]` BF16 scales into vLLM AutoGPTQ W8 format."""
    n_rows, k_cols = q_int.shape
    num_groups = scales_bf16.shape[1]
    if k_cols % 4 != 0 or n_rows % 4 != 0 or k_cols // GROUP_SIZE != num_groups:
        raise ValueError(
            f"Invalid shapes q_int={q_int.shape}, scales={scales_bf16.shape}"
        )

    u8_kn = (q_int.to(torch.int32) + 128).T.contiguous()  # [K, N] in [0, 255]
    if int(u8_kn.min().item()) < 0 or int(u8_kn.max().item()) > 255:
        raise ValueError("Integer code out of [0, 255] unsigned range")

    qweight = (
        (
            (u8_kn[0::4, :] & 0xFF)
            | ((u8_kn[1::4, :] & 0xFF) << 8)
            | ((u8_kn[2::4, :] & 0xFF) << 16)
            | ((u8_kn[3::4, :] & 0xFF) << 24)
        )
        .to(torch.int32)
        .contiguous()
    )  # [K // 4, N]

    scales_out = scales_bf16.T.contiguous()  # [K // 128, N], torch.bfloat16
    qzeros = torch.full(
        (num_groups, n_rows // 4),
        QZERO_PACKED_SYM8,
        dtype=torch.int32,
        device=q_int.device,
    )
    return {
        "qweight": qweight,
        "scales": scales_out,
        "qzeros": qzeros,
    }


def unpack_and_verify_autogptq_w8_sym(
    packed: dict[str, torch.Tensor],
    expected_q_int: torch.Tensor,
    expected_w_hat_f32: torch.Tensor,
) -> None:
    """Bit-exact round-trip verification of `qweight`, `scales`, and `qzeros`."""
    qw = packed["qweight"]
    sc = packed["scales"]
    qz = packed["qzeros"]
    if sc.dtype != torch.bfloat16:
        raise AssertionError(f"Expected scales dtype bfloat16, got {sc.dtype}")
    if not bool((qz == QZERO_PACKED_SYM8).all().item()):
        raise AssertionError("qzeros does not match 0x7f7f7f7f symmetric W8 encoding")

    u8 = torch.empty(
        (qw.shape[0] * 4, qw.shape[1]), dtype=torch.int32, device=qw.device
    )
    for b in range(4):
        u8[b::4, :] = (qw >> (8 * b)) & 0xFF
    q_rec = (u8 - 128).T.contiguous()
    if not torch.equal(q_rec, expected_q_int):
        raise AssertionError(
            "Unpacked integer matrix does not match expected_q_int bit-for-bit!"
        )

    w_rec = (
        (u8.to(torch.float32) - 128.0)
        * sc.to(torch.float32).repeat_interleave(GROUP_SIZE, dim=0)
    ).T.contiguous()
    max_diff = float((w_rec - expected_w_hat_f32).abs().max().item())
    if max_diff != 0.0:
        raise AssertionError(
            f"Unpacked BF16-scaled weight differs from GPTQ w_hat by {max_diff} (expected 0.0)!"
        )


def run_synthetic_self_test() -> None:
    """Unit test + negative control comparing Data-Free FP16-->BF16 MSE vs GPTQ BF16-Aligned on 50x outlier activations."""
    torch.manual_seed(42)
    n_rows, k_cols = 256, 512
    w_bf16 = (torch.randn(n_rows, k_cols) * 0.04).to(torch.bfloat16)

    # Construct correlated activations with 2% 50x outlier channels (mimicking RoPE + cross-modal vision channels)
    n_cal, n_dev = 2048, 1024
    latent_cal = torch.randn(n_cal, 64)
    mix = torch.randn(64, k_cols) * 0.3
    x_cal = latent_cal @ mix + torch.randn(n_cal, k_cols) * 0.2
    x_dev = (torch.randn(n_dev, 64) @ mix) + torch.randn(n_dev, k_cols) * 0.2

    outlier_cols = torch.tensor([7, 73, 131, 260, 389, 412])
    x_cal[:, outlier_cols] *= 50.0
    x_dev[:, outlier_cols] *= 50.0

    gram_cal = (x_cal.T @ x_cal) / float(n_cal)
    y_dev_ref = x_dev @ w_bf16.float().T

    # 1. Negative Control: Data-free weight-space MSE with FP16->BF16 scale secondary rounding (Prototype v1)
    w32 = w_bf16.float()
    w_v1 = torch.empty_like(w32)
    for g in range(0, k_cols, GROUP_SIZE):
        wg = w32[:, g : g + GROUP_SIZE]
        s_fp16 = (wg.abs().amax(dim=1) / 127.0).to(torch.float16)
        q_v1 = torch.clamp(torch.round(wg / s_fp16.float().unsqueeze(1)), QMIN, QMAX)
        # Runtime vLLM casts FP16 scale to BF16!
        s_runtime_bf16 = s_fp16.to(torch.bfloat16).float().unsqueeze(1)
        w_v1[:, g : g + GROUP_SIZE] = q_v1 * s_runtime_bf16
    y_dev_v1 = x_dev @ w_v1.T
    v1_out_snr = (
        10.0
        * torch.log10(
            y_dev_ref.square().sum() / (y_dev_ref - y_dev_v1).square().sum()
        ).item()
    )

    # 2. Natural-order GPTQ + BF16-aligned scale
    res_nat = gptq_quantize_w8_bf16scale(w_bf16, gram_cal, within_group_act_order=False)
    y_dev_nat = x_dev @ res_nat["w_hat_f32"].T
    nat_out_snr = (
        10.0
        * torch.log10(
            y_dev_ref.square().sum() / (y_dev_ref - y_dev_nat).square().sum()
        ).item()
    )

    # 3. Within-group static activation-order GPTQ + BF16-aligned scale
    res_act = gptq_quantize_w8_bf16scale(w_bf16, gram_cal, within_group_act_order=True)
    packed = pack_autogptq_w8_sym(res_act["q_int"], res_act["scales_bf16"])
    unpack_and_verify_autogptq_w8_sym(packed, res_act["q_int"], res_act["w_hat_f32"])
    y_dev_act = x_dev @ res_act["w_hat_f32"].T
    act_out_snr = (
        10.0
        * torch.log10(
            y_dev_ref.square().sum() / (y_dev_ref - y_dev_act).square().sum()
        ).item()
    )

    summary = {
        "v1_datafree_fp16tobf16_heldout_snr_db": round(v1_out_snr, 3),
        "v2_gptq_natural_bf16scale_heldout_snr_db": round(nat_out_snr, 3),
        "v2_gptq_withingroup_actorder_bf16scale_heldout_snr_db": round(act_out_snr, 3),
        "snr_gain_db_over_v1": round(act_out_snr - v1_out_snr, 3),
        "roundtrip_bit_exact": True,
    }
    print(json.dumps(summary, indent=2))
    if not (act_out_snr > v1_out_snr + 5.0):
        raise AssertionError(
            f"Expected >= +5 dB held-out output SNR gain over data-free v1, got {summary}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_synthetic_self_test()


if __name__ == "__main__":
    main()
