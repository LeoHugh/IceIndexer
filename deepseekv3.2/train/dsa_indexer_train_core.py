"""DSA indexer warm-up 训练核心（MHA dense 主干 + chunked prefill + TP 头切分 + 半卸载 + 全 Triton 融合 FlashKL）。

架构要点：
  1. TP 头切分 + 半卸载（offload=1）：
     - 分片参数（每卡 H_local = 64 // tp 头）：wq_b、weights_proj、c_q（单卡 ~2.55M）
     - 共享参数（各卡一致）：wk、k_norm、c_k（仅 ~0.92M）
     - 61 层纯权重（~0.62GB）常驻 GPU，grad_acc 与 Adam 状态（~1.86GB）留在 CPU。
  2. 全 Triton 融合 Kernel（全量计算、零 A_tiles 缓存、零 FP32 中间大矩阵）：
     - _triton_quant_fp8_192_kernel + _triton_teacher_p_fp8_kernel：Nope/RoPE 分段 FP8 量化 + 连续布局 FP8 Tensor Core 计算主干 P_loc；
     - _triton_indexer_fwd_kernel：K 单次加载复用 8 头，SRAM 融合 ReLU + 权重加权，直接输出 bf16 I_loc；
     - _triton_fused_kl_grad_kernel：单 Kernel 融合 log_softmax + CE/KL + G_full(bf16)，原地覆写 IP[0]；
     - _triton_indexer_bwd_dq_dw_split_kernel：64×64 Tile + Split-S=4 无原子分块归约计算 dQ/dW，并打包写出 1-bit pos_mask；
     - _triton_indexer_bwd_dk_kernel：直接解包 1-bit pos_mask 计算 dK（零 q·k^T 重算、零 K 读取）。
  3. 双缓冲异步 bf16 all_reduce + Pinned BF16 K / FP32 dK 复用缓冲 + 全局 Pinned dK 回传中转缓冲。
"""

from __future__ import annotations

import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except Exception:
    _TRITON_OK = False

_CFG = None
_STASH = {}  # layer_id -> (x, q_lora, positions)
_LSE_STASH = {}  # layer_id -> FA3 softmax_lse [Hl, Tq] fp32
_TRAINERS = {}  # layer_id -> LayerTrainer
_WARNED = set()
_CKPT_INDEX = {}
_CHECKED = {}  # layer_id -> 已做自检的次数
_COS_SIN = {}
_DK_STAGE = None  # 全局复用的 CPU pinned dK 中转缓冲（各层串行执行，避免 pageable 临时分配）
_FP8_CAP_CACHE = {}
_SEQ_T0 = None  # 当前序列的起始时间（由本进程首个训练层记录）
_FIRST_TRAIN_LAYER = None
_LAST_TRAIN_LAYER = None

_GB = float(1 << 30)
_LOG2E = 1.4426950408889634


def _fp8_supported(dev):
    if not _TRITON_OK or not hasattr(torch, "float8_e4m3fn") or dev.type != "cuda":
        return False
    key = dev.index if dev.index is not None else 0
    ok = _FP8_CAP_CACHE.get(key)
    if ok is None:
        major, minor = torch.cuda.get_device_capability(dev)
        ok = (major > 8) or (major == 8 and minor >= 9)
        _FP8_CAP_CACHE[key] = ok
    return ok


def _get_dk_stage(n, D):
    """返回可复用的 CPU pinned [>=n, D] fp32 中转缓冲，避免 dK DtoH 时反复分配 pageable 内存。"""
    global _DK_STAGE
    if _DK_STAGE is None or _DK_STAGE.shape[0] < n or _DK_STAGE.shape[1] != D:
        need = max(n, get_cfg().max_len)
        try:
            _DK_STAGE = torch.empty(need, D, dtype=torch.float32, pin_memory=torch.cuda.is_available())
        except RuntimeError:
            _DK_STAGE = torch.empty(need, D, dtype=torch.float32)
    return _DK_STAGE[:n]


# =============================================================================
# Triton 融合 Kernels（FP8 teacher P + 1-bit pos_mask 反向，零中间 HBM、无 atomic_add）
# =============================================================================
if _TRITON_OK:

    @triton.jit
    def _triton_quant_fp8_192_kernel(
        X_ptr,
        OUT_ptr,
        SN_ptr,
        SR_ptr,
        stride_xn,
        stride_xh,
        stride_xd,
        stride_oh,
        stride_on,
        stride_od,
        stride_sh,
        stride_sn,
        N,
        N_pad,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """将 [N, H, 192] 量化为连续 [H, N_pad, 192] float8_e4m3fn，Nope(128)/RoPE(64) 分别计算 absmax scale，尾部补 0。"""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask_pad = offs_n < N_pad
        offs_dn = tl.arange(0, D_NOPE)
        offs_dr = D_NOPE + tl.arange(0, D_ROPE)

        x_n = tl.load(
            X_ptr + offs_n[:, None] * stride_xn + pid_h * stride_xh + offs_dn[None, :] * stride_xd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        x_r = tl.load(
            X_ptr + offs_n[:, None] * stride_xn + pid_h * stride_xh + offs_dr[None, :] * stride_xd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)

        amax_n = tl.max(tl.abs(x_n), axis=1)
        amax_r = tl.max(tl.abs(x_r), axis=1)
        s_n = tl.maximum(amax_n, 1.0e-12) * (1.0 / 448.0)
        s_r = tl.maximum(amax_r, 1.0e-12) * (1.0 / 448.0)

        q_n = tl.clamp(x_n / s_n[:, None], -448.0, 448.0).to(tl.float8e4nv)
        q_r = tl.clamp(x_r / s_r[:, None], -448.0, 448.0).to(tl.float8e4nv)

        tl.store(
            OUT_ptr + pid_h * stride_oh + offs_n[:, None] * stride_on + offs_dn[None, :] * stride_od,
            q_n,
            mask=mask_pad[:, None],
        )
        tl.store(
            OUT_ptr + pid_h * stride_oh + offs_n[:, None] * stride_on + offs_dr[None, :] * stride_od,
            q_r,
            mask=mask_pad[:, None],
        )
        tl.store(SN_ptr + pid_h * stride_sh + offs_n * stride_sn, tl.where(mask_n, s_n, 0.0), mask=mask_pad)
        tl.store(SR_ptr + pid_h * stride_sh + offs_n * stride_sn, tl.where(mask_n, s_r, 0.0), mask=mask_pad)

    @triton.jit
    def _triton_teacher_p_fp8_kernel(
        Q_ptr,
        QSN_ptr,
        QSR_ptr,
        K_ptr,
        KSN_ptr,
        KSR_ptr,
        LSE_ptr,
        ROWS_ptr,
        OUT_ptr,
        stride_qh,
        stride_qr,
        stride_qd,
        stride_qsh,
        stride_qsr,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_ksh,
        stride_kss,
        stride_lh,
        stride_lr,
        stride_or,
        stride_os,
        scale_log2,
        inv_H_total,
        Rc,
        b,
        HL: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """FP8 Tensor Core 融合主干 P_loc：Q/K 均为连续 [HL, pad, 192] float8_e4m3fn，内层零掩码加载。"""
        pid_r = tl.program_id(0)
        pid_s = tl.program_id(1)
        r_start = pid_r * BLOCK_R
        s_start = pid_s * BLOCK_S
        offs_r = r_start + tl.arange(0, BLOCK_R)
        offs_s = s_start + tl.arange(0, BLOCK_S)
        mask_r = offs_r < Rc
        mask_s = offs_s < b

        max_row = tl.load(ROWS_ptr + tl.minimum(r_start + BLOCK_R - 1, Rc - 1))
        if s_start > max_row:
            tl.store(
                OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
                tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.bfloat16),
                mask=mask_r[:, None] & mask_s[None, :],
            )
            return

        min_row = tl.load(ROWS_ptr + r_start)
        need_mask = (s_start + BLOCK_S - 1) > min_row
        rows = tl.load(ROWS_ptr + offs_r, mask=mask_r, other=-1)
        causal = offs_s[None, :] <= rows[:, None]

        offs_dn = tl.arange(0, D_NOPE)
        offs_dr = D_NOPE + tl.arange(0, D_ROPE)
        acc = tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.float32)

        for h in range(HL):
            q_n = tl.load(Q_ptr + h * stride_qh + offs_r[:, None] * stride_qr + offs_dn[None, :] * stride_qd)
            q_r = tl.load(Q_ptr + h * stride_qh + offs_r[:, None] * stride_qr + offs_dr[None, :] * stride_qd)
            k_n = tl.load(K_ptr + h * stride_kh + offs_s[:, None] * stride_ks + offs_dn[None, :] * stride_kd)
            k_r = tl.load(K_ptr + h * stride_kh + offs_s[:, None] * stride_ks + offs_dr[None, :] * stride_kd)

            qk_n = tl.dot(q_n, tl.trans(k_n))
            qk_r = tl.dot(q_r, tl.trans(k_r))

            qs_n = tl.load(QSN_ptr + h * stride_qsh + offs_r * stride_qsr) * scale_log2
            qs_r = tl.load(QSR_ptr + h * stride_qsh + offs_r * stride_qsr) * scale_log2
            ks_n = tl.load(KSN_ptr + h * stride_ksh + offs_s * stride_kss)
            ks_r = tl.load(KSR_ptr + h * stride_ksh + offs_s * stride_kss)
            lse_h = tl.load(LSE_ptr + h * stride_lh + offs_r * stride_lr, mask=mask_r, other=0.0) * 1.4426950408889634

            logits = qk_n * (qs_n[:, None] * ks_n[None, :]) + qk_r * (qs_r[:, None] * ks_r[None, :]) - lse_h[:, None]
            p_h = tl.math.exp2(logits)
            if need_mask:
                p_h = tl.where(causal, p_h, 0.0)
            acc += p_h

        out = (acc * inv_H_total).to(tl.bfloat16)
        tl.store(
            OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
            out,
            mask=mask_r[:, None] & mask_s[None, :],
        )

    @triton.jit
    def _triton_teacher_p_kernel(
        Q_ptr,
        K_ptr,
        LSE_ptr,
        ROWS_ptr,
        OUT_ptr,
        stride_qh,
        stride_qr,
        stride_qd,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_lh,
        stride_lr,
        stride_or,
        stride_os,
        scale_log2,
        inv_H_total,
        Rc,
        b,
        HL: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_s = tl.program_id(1)
        r_start = pid_r * BLOCK_R
        s_start = pid_s * BLOCK_S
        offs_r = r_start + tl.arange(0, BLOCK_R)
        offs_s = s_start + tl.arange(0, BLOCK_S)
        mask_r = offs_r < Rc
        mask_s = offs_s < b

        max_row = tl.load(ROWS_ptr + tl.minimum(r_start + BLOCK_R - 1, Rc - 1))
        if s_start > max_row:
            tl.store(
                OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
                tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.bfloat16),
                mask=mask_r[:, None] & mask_s[None, :],
            )
            return

        min_row = tl.load(ROWS_ptr + r_start)
        need_mask = (s_start + BLOCK_S - 1) > min_row
        rows = tl.load(ROWS_ptr + offs_r, mask=mask_r, other=-1)
        causal = offs_s[None, :] <= rows[:, None]

        offs_dn = tl.arange(0, D_NOPE)
        offs_dr = D_NOPE + tl.arange(0, D_ROPE)
        acc = tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.float32)

        for h in range(HL):
            q_n = tl.load(
                Q_ptr + h * stride_qh + offs_r[:, None] * stride_qr + offs_dn[None, :] * stride_qd,
                mask=mask_r[:, None],
                other=0.0,
            )
            q_r = tl.load(
                Q_ptr + h * stride_qh + offs_r[:, None] * stride_qr + offs_dr[None, :] * stride_qd,
                mask=mask_r[:, None],
                other=0.0,
            )
            k_n = tl.load(
                K_ptr + offs_s[:, None] * stride_ks + h * stride_kh + offs_dn[None, :] * stride_kd,
                mask=mask_s[:, None],
                other=0.0,
            )
            k_r = tl.load(
                K_ptr + offs_s[:, None] * stride_ks + h * stride_kh + offs_dr[None, :] * stride_kd,
                mask=mask_s[:, None],
                other=0.0,
            )
            if USE_BF16:
                q_n = q_n.to(tl.bfloat16)
                q_r = q_r.to(tl.bfloat16)
                k_n = k_n.to(tl.bfloat16)
                k_r = k_r.to(tl.bfloat16)
            else:
                q_n = q_n.to(tl.float32)
                q_r = q_r.to(tl.float32)
                k_n = k_n.to(tl.float32)
                k_r = k_r.to(tl.float32)

            qk = tl.dot(q_n, tl.trans(k_n), allow_tf32=ALLOW_TF32)
            qk += tl.dot(q_r, tl.trans(k_r), allow_tf32=ALLOW_TF32)
            lse_h = tl.load(LSE_ptr + h * stride_lh + offs_r * stride_lr, mask=mask_r, other=0.0) * 1.4426950408889634
            p_h = tl.math.exp2(qk * scale_log2 - lse_h[:, None])
            if need_mask:
                p_h = tl.where(causal, p_h, 0.0)
            acc += p_h

        out = (acc * inv_H_total).to(tl.bfloat16)
        tl.store(
            OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
            out,
            mask=mask_r[:, None] & mask_s[None, :],
        )

    @triton.jit
    def _triton_indexer_fwd_kernel(
        Q_ptr,
        K_ptr,
        W_ptr,
        ROWS_ptr,
        OUT_ptr,
        stride_qr,
        stride_qh,
        stride_qd,
        stride_ks,
        stride_kd,
        stride_wr,
        stride_wh,
        stride_or,
        stride_os,
        Rc,
        b,
        HI: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_s = tl.program_id(1)
        r_start = pid_r * BLOCK_R
        s_start = pid_s * BLOCK_S
        offs_r = r_start + tl.arange(0, BLOCK_R)
        offs_s = s_start + tl.arange(0, BLOCK_S)
        mask_r = offs_r < Rc
        mask_s = offs_s < b

        max_row = tl.load(ROWS_ptr + tl.minimum(r_start + BLOCK_R - 1, Rc - 1))
        if s_start > max_row:
            tl.store(
                OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
                tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.bfloat16),
                mask=mask_r[:, None] & mask_s[None, :],
            )
            return

        offs_d = tl.arange(0, D)
        k = tl.load(
            K_ptr + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask_s[:, None],
            other=0.0,
        )
        k_t = tl.trans(k.to(tl.bfloat16) if USE_BF16 else k.to(tl.float32))
        acc = tl.zeros((BLOCK_R, BLOCK_S), dtype=tl.float32)

        for h in range(HI):
            q_h = tl.load(
                Q_ptr + offs_r[:, None] * stride_qr + h * stride_qh + offs_d[None, :] * stride_qd,
                mask=mask_r[:, None],
                other=0.0,
            )
            q_h = q_h.to(tl.bfloat16) if USE_BF16 else q_h.to(tl.float32)
            w_h = tl.load(W_ptr + offs_r * stride_wr + h * stride_wh, mask=mask_r, other=0.0)
            a = tl.dot(q_h, k_t, allow_tf32=ALLOW_TF32)
            a = tl.maximum(a, 0.0)
            acc += a * w_h[:, None]

        tl.store(
            OUT_ptr + offs_r[:, None] * stride_or + offs_s[None, :] * stride_os,
            acc.to(tl.bfloat16),
            mask=mask_r[:, None] & mask_s[None, :],
        )

    @triton.jit
    def _triton_fused_kl_grad_kernel(
        I_ptr,
        P_ptr,
        ROWS_ptr,
        CE_ptr,
        KL_ptr,
        stride_ir,
        stride_is,
        stride_pr,
        stride_ps,
        inv_norm,
        b,
        BLOCK_S: tl.constexpr,
    ):
        """单行融合：在线 log_softmax(I) + CE/KL 统计 + 原地写出 bf16 G_full 到 I_ptr。"""
        pid_r = tl.program_id(0)
        row_pos = tl.load(ROWS_ptr + pid_r)
        valid_end = tl.minimum(row_pos + 1, b)

        m = -float("inf")
        d = 0.0
        for s0 in range(0, valid_end, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            mask_v = offs_s < valid_end
            val = tl.load(
                I_ptr + pid_r * stride_ir + offs_s * stride_is,
                mask=mask_v,
                other=-float("inf"),
            ).to(tl.float32)
            m_blk = tl.max(val, axis=0)
            m_new = tl.maximum(m, m_blk)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask_v, tl.exp(val - m_new), 0.0), axis=0)
            m = m_new
        lse = m + tl.log(d)

        ce_acc = 0.0
        ent_acc = 0.0
        for s0 in range(0, b, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            mask_b = offs_s < b
            if s0 < valid_end:
                mask_v = offs_s < valid_end
                val = tl.load(
                    I_ptr + pid_r * stride_ir + offs_s * stride_is,
                    mask=mask_v,
                    other=0.0,
                ).to(tl.float32)
                p = tl.load(
                    P_ptr + pid_r * stride_pr + offs_s * stride_ps,
                    mask=mask_v,
                    other=0.0,
                ).to(tl.float32)
                log_sig = tl.where(mask_v, val - lse, -1.0e9)
                sig = tl.exp(log_sig)
                ce_acc += tl.sum(tl.where(mask_v, -p * log_sig, 0.0), axis=0)
                p_safe = tl.maximum(p, 1.0e-30)
                ent_acc += tl.sum(tl.where(mask_v & (p > 0.0), p * tl.log(p_safe), 0.0), axis=0)
                g = tl.where(mask_v, (sig - p) * inv_norm, 0.0).to(tl.bfloat16)
            else:
                g = tl.zeros((BLOCK_S,), dtype=tl.bfloat16)
            tl.store(I_ptr + pid_r * stride_ir + offs_s * stride_is, g, mask=mask_b)

        tl.store(CE_ptr + pid_r, ce_acc)
        tl.store(KL_ptr + pid_r, ent_acc + ce_acc)

    @triton.jit
    def _triton_indexer_bwd_dq_dw_split_kernel(
        Q_ptr,
        K_ptr,
        W_ptr,
        G_ptr,
        ROWS_ptr,
        dQ_part_ptr,
        dW_part_ptr,
        MASK_ptr,
        stride_qr,
        stride_qh,
        stride_qd,
        stride_ks,
        stride_kd,
        stride_wr,
        stride_wh,
        stride_gr,
        stride_gs,
        stride_dqk,
        stride_dqr,
        stride_dqh,
        stride_dqd,
        stride_dwk,
        stride_dwr,
        stride_dwh,
        stride_mh,
        stride_mw,
        stride_mr,
        Rc,
        b,
        n_words,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_S: tl.constexpr,
        SPLIT_S: tl.constexpr,
        USE_BF16: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        """64×64 Tile + Split-S 无原子反向 dQ/dW，纯 2D 规约打包写出 1-bit pos_mask [HI, n_words, Rc]。"""
        pid_r = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_k = tl.program_id(2)
        r_start = pid_r * BLOCK_R
        offs_r = r_start + tl.arange(0, BLOCK_R)
        mask_r = offs_r < Rc
        offs_d = tl.arange(0, D)

        max_row = tl.load(ROWS_ptr + tl.minimum(r_start + BLOCK_R - 1, Rc - 1))
        s_end = tl.minimum(max_row + 1, b)
        blocks_total = (s_end + BLOCK_S - 1) // BLOCK_S
        blocks_per_split = (blocks_total + SPLIT_S - 1) // SPLIT_S
        s_lo = pid_k * blocks_per_split * BLOCK_S
        s_hi = tl.minimum((pid_k + 1) * blocks_per_split * BLOCK_S, s_end)

        dq_acc = tl.zeros((BLOCK_R, D), dtype=tl.float32)
        dw_acc = tl.zeros((BLOCK_R,), dtype=tl.float32)

        if s_lo < s_hi:
            q_h = tl.load(
                Q_ptr + offs_r[:, None] * stride_qr + pid_h * stride_qh + offs_d[None, :] * stride_qd,
                mask=mask_r[:, None],
                other=0.0,
            )
            q_h = q_h.to(tl.bfloat16) if USE_BF16 else q_h.to(tl.float32)
            w_h = tl.load(W_ptr + offs_r * stride_wr + pid_h * stride_wh, mask=mask_r, other=0.0)
            offs_sl = tl.arange(0, BLOCK_S)  # 0..63
            bit_mask = (1 << (offs_sl & 31)).to(tl.int32)

            for s0 in range(s_lo, s_hi, BLOCK_S):
                offs_s = s0 + offs_sl
                mask_s = offs_s < b
                k = tl.load(
                    K_ptr + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                    mask=mask_s[:, None],
                    other=0.0,
                )
                k = k.to(tl.bfloat16) if USE_BF16 else k.to(tl.float32)
                g = tl.load(
                    G_ptr + offs_r[:, None] * stride_gr + offs_s[None, :] * stride_gs,
                    mask=mask_r[:, None] & mask_s[None, :],
                    other=0.0,
                ).to(tl.float32)
                a = tl.dot(q_h, tl.trans(k), allow_tf32=ALLOW_TF32)
                pos = a > 0.0

                # 纯 2D 规约打包为 2 个 int32（零 tl.reshape / 零 tl.trans），合并 1D 写出
                p_bits = pos.to(tl.int32) * bit_mask[None, :]
                w0 = tl.sum(tl.where(offs_sl[None, :] < 32, p_bits, 0), axis=1)
                w1 = tl.sum(tl.where(offs_sl[None, :] >= 32, p_bits, 0), axis=1)
                w_base = s0 // 32
                tl.store(
                    MASK_ptr + pid_h * stride_mh + w_base * stride_mw + offs_r * stride_mr,
                    w0,
                    mask=(w_base < n_words) & mask_r,
                )
                tl.store(
                    MASK_ptr + pid_h * stride_mh + (w_base + 1) * stride_mw + offs_r * stride_mr,
                    w1,
                    mask=((w_base + 1) < n_words) & mask_r,
                )

                dw_acc += tl.sum(tl.where(pos, a * g, 0.0), axis=1)
                mg = tl.where(pos, g, 0.0)
                mg_c = mg.to(tl.bfloat16) if USE_BF16 else mg
                dq_acc += tl.dot(mg_c, k, allow_tf32=ALLOW_TF32)

            dq_acc = dq_acc * w_h[:, None]

        tl.store(
            dQ_part_ptr
            + pid_k * stride_dqk
            + offs_r[:, None] * stride_dqr
            + pid_h * stride_dqh
            + offs_d[None, :] * stride_dqd,
            dq_acc,
            mask=mask_r[:, None],
        )
        tl.store(
            dW_part_ptr + pid_k * stride_dwk + offs_r * stride_dwr + pid_h * stride_dwh,
            dw_acc,
            mask=mask_r,
        )

    @triton.jit
    def _triton_indexer_bwd_dk_kernel(
        Q_ptr,
        W_ptr,
        G_ptr,
        MASK_ptr,
        ROWS_ptr,
        dK_ptr,
        stride_qr,
        stride_qh,
        stride_qd,
        stride_wr,
        stride_wh,
        stride_gr,
        stride_gs,
        stride_mh,
        stride_mw,
        stride_mr,
        stride_dks,
        stride_dkd,
        Rc,
        b,
        n_words,
        HI: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        """纯 2D 广播解包 1-bit pos_mask 计算 dK（零 tl.reshape、零 q·k^T 重算、零 K 读取）。"""
        pid_s = tl.program_id(0)
        s_start = pid_s * BLOCK_S
        offs_sl = tl.arange(0, BLOCK_S)  # 0..63
        offs_s = s_start + offs_sl
        mask_s = offs_s < b
        offs_d = tl.arange(0, D)
        word_idx = pid_s * 2 + (offs_sl >> 5)  # 前 32 列读 word0，后 32 列读 word1
        bit_shift = (offs_sl & 31).to(tl.int32)
        mask_w = word_idx < n_words

        dk_acc = tl.zeros((BLOCK_S, D), dtype=tl.float32)

        for r0 in range(0, Rc, BLOCK_R):
            max_r = tl.load(ROWS_ptr + tl.minimum(r0 + BLOCK_R - 1, Rc - 1))
            if s_start <= max_r:
                offs_r = r0 + tl.arange(0, BLOCK_R)
                mask_r = offs_r < Rc
                g = tl.load(
                    G_ptr + offs_r[:, None] * stride_gr + offs_s[None, :] * stride_gs,
                    mask=mask_r[:, None] & mask_s[None, :],
                    other=0.0,
                ).to(tl.float32)
                for h in range(HI):
                    q_h = tl.load(
                        Q_ptr + offs_r[:, None] * stride_qr + h * stride_qh + offs_d[None, :] * stride_qd,
                        mask=mask_r[:, None],
                        other=0.0,
                    )
                    q_h = q_h.to(tl.bfloat16) if USE_BF16 else q_h.to(tl.float32)
                    w_h = tl.load(W_ptr + offs_r * stride_wr + h * stride_wh, mask=mask_r, other=0.0)

                    word = tl.load(
                        MASK_ptr + h * stride_mh + word_idx[None, :] * stride_mw + offs_r[:, None] * stride_mr,
                        mask=mask_r[:, None] & mask_w[None, :],
                        other=0,
                    )
                    pos = ((word >> bit_shift[None, :]) & 1) != 0

                    mg = tl.where(pos, g, 0.0) * w_h[:, None]
                    mg_t = tl.trans(mg)
                    mg_t = mg_t.to(tl.bfloat16) if USE_BF16 else mg_t
                    dk_acc += tl.dot(mg_t, q_h, allow_tf32=ALLOW_TF32)

        dk_prev = tl.load(
            dK_ptr + offs_s[:, None] * stride_dks + offs_d[None, :] * stride_dkd,
            mask=mask_s[:, None],
            other=0.0,
        )
        tl.store(
            dK_ptr + offs_s[:, None] * stride_dks + offs_d[None, :] * stride_dkd,
            dk_prev + dk_acc,
            mask=mask_s[:, None],
        )


def _quant_fp8_192(x):
    """将 [N, Hl, 192] 量化为连续 [Hl, N_pad, 192] float8_e4m3fn + (s_n, s_r) [Hl, N_pad] fp32。"""
    N, Hl, _ = x.shape
    N_pad = triton.cdiv(N, 64) * 64
    out_fp8 = torch.empty(Hl, N_pad, 192, dtype=torch.float8_e4m3fn, device=x.device)
    s_n = torch.empty(Hl, N_pad, dtype=torch.float32, device=x.device)
    s_r = torch.empty(Hl, N_pad, dtype=torch.float32, device=x.device)
    BLOCK_N = 16
    grid = (triton.cdiv(N_pad, BLOCK_N), Hl)
    _triton_quant_fp8_192_kernel[grid](
        x,
        out_fp8,
        s_n,
        s_r,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_fp8.stride(2),
        s_n.stride(0),
        s_n.stride(1),
        N,
        N_pad,
        D_NOPE=128,
        D_ROPE=64,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out_fp8, s_n, s_r


def _launch_teacher_p_fp8(q_fp8, qs_n, qs_r, k_fp8, ks_n, ks_r, LSE_T, rows_i32, P_loc, scale, H_total):
    Hl, Rc = LSE_T.shape
    b = P_loc.shape[1]
    BLOCK_R, BLOCK_S = 64, 64
    grid = (triton.cdiv(Rc, BLOCK_R), triton.cdiv(b, BLOCK_S))
    _triton_teacher_p_fp8_kernel[grid](
        q_fp8,
        qs_n,
        qs_r,
        k_fp8,
        ks_n,
        ks_r,
        LSE_T,
        rows_i32,
        P_loc,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        qs_n.stride(0),
        qs_n.stride(1),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        ks_n.stride(0),
        ks_n.stride(1),
        LSE_T.stride(0),
        LSE_T.stride(1),
        P_loc.stride(0),
        P_loc.stride(1),
        scale * _LOG2E,
        1.0 / H_total,
        Rc,
        b,
        HL=Hl,
        D_NOPE=128,
        D_ROPE=64,
        BLOCK_R=BLOCK_R,
        BLOCK_S=BLOCK_S,
        num_warps=4,
        num_stages=2,
    )


def _launch_teacher_p(Qm, kh_b, LSE_T, rows_i32, P_loc, scale, H_total, use_bf16, allow_tf32):
    Hl, Rc, _ = Qm.shape
    b = kh_b.shape[0]
    BLOCK_R, BLOCK_S = 64, 64
    grid = (triton.cdiv(Rc, BLOCK_R), triton.cdiv(b, BLOCK_S))
    _triton_teacher_p_kernel[grid](
        Qm,
        kh_b,
        LSE_T,
        rows_i32,
        P_loc,
        Qm.stride(0),
        Qm.stride(1),
        Qm.stride(2),
        kh_b.stride(0),
        kh_b.stride(1),
        kh_b.stride(2),
        LSE_T.stride(0),
        LSE_T.stride(1),
        P_loc.stride(0),
        P_loc.stride(1),
        scale * _LOG2E,
        1.0 / H_total,
        Rc,
        b,
        HL=Hl,
        D_NOPE=128,
        D_ROPE=64,
        BLOCK_R=BLOCK_R,
        BLOCK_S=BLOCK_S,
        USE_BF16=use_bf16,
        ALLOW_TF32=allow_tf32,
        num_warps=4,
        num_stages=2,
    )


def _launch_indexer_fwd(Qd_mm, Kd_b, Wc, rows_i32, I_loc, use_bf16, allow_tf32):
    Rc, Hi, D = Qd_mm.shape
    b = Kd_b.shape[0]
    BLOCK_R, BLOCK_S = 64, 64
    grid = (triton.cdiv(Rc, BLOCK_R), triton.cdiv(b, BLOCK_S))
    _triton_indexer_fwd_kernel[grid](
        Qd_mm,
        Kd_b,
        Wc,
        rows_i32,
        I_loc,
        Qd_mm.stride(0),
        Qd_mm.stride(1),
        Qd_mm.stride(2),
        Kd_b.stride(0),
        Kd_b.stride(1),
        Wc.stride(0),
        Wc.stride(1),
        I_loc.stride(0),
        I_loc.stride(1),
        Rc,
        b,
        HI=Hi,
        D=D,
        BLOCK_R=BLOCK_R,
        BLOCK_S=BLOCK_S,
        USE_BF16=use_bf16,
        ALLOW_TF32=allow_tf32,
        num_warps=4,
        num_stages=2,
    )


def _launch_fused_kl_grad(I_inplace, P_buf, rows_i32, ce_out, kl_out, inv_norm):
    """原地将 I_inplace (bf16 [Rc, b]) 覆写为 G_full (bf16 [Rc, b])，同时写出每行 CE / KL。"""
    Rc, b = I_inplace.shape
    _triton_fused_kl_grad_kernel[(Rc,)](
        I_inplace,
        P_buf,
        rows_i32,
        ce_out,
        kl_out,
        I_inplace.stride(0),
        I_inplace.stride(1),
        P_buf.stride(0),
        P_buf.stride(1),
        inv_norm,
        b,
        BLOCK_S=2048,
        num_warps=8,
    )


def _launch_indexer_bwd(Qd_mm, Kd_b, Wc, G_full, rows_i32, dQ, dW_slice, dK_b, use_bf16, allow_tf32):
    Rc, Hi, D = Qd_mm.shape
    b = Kd_b.shape[0]
    BLOCK_R, BLOCK_S, SPLIT_S = 64, 64, 4
    n_words = triton.cdiv(b, 32)
    dQ_part = torch.empty(SPLIT_S, Rc, Hi, D, dtype=torch.float32, device=dQ.device)
    dW_part = torch.empty(SPLIT_S, Rc, Hi, dtype=torch.float32, device=dQ.device)
    # 1-bit pos_mask：128K + Rc=512 仅占 64 MiB，按 [Hi, n_words, Rc] 布局保证 100% 合并访存
    pos_mask = torch.empty(Hi, n_words, Rc, dtype=torch.int32, device=dQ.device)

    grid_q = (triton.cdiv(Rc, BLOCK_R), Hi, SPLIT_S)
    _triton_indexer_bwd_dq_dw_split_kernel[grid_q](
        Qd_mm,
        Kd_b,
        Wc,
        G_full,
        rows_i32,
        dQ_part,
        dW_part,
        pos_mask,
        Qd_mm.stride(0),
        Qd_mm.stride(1),
        Qd_mm.stride(2),
        Kd_b.stride(0),
        Kd_b.stride(1),
        Wc.stride(0),
        Wc.stride(1),
        G_full.stride(0),
        G_full.stride(1),
        dQ_part.stride(0),
        dQ_part.stride(1),
        dQ_part.stride(2),
        dQ_part.stride(3),
        dW_part.stride(0),
        dW_part.stride(1),
        dW_part.stride(2),
        pos_mask.stride(0),
        pos_mask.stride(1),
        pos_mask.stride(2),
        Rc,
        b,
        n_words,
        D=D,
        BLOCK_R=BLOCK_R,
        BLOCK_S=BLOCK_S,
        SPLIT_S=SPLIT_S,
        USE_BF16=use_bf16,
        ALLOW_TF32=allow_tf32,
        num_warps=4,
        num_stages=2,
    )
    torch.sum(dQ_part, dim=0, out=dQ)
    torch.sum(dW_part, dim=0, out=dW_slice)
    del dQ_part, dW_part

    grid_k = (triton.cdiv(b, BLOCK_S),)
    _triton_indexer_bwd_dk_kernel[grid_k](
        Qd_mm,
        Wc,
        G_full,
        pos_mask,
        rows_i32,
        dK_b,
        Qd_mm.stride(0),
        Qd_mm.stride(1),
        Qd_mm.stride(2),
        Wc.stride(0),
        Wc.stride(1),
        G_full.stride(0),
        G_full.stride(1),
        pos_mask.stride(0),
        pos_mask.stride(1),
        pos_mask.stride(2),
        dK_b.stride(0),
        dK_b.stride(1),
        Rc,
        b,
        n_words,
        HI=Hi,
        D=D,
        BLOCK_R=BLOCK_R,
        BLOCK_S=BLOCK_S,
        USE_BF16=use_bf16,
        ALLOW_TF32=allow_tf32,
        num_warps=4,
        num_stages=2,
    )
    del pos_mask


# =============================================================================
# 工具
# =============================================================================
def _log(msg):
    print(f"[dsa_indexer_train] {msg}", flush=True)


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        _log("WARNING: " + msg)


def _dtype(name):
    return {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }[name.strip().lower()]


class _Cfg:
    def __init__(self):
        e = os.environ.get
        self.out_dir = e("INDEXER_TRAIN_OUT_DIR")
        self.train = e("INDEXER_TRAIN_ENABLE", "1") == "1"
        # dense-MHA prefill 不消费 topk，模型自带 indexer（含 index-k cache 写入）对训练是纯冗余，默认跳过。
        self.skip_model_indexer = e("INDEXER_TRAIN_SKIP_MODEL_INDEXER", "1") != "0"
        self.fp8_teacher = e("INDEXER_TRAIN_FP8_TEACHER", "0") != "0"
        self.check = e("INDEXER_TRAIN_CHECK", "1") == "1"
        self.mem_log = e("INDEXER_TRAIN_MEM_LOG", "1") == "1"
        self.offload = e("INDEXER_TRAIN_OFFLOAD", "1") == "1"
        self.ckpt = e("INDEXER_TRAIN_CKPT") or None
        self.ckpt_prefix = e(
            "INDEXER_TRAIN_CKPT_PREFIX", "model.layers.{layer}.self_attn.indexer"
        )
        self.center_file = e("INDEXER_TRAIN_CENTER_FILE") or None
        self.bands = e("INDEXER_TRAIN_BANDS", "all")
        layers = e("INDEXER_TRAIN_LAYERS", "all").strip().lower()
        self.layers = (
            None
            if layers in ("", "all")
            else {int(s) for s in layers.split(",") if s.strip()}
        )
        self.lr = float(e("INDEXER_TRAIN_LR", "1e-4"))
        self.lr_center = float(e("INDEXER_TRAIN_LR_CENTER", "1e-3"))
        self.wd = float(e("INDEXER_TRAIN_WD", "0.0"))
        self.beta1 = float(e("INDEXER_TRAIN_BETA1", "0.9"))
        self.beta2 = float(e("INDEXER_TRAIN_BETA2", "0.95"))
        self.warmup = int(e("INDEXER_TRAIN_WARMUP", "20"))
        self.total_steps = int(e("INDEXER_TRAIN_TOTAL_STEPS", "0"))
        self.min_lr_ratio = float(e("INDEXER_TRAIN_MIN_LR_RATIO", "0.1"))
        self.accum = max(1, int(e("INDEXER_TRAIN_ACCUM", "1")))
        self.clip = float(e("INDEXER_TRAIN_CLIP", "1.0"))
        self.min_seq = int(e("INDEXER_TRAIN_MIN_SEQ", "1024"))
        self.min_pos = int(e("INDEXER_TRAIN_MIN_POS", "0"))
        self.row_frac = float(e("INDEXER_TRAIN_ROW_FRAC", "1.0"))
        self.seed = int(e("INDEXER_TRAIN_SEED", "0"))
        self.q_chunk = int(e("INDEXER_TRAIN_Q_CHUNK", "128"))
        self.key_block = int(e("INDEXER_TRAIN_KEY_BLOCK", "2048"))
        self.kbuf_device = e("INDEXER_TRAIN_KBUF_DEVICE", "cuda").strip().lower()
        self.max_len = int(e("INDEXER_TRAIN_MAX_LEN", "0"))
        self.matmul = e("INDEXER_TRAIN_MATMUL", "fp32").strip().lower()
        if self.matmul not in ("fp32", "tf32", "bf16"):
            raise ValueError(f"INDEXER_TRAIN_MATMUL 只支持 fp32 / tf32 / bf16，收到 {self.matmul}")
        self.mm_dtype = torch.bfloat16 if self.matmul == "bf16" else torch.float32
        self.proj_dtype = _dtype(e("INDEXER_TRAIN_PROJ", "fp32"))
        self.exact_kl = e("INDEXER_TRAIN_EXACT_KL", "0") == "1"
        self.topk = int(e("INDEXER_TRAIN_TOPK", "2048"))
        self.save_every = int(e("INDEXER_TRAIN_SAVE_EVERY", "100"))
        self.sync_every = int(e("INDEXER_TRAIN_SYNC_EVERY", "50"))
        self.resume = e("INDEXER_TRAIN_RESUME") or None

    def layer_ok(self, layer_id):
        return self.layers is None or layer_id in self.layers


def get_cfg():
    global _CFG
    if _CFG is None:
        _CFG = _Cfg()
    return _CFG


def attn_tp():
    """(device_group, world_size, rank_in_group)；MLA 与 Indexer 的头按 attention TP 切分。"""
    g = None
    try:
        from sglang.srt.runtime_context import get_parallel

        g = get_parallel().attn_tp_group
    except Exception:
        try:
            from sglang.srt.distributed import get_tp_group

            g = get_tp_group()
        except Exception:
            g = None
    if g is None:
        return None, 1, 0
    return getattr(g, "device_group", None), int(g.world_size), int(g.rank_in_group)


def pp_rank():
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().pp_group.rank_in_group)
    except Exception:
        try:
            from sglang.srt.distributed import get_pp_group

            return int(get_pp_group().rank_in_group)
        except Exception:
            return 0


def all_reduce_(t, group, world):
    if world > 1:
        dist.all_reduce(t, group=group)
    return t


def _gather_cat0(t, group, tp, tp_rank, dev):
    """用已预热的 all_reduce 汇总各 TP rank 按 dim=0 切分的张量，避免 dist.gather 触发 NCCL P2P 惰性分配报错。"""
    if tp <= 1:
        return t.detach().cpu()
    t_gpu = t.detach().to(dev).contiguous()
    full = torch.zeros((tp,) + tuple(t_gpu.shape), dtype=t_gpu.dtype, device=dev)
    full[tp_rank].copy_(t_gpu)
    del t_gpu
    dist.all_reduce(full, group=group)
    res = full.flatten(0, 1).cpu() if tp_rank == 0 else None
    del full
    return res


def is_plain_extend(fb):
    fm = getattr(fb, "forward_mode", None)
    if fm is None:
        return False
    if hasattr(fm, "is_extend_without_speculative"):
        return bool(fm.is_extend_without_speculative())
    return bool(fm.is_extend())


def single_request_no_prefix(fb, T):
    """训练与 dense 替换都要求：一个 batch 只有一条请求、没有 prefix、positions == arange(T)。"""
    bs = getattr(fb, "batch_size", None)
    if bs is not None and int(bs) != 1:
        return False, f"batch_size={bs}（请设置 --max-running-requests 1）"
    pl = getattr(fb, "extend_prefix_lens_cpu", None)
    if pl is not None and any(int(v) != 0 for v in pl):
        return False, "存在 prefix（请关闭 radix cache / chunked prefill）"
    pos = getattr(fb, "positions", None)
    if pos is not None:
        pos = pos.reshape(-1)
        if pos.numel() != T:
            return False, f"positions 长度 {pos.numel()} != T={T}"
        if not torch.equal(pos.long(), torch.arange(T, device=pos.device)):
            return False, "positions 不是 arange(T)"
    return True, ""


def plain_hidden(x):
    """indexer 的 x 可能是 tensor，或 (fp8, scale[, bf16]) 元组；统一成浮点 tensor。"""
    if isinstance(x, (tuple, list)):
        if len(x) >= 3 and x[2] is not None:
            return x[2]
        xq, xs = x[0], x[1]
        if xs is None:
            return xq.to(torch.bfloat16)
        m, n = xq.shape
        ng = xs.shape[1]
        return xq.float().view(m, ng, n // ng).mul(xs.float().unsqueeze(-1)).view(m, n)
    return x


def _mem_now(dev):
    return torch.cuda.memory_allocated(dev) / _GB if dev.type == "cuda" else 0.0


# =============================================================================
# 权重加载
# =============================================================================
def _is_float(t):
    return t.dtype in (torch.float32, torch.bfloat16, torch.float16)


def _ckpt_tensor(name):
    d = get_cfg().ckpt
    if not d:
        return None
    from safetensors import safe_open

    if d not in _CKPT_INDEX:
        idx_path = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                wm = json.load(f)["weight_map"]
        else:
            wm = {}
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".safetensors"):
                    with safe_open(os.path.join(d, fn), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            wm[k] = fn
        _CKPT_INDEX[d] = wm
    fn = _CKPT_INDEX[d].get(name)
    if fn is None:
        return None
    with safe_open(os.path.join(d, fn), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def _dequant_block(w, s, block=128):
    w = w.float()
    if s is None:
        return w
    s = s.float().to(w.device)
    s = s.repeat_interleave(block, 0)[: w.shape[0]]
    s = s.repeat_interleave(block, 1)[:, : w.shape[1]]
    return w * s


def _module_weight(indexer, name):
    """从 sglang 模块取权重，返回 (weight, scale_or_None)。"""
    mod = getattr(indexer, name, None)
    if mod is None and name in ("wk", "weights_proj") and hasattr(indexer, "wk_weights_proj"):
        fused = getattr(indexer.wk_weights_proj, "weight", None)
        if fused is not None and _is_float(fused):
            D = int(indexer.head_dim)
            return (fused[:D] if name == "wk" else fused[D:]), None
        return None, None
    if mod is None:
        return None, None
    w = getattr(mod, "weight", None)
    if w is None:
        return None, None
    if _is_float(w):
        return w, None
    s = getattr(mod, "weight_scale_inv", None)
    if s is None:
        s = getattr(mod, "weight_scale", None)
    return w, s


def load_linear(indexer, name, shape, layer_id):
    """返回 fp32、CPU 上的 [out, in] 权重。"""
    w, s = _module_weight(indexer, name)
    if w is not None and s is None and _is_float(w) and tuple(w.shape) == shape:
        return w.detach().float().cpu().clone()

    cfg = get_cfg()
    if cfg.ckpt:
        prefix = cfg.ckpt_prefix.format(layer=layer_id)
        cw = _ckpt_tensor(f"{prefix}.{name}.weight")
        if cw is not None:
            cs = _ckpt_tensor(f"{prefix}.{name}.weight_scale_inv")
            out = _dequant_block(cw, cs)
            if tuple(out.shape) != shape:
                raise RuntimeError(
                    f"checkpoint 中 {prefix}.{name}.weight 形状 {tuple(out.shape)} != 期望 {shape}"
                )
            return out

    if w is not None and s is not None and tuple(w.shape) == shape:
        expect = (math.ceil(shape[0] / 128), math.ceil(shape[1] / 128))
        if s.dtype == torch.float32 and tuple(s.shape) == expect:
            _warn_once(
                ("module_dequant", name),
                f"indexer.{name} 从模块内 FP8 权重反量化（未设置 INDEXER_TRAIN_CKPT）",
            )
            return _dequant_block(w.detach(), s.detach()).cpu()

    raise RuntimeError(
        f"无法取得 layer {layer_id} indexer.{name} 的权重（期望形状 {shape}）；"
        "请设置 INDEXER_TRAIN_CKPT 指向 HF checkpoint 目录"
    )


def shared_cos_sin(cache):
    """各层 indexer 的 RoPE 表相同，只保留一份 fp32 GPU 副本。"""
    key = (tuple(cache.shape), str(cache.device), cache.dtype)
    t = _COS_SIN.get(key)
    if t is None:
        t = cache.detach().float().clone()
        _COS_SIN[key] = t
    return t


def band_dims(spec, rope_dim, neox):
    """频带 → 维度。neox：频带 b = (dim b, dim half+b)；interleave：(2b, 2b+1)。"""
    half = rope_dim // 2
    spec = (spec or "").strip().lower()
    bands = set()
    if spec in ("", "none"):
        pass
    elif spec == "all":
        bands = set(range(half))
    else:
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                a, b = part.split(":")
                bands.update(range(int(a), int(b)))
            else:
                bands.add(int(part))
    for b in bands:
        if not 0 <= b < half:
            raise ValueError(f"频带 {b} 超出 [0, {half})")
    dims = []
    for b in sorted(bands):
        dims += [b, half + b] if neox else [2 * b, 2 * b + 1]
    return torch.tensor(sorted(dims), dtype=torch.long)


def centers_from_file(layer_id, dims):
    cfg = get_cfg()
    if not cfg.center_file or dims.numel() == 0:
        return None, None
    import numpy as np

    with np.load(cfg.center_file) as data:
        if "global_q_center" not in data.files or "global_k_center" not in data.files:
            _warn_once("center_keys", "center 文件缺少 global_q_center / global_k_center，改用首个 batch 的均值初始化")
            return None, None
        q_all = data["global_q_center"]
        counts = data["layer_counts"] if "layer_counts" in data.files else None
        if layer_id >= q_all.shape[0] or (counts is not None and int(counts[layer_id]) == 0):
            _warn_once(("center_layer", layer_id), f"center 文件没有 layer {layer_id} 的数据，改用首个 batch 的均值初始化")
            return None, None
        q = torch.from_numpy(np.ascontiguousarray(q_all[layer_id])).float()  # [H_total, D]
        k = torch.from_numpy(np.ascontiguousarray(data["global_k_center"][layer_id])).float()  # [D]
    return q[:, dims].clone(), k[dims].clone()


# =============================================================================
# 影子 indexer（按 TP 切分 64 个头，权重常驻 GPU）
# =============================================================================
class ShadowIndexer(torch.nn.Module):
    def __init__(self, indexer, layer_id, device, tp=1, tp_rank=0):
        super().__init__()
        cfg = get_cfg()
        H_total = int(indexer.n_heads)
        if H_total % tp != 0:
            raise RuntimeError(f"indexer n_heads={H_total} 无法被 tp={tp} 整除")
        H_local = H_total // tp
        h_start = tp_rank * H_local
        h_end = h_start + H_local
        D = int(indexer.head_dim)
        R = int(indexer.rope_head_dim)
        hidden = int(indexer.hidden_size)
        q_lora_rank = int(indexer.q_lora_rank)

        self.H_total = H_total
        self.H = H_local  # 本地头数
        self.h_start, self.h_end = h_start, h_end
        self.tp, self.tp_rank = tp, tp_rank
        self.D, self.R, self.layer_id = D, R, layer_id
        self.neox = bool(getattr(indexer, "is_neox_style", True))

        P = torch.nn.Parameter
        wq_b_full = load_linear(indexer, "wq_b", (H_total * D, q_lora_rank), layer_id)
        self.wq_b = P(wq_b_full[h_start * D : h_end * D].clone())
        del wq_b_full

        wp_full = load_linear(indexer, "weights_proj", (H_total, hidden), layer_id)
        self.weights_proj = P(wp_full[h_start:h_end].clone())
        del wp_full

        self.wk = P(load_linear(indexer, "wk", (D, hidden), layer_id))
        norm = indexer.k_norm
        self.norm_eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        self.k_norm_weight = P(norm.weight.detach().float().cpu().clone())
        bias = getattr(norm, "bias", None)
        self.is_rms = bias is None
        self.k_norm_bias = P(bias.detach().float().cpu().clone()) if bias is not None else None

        dims = band_dims(cfg.bands, R, self.neox)
        mask = torch.zeros(D, dtype=torch.bool)
        mask[dims] = True
        self.register_buffer("dims", dims)
        self.register_buffer("dim_mask", mask)
        cq, ck = centers_from_file(layer_id, dims)
        self.centers_ready = cq is not None or dims.numel() == 0
        self.c_q = P(cq[h_start:h_end].clone() if cq is not None else torch.zeros(H_local, dims.numel()))
        self.c_k = P(ck if ck is not None else torch.zeros(dims.numel()))

        self.to(device)
        self.cos_sin = shared_cos_sin(indexer.rotary_emb.cos_sin_cache)

    def _rope(self, x, pos):
        cs = self.cos_sin.index_select(0, pos)
        cos, sin = cs.chunk(2, dim=-1)
        shape = (cos.shape[0],) + (1,) * (x.dim() - 2) + (cos.shape[-1],)
        cos, sin = cos.view(shape), sin.view(shape)
        if self.neox:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)

    def _rope_part(self, x, pos):
        return torch.cat([self._rope(x[..., : self.R], pos), x[..., self.R :]], dim=-1)

    def _override(self, x, c):
        """把 dims 上的值换成可训常数 c（对 c 可导）。"""
        if self.dims.numel() == 0:
            return x
        full = c.new_zeros(*c.shape[:-1], self.D).index_copy(c.dim() - 1, self.dims, c)
        return torch.where(self.dim_mask, full, x)

    def project_q(self, q_lora_rows, pdt):
        q = F.linear(q_lora_rows.to(pdt), self.wq_b.to(pdt)).float()
        return q.view(-1, self.H, self.D)

    def forward_q(self, q_pre, pos_rows):
        return self._rope_part(self._override(q_pre, self.c_q), pos_rows)

    def k_normalize(self, k):
        if self.k_norm_bias is not None:
            return F.layer_norm(k, (self.D,), self.k_norm_weight, self.k_norm_bias, self.norm_eps)
        return k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + self.norm_eps) * self.k_norm_weight

    def forward_k(self, k_pre, pos_all):
        return self._rope_part(self._override(k_pre, self.c_k), pos_all)

    def scale_w(self, w):
        return w * (self.H_total ** -0.5 * self.D ** -0.5)

    @torch.no_grad()
    def maybe_init_centers(self, q_lora, rows, k_pre, pdt, chunk=2048):
        if self.centers_ready:
            return
        s = torch.zeros(self.H, self.dims.numel(), dtype=torch.float32, device=k_pre.device)
        for a in range(0, rows.numel(), chunk):
            q = self.project_q(q_lora.index_select(0, rows[a : a + chunk]), pdt)
            s += q.index_select(-1, self.dims).sum(0)
        self.c_q.copy_(s / rows.numel())
        self.c_k.copy_(k_pre.index_select(-1, self.dims).mean(0))
        self.centers_ready = True


# =============================================================================
# 每层训练器（半卸载 + Pinned K/dK 复用缓冲）
# =============================================================================
class LayerTrainer:
    def __init__(self, indexer, layer_id, device):
        cfg = get_cfg()
        self.cfg = cfg
        self.layer_id = layer_id
        self.device = device
        self.home = torch.device("cpu") if cfg.offload else device
        self.group, self.tp, self.tp_rank = attn_tp()
        self.pp = pp_rank()

        self.shadow = ShadowIndexer(indexer, layer_id, self.device, tp=self.tp, tp_rank=self.tp_rank)
        sh = self.shadow
        norm_params = [sh.k_norm_weight] + ([sh.k_norm_bias] if sh.k_norm_bias is not None else [])
        groups = [
            {"params": [sh.wq_b, sh.wk, sh.weights_proj], "lr": cfg.lr, "base_lr": cfg.lr, "weight_decay": cfg.wd},
            {"params": norm_params, "lr": cfg.lr, "base_lr": cfg.lr, "weight_decay": 0.0},
        ]
        sharded_set = {sh.wq_b, sh.weights_proj}
        if sh.dims.numel() > 0:
            groups.append(
                {"params": [sh.c_q, sh.c_k], "lr": cfg.lr_center, "base_lr": cfg.lr_center, "weight_decay": 0.0}
            )
            sharded_set.add(sh.c_q)

        self.opt = torch.optim.AdamW(groups, betas=(cfg.beta1, cfg.beta2), eps=1e-8)
        self.params = [p for g in self.opt.param_groups for p in g["params"]]
        self.is_sharded = [p in sharded_set for p in self.params]
        self.grad_acc = [None] * len(self.params)
        self.step = 0
        self.n_seq = 0
        self.last_grad_norm = float("nan")
        os.makedirs(cfg.out_dir, exist_ok=True)
        if cfg.resume:
            self._load(cfg.resume)
        self._need_sync = True
        self.seq = None
        self._xbuf = None
        self._kbuf = None
        self._dkbuf = None

    def begin(self):
        if self._need_sync:
            self._sync_params()
            self._need_sync = False

    def pause(self):
        pass

    def _alloc_pinned(self, need, dim, dtype):
        try:
            return torch.empty(need, dim, dtype=dtype, pin_memory=torch.cuda.is_available())
        except RuntimeError:
            return torch.empty(need, dim, dtype=dtype)

    def x_buffer(self, total, hidden, dtype):
        need = max(total, self.cfg.max_len)
        buf = self._xbuf
        if buf is None or buf.shape[0] < total or buf.shape[1] != hidden or buf.dtype != dtype:
            buf = self._alloc_pinned(need, hidden, dtype)
            self._xbuf = buf
        return buf

    def kd_buffers(self, total, D, k_dtype, kbuf_dev):
        """返回 (K_view [total, D], dK_view [total, D])；CPU 时复用 pinned memory 避免 pageable 拷贝。"""
        if kbuf_dev.type == "cpu":
            need = max(total, self.cfg.max_len)
            if self._kbuf is None or self._kbuf.shape[0] < total or self._kbuf.dtype != k_dtype:
                self._kbuf = self._alloc_pinned(need, D, k_dtype)
            if self._dkbuf is None or self._dkbuf.shape[0] < total:
                self._dkbuf = self._alloc_pinned(need, D, torch.float32)
            dk = self._dkbuf[:total]
            dk.zero_()
            return self._kbuf[:total], dk
        return (
            torch.empty(total, D, dtype=k_dtype, device=kbuf_dev),
            torch.zeros(total, D, dtype=torch.float32, device=kbuf_dev),
        )

    def discard_sequence(self):
        st, self.seq = self.seq, None
        if st is None or isinstance(st, str):
            return
        for p in self.params:
            p.grad = None

    def _move_opt_state(self, dev):
        for st in self.opt.state.values():
            for k, v in st.items():
                if k != "step" and torch.is_tensor(v):
                    st[k] = v.to(dev, non_blocking=True)

    def sample_rows(self, T):
        lo = min(max(self.cfg.min_pos, 0), T)
        rows = torch.arange(lo, T)
        if self.cfg.row_frac < 1.0 and rows.numel() > 0:
            g = torch.Generator().manual_seed(
                self.cfg.seed * 1_000_003 + self.layer_id * 7_919 + self.n_seq
            )
            rows = rows[torch.rand(rows.numel(), generator=g) < self.cfg.row_frac]
        return rows

    def _lr_mult(self):
        s, c = self.step, self.cfg
        if c.warmup > 0 and s < c.warmup:
            return (s + 1) / c.warmup
        if c.total_steps > 0:
            prog = min(1.0, (s - c.warmup) / max(1, c.total_steps - c.warmup))
            return c.min_lr_ratio + (1 - c.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
        return 1.0

    def _sync_params(self):
        if self.tp <= 1:
            return
        src = dist.get_global_rank(self.group, 0)
        with torch.no_grad():
            for p, is_s in zip(self.params, self.is_sharded):
                if not is_s:
                    dist.broadcast(p.data, src=src, group=self.group)

    def _global_clip_grad_norm(self):
        sharded_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        rep_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for p, is_s in zip(self.params, self.is_sharded):
            g = p.grad.detach().float()
            sq = g.pow(2).sum()
            if is_s:
                sharded_sq += sq
            else:
                rep_sq += sq
        all_reduce_(sharded_sq, self.group, self.tp)
        total_norm = torch.sqrt(sharded_sq + rep_sq)
        if not torch.isfinite(total_norm):
            return float(total_norm.item())
        if self.cfg.clip > 0:
            coef = self.cfg.clip / (total_norm + 1e-6)
            if coef < 1.0:
                for p in self.params:
                    p.grad.mul_(coef)
        return float(total_norm.item())

    def _optimizer_step(self):
        for p, g in zip(self.params, self.grad_acc):
            p.grad = g.to(p.device) if g is not None else torch.zeros_like(p)
        self.grad_acc = [None] * len(self.params)
        self.last_grad_norm = self._global_clip_grad_norm()

        if not math.isfinite(self.last_grad_norm):
            if self.tp_rank == 0 and self.layer_id == 0:
                _warn_once("nan_step", f"step {self.step} grad_norm={self.last_grad_norm}，跳过 opt.step()")
            self.opt.zero_grad(set_to_none=True)
            return

        mult = self._lr_mult()
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        if self.cfg.offload:
            self._move_opt_state(self.device)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.cfg.offload:
            self._move_opt_state(self.home)
        self.step += 1
        c = self.cfg
        if c.sync_every > 0 and self.step % c.sync_every == 0:
            self._sync_params()
        if (c.save_every > 0 and self.step % c.save_every == 0) or (
            c.total_steps > 0 and self.step == c.total_steps
        ):
            self._save()

    def finish_sequence(self, ce, kl, n_rows, T, sec, mem_base, mem_peak):
        rep_idxs = [i for i, is_s in enumerate(self.is_sharded) if not is_s]
        if self.tp > 1 and rep_idxs:
            rep_grads = [
                self.params[i].grad if self.params[i].grad is not None else torch.zeros_like(self.params[i])
                for i in rep_idxs
            ]
            flat = _flatten_dense_tensors(rep_grads)
            dist.all_reduce(flat, group=self.group)
            for i, g in zip(rep_idxs, _unflatten_dense_tensors(flat, rep_grads)):
                self.params[i].grad = g
            del flat, rep_grads

        for i, p in enumerate(self.params):
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            if self.grad_acc[i] is None:
                self.grad_acc[i] = g.detach().to(self.home, copy=True)
            else:
                self.grad_acc[i].add_(g.to(self.home))
            p.grad = None

        self.n_seq += 1
        stepped = self.n_seq % self.cfg.accum == 0
        if stepped:
            self._optimizer_step()

        if self.tp_rank == 0:
            rec = {
                "layer": self.layer_id,
                "seq": self.n_seq,
                "step": self.step,
                "stepped": stepped,
                "T": T,
                "rows": n_rows,
                "ce": ce,
                "kl": kl,
                "lr": self.opt.param_groups[0]["lr"],
                "grad_norm": self.last_grad_norm if stepped else None,
                "sec": round(sec, 3),
                "mem_base_gb": round(mem_base, 3),
                "mem_peak_gb": round(mem_peak, 3),
            }
            path = os.path.join(self.cfg.out_dir, f"log_pp{self.pp:02d}.jsonl")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if self.layer_id == _LAST_TRAIN_LAYER:
                elapsed = time.time() - _SEQ_T0 if _SEQ_T0 is not None else sec
                _log(f"seq {self.n_seq} T={T} sec={elapsed:.3f}")

    def _save(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        sh = self.shadow
        sharded_keys = {"wq_b", "weights_proj", "c_q"}
        shadow_sd = {}
        for k, v in sh.state_dict().items():
            if k in sharded_keys:
                full = _gather_cat0(v, self.group, self.tp, self.tp_rank, self.device)
                if self.tp_rank == 0:
                    shadow_sd[k] = full
            elif self.tp_rank == 0:
                shadow_sd[k] = v.detach().cpu()

        raw_opt = self.opt.state_dict()
        opt_state = {}
        for idx, is_s in enumerate(self.is_sharded):
            st = raw_opt["state"].get(idx)
            if st is None:
                continue
            if not is_s:
                if self.tp_rank == 0:
                    opt_state[idx] = {
                        k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in st.items()
                    }
            else:
                merged = {}
                for k, v in st.items():
                    if k != "step" and torch.is_tensor(v):
                        full = _gather_cat0(v, self.group, self.tp, self.tp_rank, self.device)
                        if self.tp_rank == 0:
                            merged[k] = full
                    elif self.tp_rank == 0:
                        merged[k] = v.detach().cpu() if torch.is_tensor(v) else v
                if self.tp_rank == 0:
                    opt_state[idx] = merged

        if self.tp_rank != 0:
            return
        d = os.path.join(self.cfg.out_dir, "ckpt", f"step{self.step:06d}")
        os.makedirs(d, exist_ok=True)
        torch.save(
            {
                "layer_id": self.layer_id,
                "step": self.step,
                "n_seq": self.n_seq,
                "shadow": shadow_sd,
                "opt": {"state": opt_state, "param_groups": raw_opt["param_groups"]},
                "meta": {
                    "n_heads": sh.H_total,
                    "head_dim": sh.D,
                    "rope_head_dim": sh.R,
                    "is_neox_style": sh.neox,
                    "bands": self.cfg.bands,
                    "dims": sh.dims.tolist(),
                    "norm_eps": sh.norm_eps,
                    "is_rms": sh.is_rms,
                },
            },
            os.path.join(d, f"layer{self.layer_id:03d}.pt"),
        )
        _log(f"layer {self.layer_id}: saved step {self.step} -> {d}")

    def _load(self, d):
        path = os.path.join(d, f"layer{self.layer_id:03d}.pt")
        if not os.path.exists(path):
            _warn_once(("resume", self.layer_id), f"resume 目录中没有 {path}，该层从初始权重开始")
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sh = self.shadow
        h0, h1, D = sh.h_start, sh.h_end, sh.D

        sd = dict(ck["shadow"])
        if self.tp > 1:
            if "wq_b" in sd and sd["wq_b"].shape[0] == sh.H_total * D:
                sd["wq_b"] = sd["wq_b"][h0 * D : h1 * D].clone()
            if "weights_proj" in sd and sd["weights_proj"].shape[0] == sh.H_total:
                sd["weights_proj"] = sd["weights_proj"][h0:h1].clone()
            if "c_q" in sd and sd["c_q"].shape[0] == sh.H_total:
                sd["c_q"] = sd["c_q"][h0:h1].clone()
        sh.load_state_dict(sd, strict=False)

        opt_sd = ck["opt"]
        if self.tp > 1 and "state" in opt_sd:
            new_state = {}
            for idx, (p, is_s) in enumerate(zip(self.params, self.is_sharded)):
                st = opt_sd["state"].get(idx)
                if st is None:
                    continue
                if not is_s:
                    new_state[idx] = st
                else:
                    sliced = {}
                    for k, v in st.items():
                        if k != "step" and torch.is_tensor(v) and v.shape != p.shape:
                            if v.shape[0] == sh.H_total * D:
                                sliced[k] = v[h0 * D : h1 * D].clone()
                            elif v.shape[0] == sh.H_total:
                                sliced[k] = v[h0:h1].clone()
                            else:
                                sliced[k] = v
                        else:
                            sliced[k] = v
                    new_state[idx] = sliced
            opt_sd = {"state": new_state, "param_groups": opt_sd["param_groups"]}
        self.opt.load_state_dict(opt_sd)
        if self.cfg.offload:
            self._move_opt_state(self.home)
        self.step, self.n_seq = int(ck["step"]), int(ck["n_seq"])
        sh.centers_ready = True
        if self.tp_rank == 0:
            _log(f"layer {self.layer_id}: resumed from {path} (step {self.step})")


def get_trainer(indexer, layer_id, device):
    tr = _TRAINERS.get(layer_id)
    if tr is None:
        tr = LayerTrainer(indexer, layer_id, device)
        _TRAINERS[layer_id] = tr
    return tr


# =============================================================================
# FA3 softmax_lse 捕获补丁（省掉 Pass 1 主干 GEMM）
# =============================================================================
def _install_mha_lse_capture():
    """Patch DeepseekSparseAttnBackend._forward_standard_mha 以捕获 FA3 的 softmax_lse。"""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend as B

    if getattr(B, "_dsa_lse_patched", False):
        return
    B._dsa_lse_patched = True
    orig = B._forward_standard_mha

    def patched(self, q, k, v, layer, forward_batch, metadata):
        lid = int(layer.layer_id)
        if lid not in _STASH or getattr(self, "device_sm_major", 0) >= 10:
            return orig(self, q, k, v, layer, forward_batch, metadata)
        from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func as fa

        out, lse, *_ = fa(
            q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
            k=k.view(-1, layer.tp_k_head_num, layer.head_dim),
            v=v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seq_len_q,
            max_seqlen_k=metadata.max_seq_len_k,
            softmax_scale=layer.scaling,
            causal=True,
            return_softmax_lse=True,
        )
        _LSE_STASH[lid] = lse  # [Hl, Tq] fp32（自然对数底）
        return out

    B._forward_standard_mha = patched


# =============================================================================
# 一层的训练（chunked prefill）：FP8 teacher P + 1-bit pos_mask 反向 + 原地 bf16 G_full
# =============================================================================
class _SeqState:
    """一条序列在一个层上的跨块状态。"""

    def __init__(self, total, rows_cpu, K_buf, dK_buf, xbuf, dev):
        self.total = total
        self.filled = 0
        self.rows_cpu = rows_cpu
        self.K = K_buf  # [total, D] (mm_dtype, pinned CPU 或 GPU)
        self.dK = dK_buf  # [total, D] (fp32, pinned CPU 或 GPU)
        self.x = xbuf
        self.stat = torch.zeros(2, dtype=torch.float64, device=dev)  # [global ce, global kl]
        self.t_start = time.time()
        self.mem_base = _mem_now(dev)
        self.mem_peak = 0.0


def _read_seq_len(Tq):
    path = os.environ.get("INDEXER_TRAIN_SEQ_FILE")
    if path and os.path.exists(path):
        with open(path) as f:
            return int(json.load(f)["len"])
    if int(os.environ.get("INDEXER_TRAIN_PREFILL_CHUNK", "-1")) <= 0:
        return Tq
    raise RuntimeError("开启了 chunked prefill，但找不到 INDEXER_TRAIN_SEQ_FILE，无法判断序列结束位置")


def _add_grad(p, g):
    if p.grad is None:
        p.grad = g.clone()
    else:
        p.grad.add_(g)


_OUT_DTYPE_OK = None


def _mm32(a, b):
    global _OUT_DTYPE_OK
    fn = torch.bmm if a.dim() == 3 else torch.mm
    if a.dtype == torch.bfloat16:
        if _OUT_DTYPE_OK is not False:
            try:
                out = fn(a, b, out_dtype=torch.float32)
                _OUT_DTYPE_OK = True
                return out
            except (TypeError, RuntimeError):
                _OUT_DTYPE_OK = False
                _warn_once(
                    "out_dtype",
                    "当前 PyTorch 的 mm/bmm 不支持 out_dtype：bf16 模式退化为 bf16 输出再转 fp32，"
                    "主干 logits 精度会下降，建议改用 --matmul tf32",
                )
        return fn(a, b).float()
    return fn(a.float(), b.float())


def _indexer_tile(Qd_mm_2d, Kt_mm, Wc, Rc, Hi):
    A = _mm32(Qd_mm_2d, Kt_mm.t()).view(Rc, Hi, -1).clamp_min_(0)
    I = torch.bmm(Wc.unsqueeze(1), A).squeeze(1)
    return A, I


def _teacher_tile(Qm, kh, s0, s1, scale, mm, msk=None):
    Kt = kh[s0:s1].to(mm).permute(1, 2, 0)  # [Hl, Dqk, B]
    al = _mm32(Qm, Kt).mul_(scale)
    if msk is not None:
        al.masked_fill_(~msk.unsqueeze(0), float("-inf"))
    return al


def _train_chunk(mla, attn, layer_id, q, k, v, out_ref, stash, prefix, lse=None):
    """一个 prefill 块的训练。q 为当前块，k / v 覆盖绝对位置 [0, prefix+Tq)。"""
    global _SEQ_T0
    cfg = get_cfg()
    dev = q.device
    Tq = int(q.shape[0])
    end = prefix + Tq
    Hl = int(attn.tp_q_head_num)
    Dqk = int(attn.head_dim)
    qh = q.reshape(Tq, Hl, Dqk)
    kh = k.reshape(end, Hl, Dqk)
    group, tp, tp_rank = attn_tp()
    H_total = Hl * tp
    scale = float(attn.scaling)
    mm = cfg.mm_dtype
    pdt = cfg.proj_dtype
    f32 = torch.float32
    NEG = float("-inf")
    mem_on = cfg.mem_log and dev.type == "cuda"
    if mem_on:
        torch.cuda.reset_peak_memory_stats(dev)

    x, q_lora, _ = stash
    x = plain_hidden(x)
    if x.shape[0] != Tq or q_lora.shape[0] != Tq:
        raise RuntimeError(f"layer {layer_id}: indexer 输入长度 {x.shape[0]}/{q_lora.shape[0]} != 块长 {Tq}")

    tr = get_trainer(mla.indexer, layer_id, dev)

    # ---------------- 序列状态 ----------------
    if prefix == 0:
        # 本进程第一个训练层进入新序列时记录起点，供最后一个训练层打印整条序列用时。
        if layer_id == _FIRST_TRAIN_LAYER:
            _SEQ_T0 = time.time()
        if tr.seq is not None:
            _warn_once(("incomplete", layer_id), f"layer {layer_id}: 上一条序列没有走完所有块，已丢弃")
            tr.discard_sequence()
        total = _read_seq_len(Tq)
        if total < end:
            raise RuntimeError(f"layer {layer_id}: 序列总长 {total} < 已处理长度 {end}（INDEXER_TRAIN_SEQ_FILE 过期？）")
        if total < cfg.min_seq:
            tr.seq = "skip" if total > end else None
            return
        tr.begin()
        rows_cpu = tr.sample_rows(total)
        kbuf_dev = dev if cfg.kbuf_device == "cuda" else torch.device("cpu")
        K_buf, dK_buf = tr.kd_buffers(total, tr.shadow.D, mm, kbuf_dev)
        xbuf = tr.x_buffer(total, x.shape[1], x.dtype) if tp_rank == 0 else None
        tr.seq = _SeqState(total, rows_cpu, K_buf, dK_buf, xbuf, dev)
    else:
        if tr.seq == "skip":
            if end >= _read_seq_len(Tq):
                tr.seq = None
            return
        if tr.seq is None or tr.seq.filled != prefix:
            _warn_once(
                ("gap", layer_id),
                f"layer {layer_id}: 收到 prefix={prefix} 的块，但缓存只到 "
                f"{None if tr.seq is None else tr.seq.filled}（漏掉了前面的块），丢弃该序列",
            )
            if tr.seq is not None:
                tr.discard_sequence()
            return
        tr.begin()
    st = tr.seq
    sh = tr.shadow
    if end > st.total:
        raise RuntimeError(f"layer {layer_id}: 块末尾 {end} 超过序列总长 {st.total}")

    # ---------------- 1) 本块的 indexer K（直接按 mm_dtype 异步写入 pinned 缓存）；保存 x ----------------
    with torch.no_grad():
        k_pre = sh.k_normalize(F.linear(x.to(pdt), sh.wk.to(pdt)).float())
        if prefix == 0:
            sh.maybe_init_centers(q_lora, torch.arange(Tq, device=dev), k_pre, pdt)
        K_new = sh.forward_k(k_pre, torch.arange(prefix, end, device=dev)).to(st.K.dtype)
        st.K[prefix:end].copy_(K_new, non_blocking=True)
        del k_pre, K_new
    if st.x is not None:
        st.x[prefix:end].copy_(x, non_blocking=True)
    st.filled = end

    # ---------------- 2) 本块训练行的全 Triton 融合双缓冲 FlashKL ----------------
    lo_i = int(torch.searchsorted(st.rows_cpu, prefix))
    hi_i = int(torch.searchsorted(st.rows_cpu, end))
    rows_cpu_c = st.rows_cpu[lo_i:hi_i]
    Rch = rows_cpu_c.numel()
    if Rch > 0:
        _flashkl_chunk(
            st, sh, qh, kh, v, out_ref, x, q_lora, rows_cpu_c, prefix, Hl, H_total,
            scale, mm, pdt, f32, NEG, group, tp, tp_rank, layer_id, cfg, dev, lse_chunk=lse,
        )

    if mem_on:
        st.mem_peak = max(st.mem_peak, torch.cuda.max_memory_allocated(dev) / _GB)

    # ---------------- 3) 序列结束：K 侧反向 + 汇总 + optimizer ----------------
    if end == st.total:
        _finish_sequence(tr, st, sh, pdt, group, tp, tp_rank, dev, mem_on)
    else:
        tr.pause()


def _flashkl_chunk(st, sh, qh, kh, v, out_ref, x, q_lora, rows_cpu_c, prefix, Hl, H_total,
                   scale, mm, pdt, f32, NEG, group, tp, tp_rank, layer_id, cfg, dev, lse_chunk=None):
    """本块训练行对整段前缀的双缓冲异步全 Triton 融合 FlashKL。
    Pass 1：FP8 Tensor Core 计算主干 P_loc + 8 头 Indexer 前向；
    Pass 2：原地 bf16 G_full + Split-S 无原子 dQ/dW（打包 1-bit pos_mask）+ 无重算 dK。
    """
    Rch = rows_cpu_c.numel()
    rows_abs = rows_cpu_c.to(dev)
    rows_i32_all = rows_abs.to(torch.int32).contiguous()
    rows_loc = rows_abs - prefix
    b_chunk = int(rows_cpu_c[-1]) + 1
    Kd_mm = st.K[:b_chunk].to(dev, non_blocking=True).contiguous()
    dK = torch.zeros(b_chunk, sh.D, dtype=f32, device=dev)
    inv_norm = 1.0 / (st.rows_cpu.numel() * cfg.accum)
    ar = torch.arange(b_chunk, device=dev)
    Cq, Bk = cfg.q_chunk, cfg.key_block
    Hi = sh.H
    has_lse = lse_chunk is not None
    use_bf16 = mm == torch.bfloat16
    allow_tf32 = cfg.matmul == "tf32"
    use_triton = _TRITON_OK and has_lse and (qh.shape[-1] == 192) and (sh.D == 128)
    use_fp8_teacher = use_triton and use_bf16 and cfg.fp8_teacher and _fp8_supported(dev)
    zero_mm = torch.zeros((), dtype=mm, device=dev)

    # 主干前缀 K 整块一次性量化为连续 [Hl, b_pad, 192] FP8，供本 chunk 所有 q-chunk 复用
    if use_fp8_teacher:
        kh_fp8, ks_n, ks_r = _quant_fp8_192(kh[:b_chunk])
    else:
        kh_fp8 = ks_n = ks_r = None

    # W 侧：仅本地 Hi 头的 weights_proj 输出作为叶子张量（x 不进 autograd）
    x_rows = x.index_select(0, rows_loc)
    with torch.no_grad():
        w_raw = F.linear(x_rows.to(pdt), sh.weights_proj.to(pdt)).float()
    w_leaf = w_raw.requires_grad_()
    with torch.enable_grad():
        Wg = sh.scale_w(w_leaf)  # [Rch, Hi]
    Wd = Wg.detach().contiguous()
    dW = torch.zeros_like(Wd)
    ce_rows = torch.empty(Rch, dtype=f32, device=dev)
    kl_rows = torch.empty(Rch, dtype=f32, device=dev) if _TRITON_OK else None

    def _run_pass1(lo, hi):
        Rc = hi - lo
        rows_c = rows_abs[lo:hi]
        rows_i32 = rows_i32_all[lo:hi]
        min_row = int(rows_cpu_c[lo])
        b = int(rows_cpu_c[hi - 1]) + 1

        with torch.enable_grad():
            ql = q_lora.index_select(0, rows_loc[lo:hi])
            Qg = sh.forward_q(sh.project_q(ql, pdt), rows_c)  # [Rc, Hi, 128]
        Qd_mm = Qg.detach().to(mm).contiguous()
        Wc = Wd[lo:hi]
        del ql

        # bf16 打包 [I_loc, P_loc]，通信量减半
        IP = torch.empty(2, Rc, b, dtype=torch.bfloat16, device=dev)
        I_loc, P_loc = IP[0], IP[1]

        if use_triton:
            LSE_T = lse_chunk.index_select(1, rows_loc[lo:hi])  # [Hl, Rc]
            _launch_indexer_fwd(Qd_mm, Kd_mm[:b], Wc, rows_i32, I_loc, use_bf16, allow_tf32)
            if use_fp8_teacher:
                q_rows = qh.index_select(0, rows_loc[lo:hi])  # [Rc, Hl, 192]
                q_fp8, qs_n, qs_r = _quant_fp8_192(q_rows)
                del q_rows
                _launch_teacher_p_fp8(
                    q_fp8, qs_n, qs_r, kh_fp8, ks_n, ks_r, LSE_T, rows_i32, P_loc, scale, H_total
                )
                del q_fp8, qs_n, qs_r
            else:
                Qm = qh.index_select(0, rows_loc[lo:hi]).to(mm).transpose(0, 1).contiguous()
                _launch_teacher_p(Qm, kh[:b], LSE_T, rows_i32, P_loc, scale, H_total, use_bf16, allow_tf32)
                del Qm
            del LSE_T
        else:
            Qm = qh.index_select(0, rows_loc[lo:hi]).to(mm).transpose(0, 1).contiguous()
            tiles = [(s0, min(s0 + Bk, b)) for s0 in range(0, b, Bk)]
            Qd_mm_2d = Qd_mm.reshape(Rc * Hi, sh.D)
            if has_lse:
                LSE_T = lse_chunk.index_select(1, rows_loc[lo:hi])
                for s0, s1 in tiles:
                    need_mask = s1 > min_row + 1
                    msk = (ar[s0:s1].unsqueeze(0) <= rows_c.unsqueeze(1)) if need_mask else None
                    A, I = _indexer_tile(Qd_mm_2d, Kd_mm[s0:s1], Wc, Rc, Hi)
                    del A
                    I_loc[:, s0:s1] = I
                    del I
                    al = _teacher_tile(Qm, kh, s0, s1, scale, mm, msk)
                    P_loc[:, s0:s1] = torch.exp(al.sub_(LSE_T.unsqueeze(2))).sum(0).div_(H_total)
                    del al, msk
                del LSE_T
            else:
                M = torch.full((Hl, Rc), NEG, dtype=f32, device=dev)
                Dsum = torch.zeros(Hl, Rc, dtype=f32, device=dev)
                for s0, s1 in tiles:
                    need_mask = s1 > min_row + 1
                    msk = (ar[s0:s1].unsqueeze(0) <= rows_c.unsqueeze(1)) if need_mask else None
                    A, I = _indexer_tile(Qd_mm_2d, Kd_mm[s0:s1], Wc, Rc, Hi)
                    del A
                    I_loc[:, s0:s1] = I
                    del I
                    al = _teacher_tile(Qm, kh, s0, s1, scale, mm, msk)
                    M_new = torch.maximum(M, al.amax(2))
                    rho = torch.exp(M - M_new)
                    e = torch.exp(al.sub_(M_new.unsqueeze(2)))
                    Dsum.mul_(rho).add_(e.sum(2))
                    M = M_new
                    del al, e, rho, msk
                LSE_T = M + torch.log(Dsum)
                del M, Dsum
                for s0, s1 in tiles:
                    need_mask = s1 > min_row + 1
                    msk = (ar[s0:s1].unsqueeze(0) <= rows_c.unsqueeze(1)) if need_mask else None
                    al = _teacher_tile(Qm, kh, s0, s1, scale, mm, msk)
                    P_loc[:, s0:s1] = torch.exp(al.sub_(LSE_T.unsqueeze(2))).sum(0).div_(H_total)
                    del al, msk
                del LSE_T
            del Qm

        work = dist.all_reduce(IP, group=group, async_op=True) if tp > 1 else None
        return (lo, hi, Rc, rows_c, rows_i32, min_row, b, Qg, Qd_mm, Wc, IP, work)

    def _run_pass2(state):
        lo, hi, Rc, rows_c, rows_i32, min_row, b, Qg, Qd_mm, Wc, IP, work = state
        if work is not None:
            work.wait()

        if _TRITON_OK:
            _launch_fused_kl_grad(IP[0], IP[1], rows_i32, ce_rows[lo:hi], kl_rows[lo:hi], inv_norm)
            G_full = IP[0]  # [Rc, b] bf16（零额外显存）
        else:
            tail_msk = (
                (ar[min_row + 1 : b].unsqueeze(0) <= rows_c.unsqueeze(1))
                if min_row + 1 < b
                else None
            )
            I_buf = IP[0].float()
            if tail_msk is not None:
                I_buf[:, min_row + 1 :].masked_fill_(~tail_msk, NEG)
            logs = F.log_softmax(I_buf, dim=-1)
            del I_buf

            P_buf = IP[1].float()
            del IP
            if tail_msk is not None:
                logs[:, min_row + 1 :].masked_fill_(~tail_msk, 0.0)

            ce_loc = -(P_buf * logs).sum(dim=1)
            ce_rows[lo:hi] = ce_loc
            ce_sum = ce_loc.sum(dtype=torch.float64)
            st.stat[0] += ce_sum
            st.stat[1] += P_buf.mul(P_buf.clamp_min(1e-30).log()).sum(dtype=torch.float64) + ce_sum
            del ce_loc

            G_full = logs.exp_().sub_(P_buf).mul_(inv_norm)
            del P_buf
            if tail_msk is not None:
                G_full[:, min_row + 1 :].masked_fill_(~tail_msk, 0.0)
            del tail_msk

        dQ = torch.empty(Rc, Hi, sh.D, dtype=f32, device=dev)
        if use_triton:
            _launch_indexer_bwd(
                Qd_mm, Kd_mm[:b], Wc, G_full, rows_i32, dQ, dW[lo:hi], dK[:b], use_bf16, allow_tf32
            )
        else:
            Rc_Hi = Rc * Hi
            Qd_mm_2d = Qd_mm.reshape(Rc_Hi, sh.D)
            Qw_mm = (Qg.detach() * Wc.unsqueeze(-1)).reshape(Rc_Hi, sh.D).to(mm)
            dQ_2d = torch.zeros(Rc_Hi, sh.D, dtype=f32, device=dev)
            tiles = [(s0, min(s0 + Bk, b)) for s0 in range(0, b, Bk)]
            for s0, s1 in tiles:
                G_tile = G_full[:, s0:s1].float().contiguous()
                A_tile = _mm32(Qd_mm_2d, Kd_mm[s0:s1].t()).view(Rc, Hi, -1).clamp_min_(0)
                dW[lo:hi] += torch.bmm(A_tile, G_tile.unsqueeze(-1)).squeeze(-1)
                MG2 = torch.where(A_tile > 0, G_tile.to(mm).unsqueeze(1), zero_mm).view(Rc_Hi, -1)
                del A_tile, G_tile
                dQ_2d += _mm32(MG2, Kd_mm[s0:s1])
                dK[s0:s1] += _mm32(MG2.t(), Qw_mm)
                del MG2
            dQ.copy_(dQ_2d.view(Rc, Hi, sh.D).mul_(Wc.unsqueeze(-1)))
            del dQ_2d, Qw_mm

        del G_full
        if _TRITON_OK:
            del IP
        with torch.enable_grad():
            torch.autograd.backward(Qg, dQ)  # → 本地 wq_b.grad、c_q.grad
        del Qg, Qd_mm, dQ, Wc

    with torch.no_grad():
        pending = None
        for lo in range(0, Rch, Cq):
            hi = min(lo + Cq, Rch)
            cur = _run_pass1(lo, hi)  # 与 pending 的 async all_reduce 重叠
            if pending is not None:
                _run_pass2(pending)  # 与 cur 的 async all_reduce 重叠
            pending = cur
        if pending is not None:
            _run_pass2(pending)

        del kh_fp8, ks_n, ks_r

        if _TRITON_OK:
            st.stat[0] += ce_rows.sum(dtype=torch.float64)
            st.stat[1] += kl_rows.sum(dtype=torch.float64)

        # 前缀 key 的本地头梯度份额累加到跨块缓存（CPU 时复用全局 pinned 缓冲做 DMA 拷贝）
        if st.dK.device != dev:
            stage = _get_dk_stage(b_chunk, sh.D)
            stage.copy_(dK)
            st.dK[:b_chunk].add_(stage)
        else:
            st.dK[:b_chunk].add_(dK)
        del dK

    # W 侧反传：本地 Hi 头的 weights_proj.grad 已完整
    with torch.enable_grad():
        torch.autograd.backward(Wg, dW)
    _add_grad(sh.weights_proj, w_leaf.grad.t().to(f32) @ x_rows.float())
    del Wg, Wd, dW, w_leaf, x_rows, Kd_mm, ce_rows, kl_rows, rows_i32_all


def _finish_sequence(tr, st, sh, pdt, group, tp, tp_rank, dev, mem_on, chunk=8192):
    """序列最后一块之后：整条 dK 1 次 TP all-reduce；rank0 用缓存的 x 分块反传 K 侧；汇总统计并交给 finish_sequence。"""
    dK_all = st.dK.to(dev, non_blocking=True)
    all_reduce_(dK_all, group, tp)  # 整条序列 1 次通信（128K×128 fp32 仅 64MB）
    if tp_rank == 0:
        for a in range(0, st.total, chunk):
            b = min(a + chunk, st.total)
            g = dK_all[a:b]
            xa = st.x[a:b].to(dev, non_blocking=True)
            with torch.no_grad():
                leaf = F.linear(xa.to(pdt), sh.wk.to(pdt)).float()
            leaf.requires_grad_()
            with torch.enable_grad():
                Kg = sh.forward_k(sh.k_normalize(leaf), torch.arange(a, b, device=dev))
                torch.autograd.backward(Kg, g)
            _add_grad(sh.wk, leaf.grad.t() @ xa.float())
            del xa, leaf, Kg
    del dK_all
    if mem_on:
        st.mem_peak = max(st.mem_peak, torch.cuda.max_memory_allocated(dev) / _GB)

    s = st.stat.tolist()
    R = st.rows_cpu.numel()
    if R == 0:
        tr.discard_sequence()
        return
    tr.seq = None
    tr.finish_sequence(
        ce=s[0] / R,
        kl=s[1] / R,
        n_rows=R,
        T=st.total,
        sec=time.time() - st.t_start,
        mem_base=st.mem_base,
        mem_peak=st.mem_peak,
    )


# =============================================================================
# hook 入口
# =============================================================================
def _in_dummy_run():
    try:
        from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run

        return bool(get_in_autotune_dummy_run())
    except Exception:
        return False


def _fb_from(args, kwargs):
    return args[3] if len(args) > 3 else kwargs.get("forward_batch")


def _prefix_len(fb, positions, Tq):
    pl = getattr(fb, "extend_prefix_lens_cpu", None)
    if pl is not None and len(pl) == 1:
        return int(pl[0])
    if positions is not None and positions.numel() == Tq:
        return int(positions.reshape(-1)[0].item())
    return None


def on_indexer_pre(layer_id, args, kwargs):
    names = ("x", "q_lora", "positions", "forward_batch", "layer_id")
    vals = dict(zip(names, args))
    vals.update(kwargs)
    fb = vals.get("forward_batch")
    if fb is None or not is_plain_extend(fb) or _in_dummy_run():
        return None
    lid = int(vals.get("layer_id", layer_id))
    if lid in _STASH:
        _warn_once(("stale", lid), f"layer {lid}: 上一次截获未被 attn_mha 消费，已丢弃")
    _STASH[lid] = (vals["x"], vals["q_lora"], vals.get("positions"))
    return None


def on_mqa_pre(layer_id, args, kwargs):
    fb = _fb_from(args, kwargs)
    if fb is None or not is_plain_extend(fb) or _in_dummy_run():
        return None
    if layer_id in _STASH:
        _STASH.pop(layer_id, None)
        _LSE_STASH.pop(layer_id, None)
        raise RuntimeError(
            f"layer {layer_id}: prefill 走了稀疏 MLA 路径（attn_mqa），而不是 MHA one-shot。"
            "请确认 SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD >= 序列长度、"
            "未开 CUDA graph / prefill CP / hisparse，且序列长度 <= SGLANG_MAX_KV_CHUNK_CAPACITY。"
        )
    return None


def on_attention_mha(mla, attn, layer_id, args, kwargs, output):
    """attn_mha 的 forward-hook：主干 dense 注意力已算完；截获 q/k 与 FA3 lse 训练 indexer，不修改输出。"""
    stash = _STASH.pop(layer_id, None)
    lse = _LSE_STASH.pop(layer_id, None)
    if stash is None:
        return None
    fb = _fb_from(args, kwargs)
    if fb is None or not is_plain_extend(fb) or _in_dummy_run():
        return None
    bs = getattr(fb, "batch_size", None)
    if bs is not None and int(bs) != 1:
        _warn_once("bs", f"batch_size={bs}，跳过训练（请设置 --max-running-requests 1）")
        return None
    q, k = args[0], args[1]
    v = args[2] if len(args) > 2 else kwargs.get("v")
    Tq = int(q.shape[0])
    if Tq == 0:
        return None
    positions = stash[2] if stash[2] is not None else getattr(fb, "positions", None)
    prefix = _prefix_len(fb, positions, Tq)
    if prefix is None:
        _warn_once(("prefix", layer_id), f"layer {layer_id}: 无法确定 prefix 长度，跳过")
        return None
    if int(k.shape[0]) != prefix + Tq:
        raise RuntimeError(
            f"layer {layer_id}: attn_mha 的 k 长度 {k.shape[0]} != prefix {prefix} + 块长 {Tq}："
            "没有走 MHA one-shot 的整段前缀路径，无法得到完整的主干概率"
        )
    cfg = get_cfg()
    if cfg.check and _CHECKED.get(layer_id, 0) < 2 and positions is not None:
        pos = positions.reshape(-1)
        if int(pos[0].item()) != prefix or int(pos[-1].item()) != prefix + Tq - 1:
            raise RuntimeError(f"layer {layer_id}: positions 与 prefix={prefix} 不连续")
    for name, t in (("q", q), ("k", k)):
        if t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise RuntimeError(
                f"attn_mha 输入 {name} 的 dtype 是 {t.dtype}：backend 把 q/k 量化成了 FP8，"
                "无法还原主干概率；请改用 --kv-cache-dtype auto"
            )
    H, D = int(attn.tp_q_head_num), int(attn.head_dim)
    if q.numel() != Tq * H * D or k.numel() != (prefix + Tq) * H * D:
        raise RuntimeError(
            f"layer {layer_id}: q/k 形状 {tuple(q.shape)}/{tuple(k.shape)} 与 "
            f"[Tq={Tq} / prefix+Tq={prefix + Tq}, H={H}, {D}] 不一致"
        )
    if lse is not None and tuple(lse.shape) != (H, Tq):
        _warn_once(
            ("lse_shape", layer_id),
            f"layer {layer_id}: 捕获的 FA3 lse 形状 {tuple(lse.shape)} != 期望 {(H, Tq)}，回退到在线计算 LSE_T",
        )
        lse = None
    out_ref = output[0] if isinstance(output, (tuple, list)) else output

    tf32 = cfg.matmul == "tf32"
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32 or prev
        with torch.inference_mode(False):
            _train_chunk(mla, attn, layer_id, q, k, v, out_ref, stash, prefix, lse=lse)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    return None


_ORIG_FORWARD_INDEXER_FOR_MHA = None


def _install_indexer_skip_for_mha():
    """训练期在 dense-MHA prefill 里短路模型自带 indexer。

    MHA one-shot 路径完全不消费 topk_indices；模型 indexer 在这里唯一的作用是写
    indexer K cache 供后续 decode 用。训练本身用 shadow 权重从 x 重算 K，既不需要
    topk，也不需要这份 cache。于是把 forward_dsa_indexer_for_mha 换成“只 stash、
    不计算”的版本，省掉 mqa_logits / topk / index-k cache 的写入与回读。
    decode / MTP 种子 / 非训练层仍然走原函数。
    """
    global _ORIG_FORWARD_INDEXER_FOR_MHA
    if _ORIG_FORWARD_INDEXER_FOR_MHA is not None:
        return
    try:
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mha as _fmha,
        )
    except Exception as exc:  # pragma: no cover - 只在 sglang 结构变化时触发
        _warn_once("skip_indexer_import", f"导入 forward_mha 失败，跳过模型 indexer 未生效: {exc}")
        return

    _ORIG_FORWARD_INDEXER_FOR_MHA = _fmha.forward_dsa_indexer_for_mha

    def _forward_indexer_for_mha(
        run_indexer=None, *, hidden_states, q_lora, positions, forward_batch
    ):
        cfg = get_cfg()
        mla = getattr(run_indexer, "__self__", None)
        lid = int(getattr(mla, "layer_id", -1))
        spec = getattr(forward_batch, "spec_info", None)
        seed = getattr(spec, "dsa_seed_topk_capture", None) if spec is not None else None
        if (
            seed is None  # 有 MTP 种子捕获时必须走原路径
            and cfg.train
            and cfg.skip_model_indexer
            and is_plain_extend(forward_batch)
        ):
            # index-K cache 已在 KV pool 里全部按 0 行分配（见 dsa_indexer_train），
            # 所以这里任何一层都不能再落到原 indexer 上。
            if _in_dummy_run():
                return None
            if cfg.layer_ok(lid):
                if lid in _STASH:
                    _warn_once(("stale", lid), f"layer {lid}: 上一次截获未被 attn_mha 消费，已丢弃")
                _STASH[lid] = (hidden_states, q_lora, positions)
            return None
        return _ORIG_FORWARD_INDEXER_FOR_MHA(
            run_indexer,
            hidden_states=hidden_states,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
        )

    _fmha.forward_dsa_indexer_for_mha = _forward_indexer_for_mha
    # ROCm 变体在模块顶层按值 import 了这个符号，需要一并替换。
    try:
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mha_rocm as _fmha_rocm,
        )

        _fmha_rocm.forward_dsa_indexer_for_mha = _forward_indexer_for_mha
    except Exception:
        pass


def install_on_mla(mla):
    """在一个 DeepseekV2AttentionMLA 实例上注册 hook（模型构建时调用）。"""
    global _FIRST_TRAIN_LAYER, _LAST_TRAIN_LAYER
    if getattr(mla, "_dsa_train_installed", False):
        return
    mla._dsa_train_installed = True
    cfg = get_cfg()
    layer_id = int(getattr(mla, "layer_id", -1))
    if not cfg.train:
        return
    attn_mha = getattr(mla, "attn_mha", None)
    attn_mqa = getattr(mla, "attn_mqa", None)
    indexer = getattr(mla, "indexer", None)
    if indexer is None or attn_mha is None or not cfg.layer_ok(layer_id):
        _log(
            f"layer {layer_id}: 不训练（indexer={indexer is not None} "
            f"attn_mha={attn_mha is not None} selected={cfg.layer_ok(layer_id)}）"
        )
        return

    _install_mha_lse_capture()
    if cfg.skip_model_indexer:
        _install_indexer_skip_for_mha()
    # NextN/MTP 层不参与 prefill，不纳入序列用时的首/末层统计。
    if not getattr(mla, "is_nextn", False):
        if _FIRST_TRAIN_LAYER is None or layer_id < _FIRST_TRAIN_LAYER:
            _FIRST_TRAIN_LAYER = layer_id
        if _LAST_TRAIN_LAYER is None or layer_id > _LAST_TRAIN_LAYER:
            _LAST_TRAIN_LAYER = layer_id
    indexer.register_forward_pre_hook(
        lambda m, a, k: on_indexer_pre(layer_id, a, k), with_kwargs=True
    )
    attn_mha.register_forward_hook(
        lambda m, a, k, o: on_attention_mha(mla, m, layer_id, a, k, o), with_kwargs=True
    )
    if attn_mqa is not None:
        attn_mqa.register_forward_pre_hook(
            lambda m, a, k: on_mqa_pre(layer_id, a, k), with_kwargs=True
        )