#!/usr/bin/env python3
"""Standalone PyTorch GPU benchmark: wall-clock time vs. test MMD^2 on 256-qubit 2D Ising.

Reproduces the 256-qubit periodic 16x16 Ising lattice benchmark from the paper
("Statistical and numerical precision for scaling classical IQP training on GPUs"), Fig. 7,
with zero external repository dependencies (PyTorch + NumPy, plus NVIDIA
Transformer Engine for native FP8/NVFP4 Tensor Core GEMMs on H100/GB200).

Each training step computes the two dominant dense GEMMs:
  Forward : phi    = C_sign @ W.T        [(S, m) @ (m, R) -> (S, R)]
  Backward: grad_W = dphi.T @ C_sign     [(R, S) @ (S, m) -> (R, m)]
where C_sign has exact +-1 entries and m = 32,896 (complete 2-local, exact
multiple of 32). All precision arms share identical training/test datasets,
initial parameters theta_0 ~ N(0, 1/m), per-step reference samples Z_t and
observables A_t, and a shared fp32 held-out evaluation bank. Evaluation time is
excluded from elapsed_train_s.

Recommended runs on H100 and GB200:
  # Verify analytical gradients against torch.autograd and run a quick smoke test
  python bench_time_vs_loss.py --verify
  python bench_time_vs_loss.py --smoke

  # H100 run (fp32, bf16, fp16, fp16_fp8; constant + cosine LR; 5 seeds)
  python bench_time_vs_loss.py \
      --precisions fp32 bf16 fp16 fp16_fp8 \
      --schedules constant cosine \
      --seeds 0 1 2 3 4 \
      --steps 16000 --eval-every 250 \
      --out results_h100_ising256.csv

  # GB200 run (adds native Blackwell NVFP4 backward via Transformer Engine)
  python bench_time_vs_loss.py \
      --precisions fp32 bf16 fp16 fp16_fp8 fp16_nvfp4 \
      --schedules constant cosine \
      --seeds 0 1 2 3 4 \
      --steps 16000 --eval-every 250 \
      --out results_gb200_ising256.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Optional NVIDIA Transformer Engine (native FP8 on H100/GB200, native NVFP4 on GB200)
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format as TEFormat
except Exception:
    te = None
    TEFormat = None

# ---------------------------------------------------------------------------
# Paper constants for the 256-qubit periodic 16x16 Ising lattice
# (matches experiments/precision_scaled/data.py bit-for-bit)
# ---------------------------------------------------------------------------
TEMPERATURE = 3.0
COUPLING_SEED = 666
COUPLING_SCALE = 0.6194
CHAINS = 1000
BURN_IN = 3000
THIN = 20

EVAL_MASK_SEED = 424242
EVAL_Z_SEED = 424243

CSV_COLUMNS = (
    "gpu_name",
    "precision",
    "backend",
    "schedule",
    "lr",
    "seed",
    "n_qubits",
    "n_generators",
    "N",
    "S",
    "R",
    "C_est",
    "step",
    "elapsed_train_s",
    "step_ms_median",
    "train_mmd2",
    "test_mmd2",
    "test_mmd2_over_res",
    "stat_resolution",
    "peak_mem_gib",
)

PROFILE_COLUMNS = (
    "gpu_name",
    "precision",
    "backend",
    "n_qubits",
    "n_generators",
    "S",
    "R",
    "total_ms",
    "draw_and_targets_ms",
    "parity_prep_ms",
    "fwd_gemm_ms",
    "elem_stats_ms",
    "bwd_gemm_ms",
    "grad_reduce_adam_ms",
    "peak_mem_gib",
)


# ---------------------------------------------------------------------------
# 1. Dataset generation: periodic L x L Ising lattice (exact paper recipe)
# ---------------------------------------------------------------------------
def ising_couplings(L: int) -> np.ndarray:
    """Symmetric bond strengths K = COUPLING_SCALE * (J + J^T) on periodic L x L lattice."""
    n = L * L
    adj = np.zeros((n, n), dtype=np.float64)
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for j in (r * L + (c + 1) % L, ((r + 1) % L) * L + c):
                adj[i, j] = adj[j, i] = 1.0
    J = adj * np.random.default_rng(COUPLING_SEED).uniform(0.0, 2.0, (n, n))
    return COUPLING_SCALE * (J + J.T)


def generate_ising_dataset(
    L: int,
    n_train: int,
    n_test: int,
    data_seed: int | None = None,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (or load cached) train/test 0-1 bit arrays via checkerboard Metropolis."""
    seed = L if data_seed is None else data_seed
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"ising_L{L}_N{n_train}_T{n_test}_seed{seed}.npz"
        if cache_path.exists():
            d = np.load(cache_path)
            return d["train"].astype(np.uint8), d["test"].astype(np.uint8)

    total = n_train + n_test
    rng = np.random.default_rng(seed)
    K = ising_couplings(L)
    n = L * L
    colour = np.array([(i // L + i % L) % 2 for i in range(n)])
    spins = rng.choice([-1.0, 1.0], (CHAINS, n))
    out = []
    sweeps = BURN_IN + THIN * -(-total // CHAINS)
    for sweep in range(sweeps):
        for parity in (0, 1):
            sites = colour == parity
            field = spins @ K
            delta = 2.0 * spins[:, sites] * field[:, sites]
            accept = rng.random(delta.shape) < np.exp(-np.clip(delta, 0.0, None) / TEMPERATURE)
            spins[:, sites] = np.where(accept, -spins[:, sites], spins[:, sites])
        if sweep >= BURN_IN and (sweep - BURN_IN) % THIN == 0:
            flip = rng.random(CHAINS) < 0.5
            out.append(np.where(flip[:, None], -spins, spins))
    rows = ((1.0 - np.concatenate(out)[:total]) // 2).astype(np.uint8)
    train, test = rows[:n_train], rows[n_train:total]

    if cache_dir is not None:
        np.savez(cache_path, train=train, test=test)
    return train, test


# ---------------------------------------------------------------------------
# 2. Gaussian kernel, sampling rank C, and statistical resolution
# ---------------------------------------------------------------------------
def sample_nonidentity_gaussian_masks(
    count: int,
    n_qubits: int,
    mean_weight: float,
    device: torch.device,
    gen: torch.Generator,
) -> torch.Tensor:
    """Draw `count` non-identity binary masks with independent inclusion prob p = mean_weight / n."""
    p = mean_weight / n_qubits
    masks = (torch.rand((count, n_qubits), device=device, generator=gen) < p)
    zero = ~masks.any(dim=1)
    while zero.any():
        k = int(zero.sum().item())
        repl = (torch.rand((k, n_qubits), device=device, generator=gen) < p)
        masks[zero] = repl
        zero = ~masks.any(dim=1)
    return masks.to(torch.uint8)


@torch.no_grad()
def compute_data_scales(
    x_train: torch.Tensor,
    mean_weight: float,
    device: torch.device,
    rank_seed: int = 40000,
) -> tuple[float, float, float]:
    """Compute exact centered Gram denominator, sampling rank C, and statistical resolution.

    Returns (C_est, stat_resolution, non_identity_mass).
    Matches Eq. (8) and Eq. (10)-(11) of the paper.
    """
    N, n = x_train.shape
    p = mean_weight / n
    non_id_mass = 1.0 - (1.0 - p) ** n
    # For Gaussian bit-string kernel, K(x, y) = (1 - 2p)^{d_H(x, y)}
    # d_H(x, y) = ||x||_1 + ||y||_1 - 2 x.y
    r_base = 1.0 - 2.0 * p
    xf = x_train.to(device=device, dtype=torch.float32)
    row_sum = xf.sum(dim=1)
    # Compute K in blocks to keep peak memory small even for large N
    row_means = torch.zeros(N, device=device, dtype=torch.float64)
    k_sq_sum = 0.0
    diag_sum = float(N)
    blk = 1024
    for i in range(0, N, blk):
        xb = xf[i : i + blk]
        sb = row_sum[i : i + blk]
        hd = sb[:, None] + row_sum[None, :] - 2.0 * (xb @ xf.T)
        kb = torch.pow(r_base, hd.clamp_(min=0.0)).to(torch.float64)
        row_means[i : i + blk] = kb.mean(dim=1)
        k_sq_sum += float((kb * kb).sum().item())
    total_mean = float(row_means.mean().item())
    k_bar_offdiag = (total_mean * N * N - diag_sum) / (N * (N - 1))
    stat_resolution = (1.0 - k_bar_offdiag) / N

    # Centered Gram Frobenius norm: ||H K H||_F^2 = sum K^2 - (2/N) sum_i (sum_j K_ij)^2 + (sum K)^2 / N^2
    # Divide by (1 - P(0))^2 because tilde{K} is conditioned on a != 0.
    frob_sq_k = k_sq_sum - 2.0 * N * float((row_means * row_means).sum().item()) + (N * total_mean) ** 2
    denom = (frob_sq_k / (non_id_mass**2)) / (N * N)

    # Estimate numerator E[(1 - t_a^2)^2] until relative standard error < 1%
    gen = torch.Generator(device=device)
    gen.manual_seed(rank_seed)
    vals = []
    for _ in range(16):
        a = sample_nonidentity_gaussian_masks(512, n, mean_weight, device, gen).to(torch.float32)
        par = 1.0 - 2.0 * torch.remainder(xf @ a.T, 2.0)
        t_a = par.mean(dim=0, dtype=torch.float64)
        v = (1.0 - t_a * t_a) ** 2
        vals.append(v)
        all_v = torch.cat(vals)
        mean_v = float(all_v.mean().item())
        se_v = float(all_v.std(unbiased=True).item()) / math.sqrt(len(all_v))
        if mean_v > 0.0 and se_v / mean_v < 0.01:
            break
    num = float(torch.cat(vals).mean().item())
    C_est = max(2.0, num / denom - 1.0)
    return C_est, stat_resolution, non_id_mass


# ---------------------------------------------------------------------------
# 3. Complete 2-local generator index pairs (m = n + n*(n-1)/2)
# ---------------------------------------------------------------------------
def two_local_pairs(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return index tensors (pair_i, pair_j, m) for all 1-local + 2-local generators."""
    idx = torch.triu_indices(n, n, offset=1, device=device)
    pair_i, pair_j = idx[0], idx[1]
    m = n + pair_i.numel()
    return pair_i, pair_j, m


def build_parity_signs(
    z_bits: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact +-1 generator parity signs C_sign of shape (S, m) from bits Z (S, n)."""
    S, n = z_bits.shape
    m = n + pair_i.numel()
    if out is None or out.shape != (S, m) or out.dtype != dtype:
        out = torch.empty((S, m), device=z_bits.device, dtype=dtype)
    s1 = 1.0 - 2.0 * z_bits.to(dtype)
    out[:, :n] = s1
    torch.mul(s1[:, pair_i], s1[:, pair_j], out=out[:, n:])
    return out


def build_flip_mask(
    a_bits: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 0/1 odd-overlap flip indicators F of shape (R, m) from masks A (R, n)."""
    R, n = a_bits.shape
    m = n + pair_i.numel()
    if out is None or out.shape != (R, m) or out.dtype != dtype:
        out = torch.empty((R, m), device=a_bits.device, dtype=dtype)
    out[:, :n] = a_bits
    out[:, n:] = torch.bitwise_xor(a_bits[:, pair_i], a_bits[:, pair_j])
    return out


# ---------------------------------------------------------------------------
# 4. Low-precision backward GEMM backends (FP32, BF16, FP16, FP8, NVFP4)
# ---------------------------------------------------------------------------
def _pad_multiple(x: torch.Tensor, mult: int, dims: tuple[int, ...]) -> torch.Tensor:
    """Zero-pad tensor along specified dims to multiples of `mult`."""
    shape = list(x.shape)
    need = False
    for d in dims:
        rem = shape[d] % mult
        if rem != 0:
            shape[d] += mult - rem
            need = True
    if not need:
        return x.contiguous()
    out = torch.zeros(shape, dtype=x.dtype, device=x.device)
    slices = tuple(slice(0, s) for s in x.shape)
    out[slices] = x
    return out


def _emulate_nvfp4_block16(x: torch.Tensor) -> torch.Tensor:
    """Software NVFP4 two-level scaling (FP32 tensor scale + E4M3 block-16 scale + E2M1).

    Matches NVIDIA's Blackwell NVFP4 specification. Used only when --emulate-nvfp4
    is passed (for CPU/non-Blackwell fidelity verification).
    """
    orig_shape = x.shape
    xf = x.float()
    tensor_amax = xf.abs().amax().clamp(min=1e-30)
    # Level 1: global FP32 tensor scale mapping tensor_amax -> 448.0 * 6.0 (max E4M3 * max E2M1)
    global_scale = tensor_amax / (448.0 * 6.0)
    x_scaled = xf / global_scale

    x_pad = _pad_multiple(x_scaled, 16, (-1,))
    blk = x_pad.reshape(*x_pad.shape[:-1], -1, 16)
    blk_amax = blk.abs().amax(dim=-1, keepdim=True)
    # Level 2: per-block-16 E4M3 scale (representable range up to 448.0)
    raw_blk_scale = (blk_amax / 6.0).clamp(max=448.0)
    if hasattr(torch, "float8_e4m3fn"):
        blk_scale = raw_blk_scale.to(torch.float8_e4m3fn).float()
    else:
        blk_scale = raw_blk_scale
    safe_scale = torch.where(blk_scale > 0.0, blk_scale, torch.ones_like(blk_scale))
    q = torch.where(blk_scale > 0.0, blk / safe_scale, torch.zeros_like(blk))
    sign = torch.sign(q)
    aq = q.abs()
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
    idx = (aq.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    q_round = sign * grid[idx]
    out = (q_round * blk_scale).reshape(x_pad.shape) * global_scale
    return out[..., : orig_shape[-1]]


class BackwardGemmBackend:
    """Executes grad_W = dphi.T @ C_sign of shape (R, S) @ (S, m) -> (R, m)."""

    def __init__(
        self,
        precision: str,
        S: int,
        m: int,
        device: torch.device,
        emulate_nvfp4: bool = False,
        nvfp4_rht: bool = False,
    ) -> None:
        self.precision = precision
        self.device = device
        self.emulate_nvfp4 = emulate_nvfp4
        self.backend_label = precision
        self.te_linear = None
        self.te_recipe = None
        self.pad_mult = 1

        if precision == "fp32":
            self.backend_label = "torch_fp32_ieee"
        elif precision == "tf32":
            self.backend_label = "torch_tf32"
        elif precision == "bf16":
            self.backend_label = "torch_bf16"
        elif precision == "fp16":
            self.backend_label = "torch_fp16_scaled"
        elif precision == "fp16_fp8":
            self.pad_mult = 16
            if device.type == "cuda" and te is not None:
                from transformer_engine.common.recipe import Float8CurrentScaling
                self.te_recipe = Float8CurrentScaling(fp8_format=TEFormat.HYBRID)
                S_pad = ((S + 15) // 16) * 16
                m_pad = ((m + 15) // 16) * 16
                self.te_linear = te.Linear(
                    S_pad, m_pad, bias=False, params_dtype=torch.bfloat16, device=device
                )
                self.backend_label = "te_fp8_current_scaling"
            elif device.type == "cuda" and hasattr(torch, "_scaled_mm"):
                self.backend_label = "torch_scaled_mm_fp8"
            else:
                raise RuntimeError(
                    "fp16_fp8 requires CUDA (H100/GB200) with Transformer Engine or torch._scaled_mm."
                )
        elif precision in ("fp16_nvfp4", "bf16_nvfp4"):
            self.pad_mult = 32
            if emulate_nvfp4:
                self.backend_label = "emulated_nvfp4_block16"
            elif device.type == "cuda" and te is not None and getattr(te, "is_nvfp4_available", lambda: False)():
                from transformer_engine.common.recipe import NVFP4BlockScaling
                self.te_recipe = NVFP4BlockScaling(
                    fp4_format=TEFormat.E2M1,
                    disable_rht=not nvfp4_rht,
                    disable_2d_quantization=True,
                )
                S_pad = ((S + 31) // 32) * 32
                m_pad = ((m + 31) // 32) * 32
                self.te_linear = te.Linear(
                    S_pad, m_pad, bias=False, params_dtype=torch.bfloat16, device=device
                )
                self.backend_label = (
                    "te_nvfp4_rht" if nvfp4_rht else "te_nvfp4_block16"
                )
            else:
                raise RuntimeError(
                    f"{precision} requires a Blackwell GPU (GB200/B200, sm_100+) with "
                    "NVIDIA Transformer Engine NVFP4 support (or pass --emulate-nvfp4 for software emulation)."
                )
        else:
            raise ValueError(f"Unknown precision: {precision}")

    @torch.no_grad()
    def __call__(self, dphi: torch.Tensor, c_sign: torch.Tensor) -> torch.Tensor:
        """Compute grad_W = dphi.T @ c_sign, returned in fp32 of shape (R, m)."""
        R, S = dphi.shape[1], dphi.shape[0]
        m = c_sign.shape[1]

        if self.precision in ("fp32", "tf32"):
            return torch.matmul(dphi.T.float(), c_sign.float())

        if self.precision == "bf16":
            return torch.matmul(dphi.T.to(torch.bfloat16), c_sign.to(torch.bfloat16)).float()

        if self.precision == "fp16":
            # Power-of-two dynamic scaling prevents both fp16 subnormal underflow on tiny
            # gradients AND fp16 output overflow when summing S terms (max fp16 = 65504).
            amax = dphi.abs().amax().clamp(min=1e-30)
            target_amax = min(16.0, 16384.0 / max(S, 1))
            exp = torch.floor(torch.log2(target_amax / amax))
            scale = torch.pow(2.0, exp)
            dphi_scaled = (dphi * scale).to(torch.float16)
            out = torch.matmul(dphi_scaled.T, c_sign.to(torch.float16)).float()
            return out / scale

        if self.precision == "fp16_fp8" and self.te_linear is None:
            # Native PyTorch FP8 tensor-core GEMM via torch._scaled_mm (H100 / GB200).
            # Cast c_sign directly to fp8 before padding/transposing to avoid 4x fp32 traffic.
            dphi_t = _pad_multiple(dphi.T.float(), 16, (0, 1))
            amax_a = dphi_t.abs().amax().clamp(min=1e-30)
            scale_a = amax_a / 448.0
            a_fp8 = (dphi_t / scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            scale_b = torch.ones(1, device=self.device, dtype=torch.float32)
            # torch._scaled_mm requires second operand column-major (transposed contiguous)
            cs_fp8 = _pad_multiple(c_sign.to(torch.float8_e4m3fn), 16, (0, 1))
            b_fp8 = cs_fp8.T.contiguous().T
            out = torch._scaled_mm(
                a_fp8, b_fp8, scale_a=scale_a.reshape(1), scale_b=scale_b, out_dtype=torch.float32
            )
            return out[:R, :m]

        if self.precision in ("fp16_nvfp4", "bf16_nvfp4") and self.emulate_nvfp4:
            # Quantize dphi.T along reduction axis S in blocks of 16; C_sign is exact +-1 in E2M1
            dphi_q = _emulate_nvfp4_block16(dphi.T)
            return torch.matmul(dphi_q, c_sign.float())

        # Native Transformer Engine path (FP8 on H100/GB200, NVFP4 on GB200)
        # Power-of-two rescaling places amax(dphi) in [0.5, 1.0] (exact exponent shift, zero rounding)
        # so tiny 1/(S*R) phase gradients never underflow before entering TE's quantizer.
        amax = dphi.abs().amax().clamp(min=1e-30)
        pow2_scale = torch.pow(2.0, torch.floor(torch.log2(1.0 / amax)))
        dphi_t = _pad_multiple((dphi * pow2_scale).T.to(torch.bfloat16), self.pad_mult, (0, 1))
        cs_t = _pad_multiple(c_sign.T.to(torch.bfloat16), self.pad_mult, (0, 1))
        self.te_linear.weight.data = cs_t
        with te.autocast(enabled=True, recipe=self.te_recipe):
            out = self.te_linear(dphi_t)
        return out[:R, :m].float() / pow2_scale


# ---------------------------------------------------------------------------
# 5. Core training step & held-out evaluation
# ---------------------------------------------------------------------------
def forward_dtype(precision: str) -> torch.dtype:
    if precision in ("fp32", "tf32"):
        return torch.float32
    if precision in ("bf16", "bf16_nvfp4"):
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def target_moments_gpu(x_bits: torch.Tensor, a_bits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased empirical target moments (t_a, t_a_sq) in fp32 for masks A (R, n)."""
    N = x_bits.shape[0]
    par = 1.0 - 2.0 * torch.remainder(torch.matmul(x_bits.float(), a_bits.float().T), 2.0)
    s = par.sum(dim=0, dtype=torch.float32)
    t_mean = s / N
    t_sq = (s * s - N) / (N * (N - 1))
    return t_mean, t_sq


@torch.no_grad()
def evaluate_mmd2(
    theta: torch.Tensor,
    x_eval: torch.Tensor,
    eval_masks: torch.Tensor,
    eval_z: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    non_id_mass: float,
    chunk_s: int = 1024,
) -> float:
    """Shared fp32 unbiased MMD^2 evaluation on fixed (eval_masks, eval_z)."""
    R_eval = eval_masks.shape[0]
    S_eval = eval_z.shape[0]
    t_mean, t_sq = target_moments_gpu(x_eval, eval_masks)
    F_eval = build_flip_mask(eval_masks, pair_i, pair_j, torch.float32)
    W_eval = (-2.0 * theta.float()).unsqueeze(0) * F_eval  # (R_eval, m)

    s_sum = torch.zeros(R_eval, device=theta.device, dtype=torch.float64)
    sq_sum = torch.zeros(R_eval, device=theta.device, dtype=torch.float64)
    for i in range(0, S_eval, chunk_s):
        zb = eval_z[i : i + chunk_s]
        c_sign = build_parity_signs(zb, pair_i, pair_j, torch.float32)
        phi = torch.matmul(c_sign, W_eval.T)
        v = torch.cos(phi).to(torch.float64)
        s_sum += v.sum(dim=0)
        sq_sum += (v * v).sum(dim=0)

    mu_hat = s_sum / S_eval
    mu_sq_hat = (s_sum * s_sum - sq_sum) / (S_eval * (S_eval - 1))
    per_mask = mu_sq_hat - 2.0 * mu_hat * t_mean.to(torch.float64) + t_sq.to(torch.float64)
    return float((non_id_mass * per_mask.mean()).item())


class AdamFP64:
    """Minimal exact fp64 Adam optimizer (matches paper's fp64 master parameters)."""

    def __init__(self, params: torch.Tensor, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8) -> None:
        self.params = params  # fp64 on device
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.m = torch.zeros_like(params)
        self.v = torch.zeros_like(params)
        self.t = 0

    @torch.no_grad()
    def step(self, grad: torch.Tensor, lr: float) -> None:
        self.t += 1
        g = grad.to(torch.float64)
        self.m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
        self.v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
        m_hat = self.m / (1.0 - self.b1**self.t)
        v_hat = self.v / (1.0 - self.b2**self.t)
        self.params.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-lr)


def lr_at_step(step: int, total_steps: int, base_lr: float, schedule: str) -> float:
    if schedule == "constant":
        return base_lr
    if schedule == "cosine":
        frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
        return 0.5 * base_lr * (1.0 + math.cos(math.pi * frac))
    raise ValueError(f"Unknown schedule: {schedule}")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def train_step(
    theta: torch.Tensor,
    x_train: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    S: int,
    R: int,
    n_qubits: int,
    mean_weight: float,
    non_id_mass: float,
    fwd_dt: torch.dtype,
    bwd_backend: BackwardGemmBackend,
    step_gen: torch.Generator,
    timings: dict[str, float] | None = None,
    c_sign_buf: torch.Tensor | None = None,
    f_mat_buf: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor]:
    """Run one complete IQP MMD^2 training step and return (loss_val, grad_theta_fp32)."""
    device = theta.device
    prof = timings is not None

    if prof:
        _sync(device)
        t0 = time.perf_counter()
    z_bits = torch.randint(0, 2, (S, n_qubits), device=device, dtype=torch.uint8, generator=step_gen)
    a_bits = sample_nonidentity_gaussian_masks(R, n_qubits, mean_weight, device, step_gen)
    t_mean, t_sq = target_moments_gpu(x_train, a_bits)
    if prof:
        _sync(device)
        t1 = time.perf_counter()

    c_sign = build_parity_signs(z_bits, pair_i, pair_j, fwd_dt, out=c_sign_buf)
    F_mat = build_flip_mask(a_bits, pair_i, pair_j, fwd_dt, out=f_mat_buf)
    W = (-2.0 * theta.to(fwd_dt)).unsqueeze(0) * F_mat  # (R, m)
    if prof:
        _sync(device)
        t2 = time.perf_counter()

    # Forward GEMM: (S, m) @ (m, R) -> (S, R)
    phi = torch.matmul(c_sign, W.T)
    if prof:
        _sync(device)
        t3 = time.perf_counter()

    # Trigonometric nonlinearity in forward format; statistics and phase gradient in fp32
    v = torch.cos(phi).to(fwd_dt)
    v_f32 = v.float()
    s_a = v_f32.sum(dim=0)
    q_a = (v_f32 * v_f32).sum(dim=0)
    mu_hat = s_a / S
    mu_sq_hat = (s_a * s_a - q_a) / (S * (S - 1))
    loss_val = float((non_id_mass * (mu_sq_hat - 2.0 * mu_hat * t_mean + t_sq).mean()).item())

    dv = (2.0 * non_id_mass / (R * S)) * ((s_a.unsqueeze(0) - v_f32) / (S - 1) - t_mean.unsqueeze(0))
    dphi = -torch.sin(phi.float()) * dv
    if prof:
        _sync(device)
        t4 = time.perf_counter()

    # Backward GEMM: dphi.T @ c_sign -> (R, m)
    grad_W = bwd_backend(dphi, c_sign)
    if prof:
        _sync(device)
        t5 = time.perf_counter()

    grad_theta = -2.0 * (grad_W * F_mat.float()).sum(dim=0)
    if prof:
        _sync(device)
        t6 = time.perf_counter()
        timings["draw_and_targets_ms"] += (t1 - t0) * 1e3
        timings["parity_prep_ms"] += (t2 - t1) * 1e3
        timings["fwd_gemm_ms"] += (t3 - t2) * 1e3
        timings["elem_stats_ms"] += (t4 - t3) * 1e3
        timings["bwd_gemm_ms"] += (t5 - t4) * 1e3
        timings["grad_reduce_ms"] += (t6 - t5) * 1e3

    return loss_val, grad_theta


# ---------------------------------------------------------------------------
# 6. Exact gradient verification against torch.autograd
# ---------------------------------------------------------------------------
def verify_gradients() -> None:
    """Check analytical forward/backward pass against torch.autograd in fp64/fp32."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    L, n, N, S, R = 4, 16, 64, 128, 32
    mean_weight = 4.0
    non_id_mass = 1.0 - (1.0 - mean_weight / n) ** n
    pair_i, pair_j, m = two_local_pairs(n, device)

    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    x_train = torch.randint(0, 2, (N, n), device=device, dtype=torch.uint8, generator=gen)
    theta_init = torch.randn(m, device=device, dtype=torch.float64, generator=gen) / math.sqrt(m)

    # Analytical fp32 gradient
    step_gen = torch.Generator(device=device)
    step_gen.manual_seed(999)
    bwd = BackwardGemmBackend("fp32", S, m, device)
    loss_an, grad_an = train_step(
        theta_init.clone(), x_train, pair_i, pair_j, S, R, n, mean_weight, non_id_mass,
        torch.float32, bwd, step_gen
    )

    # Autograd fp64 reference on exact same Z and A
    step_gen_ref = torch.Generator(device=device)
    step_gen_ref.manual_seed(999)
    z_bits = torch.randint(0, 2, (S, n), device=device, dtype=torch.uint8, generator=step_gen_ref)
    a_bits = sample_nonidentity_gaussian_masks(R, n, mean_weight, device, step_gen_ref)
    t_mean, t_sq = target_moments_gpu(x_train, a_bits)

    th_ref = theta_init.clone().detach().requires_grad_(True)
    c_sign = build_parity_signs(z_bits, pair_i, pair_j, torch.float64)
    F_mat = build_flip_mask(a_bits, pair_i, pair_j, torch.float64)
    W = (-2.0 * th_ref).unsqueeze(0) * F_mat
    v = torch.cos(torch.matmul(c_sign, W.T))
    s_a = v.sum(dim=0)
    q_a = (v * v).sum(dim=0)
    loss_ref = non_id_mass * ((s_a * s_a - q_a) / (S * (S - 1)) - 2.0 * (s_a / S) * t_mean.double() + t_sq.double()).mean()
    loss_ref.backward()
    grad_ref = th_ref.grad.float()

    rel_loss = abs(loss_an - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-12)
    rel_grad = float((grad_an - grad_ref).norm().item() / grad_ref.norm().clamp(min=1e-12).item())

    # Check fp16 dynamically scaled backward gradient accuracy
    step_gen_fp16 = torch.Generator(device=device)
    step_gen_fp16.manual_seed(999)
    bwd_fp16 = BackwardGemmBackend("fp16", S, m, device)
    _, grad_fp16 = train_step(
        theta_init.clone(), x_train, pair_i, pair_j, S, R, n, mean_weight, non_id_mass,
        torch.float16, bwd_fp16, step_gen_fp16
    )
    cos_fp16 = float(torch.nn.functional.cosine_similarity(grad_fp16.unsqueeze(0), grad_ref.unsqueeze(0)).item())

    # Check software NVFP4 emulator gradient cosine similarity
    step_gen_nv = torch.Generator(device=device)
    step_gen_nv.manual_seed(999)
    bwd_nv = BackwardGemmBackend("fp16_nvfp4", S, m, device, emulate_nvfp4=True)
    _, grad_nv = train_step(
        theta_init.clone(), x_train, pair_i, pair_j, S, R, n, mean_weight, non_id_mass,
        torch.float16, bwd_nv, step_gen_nv
    )
    cos_nv = float(torch.nn.functional.cosine_similarity(grad_nv.unsqueeze(0), grad_ref.unsqueeze(0)).item())

    print(
        f"[verify] loss rel err = {rel_loss:.2e}, grad rel err = {rel_grad:.2e}, "
        f"fp16 grad cosine = {cos_fp16:.6f}, fp16+emulated_nvfp4 grad cosine = {cos_nv:.6f}"
    )
    assert rel_loss < 1e-5, f"Loss mismatch: {rel_loss}"
    assert rel_grad < 1e-5, f"Gradient mismatch: {rel_grad}"
    assert torch.isfinite(grad_fp16).all() and cos_fp16 > 0.999, f"fp16 gradient check failed: {cos_fp16}"
    assert torch.isfinite(grad_nv).all() and cos_nv > 0.995, f"NVFP4 gradient cosine too low: {cos_nv}"
    print("[verify] PASSED.")


# ---------------------------------------------------------------------------
# 7. Benchmark runner
# ---------------------------------------------------------------------------
def run_arm(
    precision: str,
    schedule: str,
    seed: int,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    eval_masks: torch.Tensor,
    eval_z: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    n_qubits: int,
    m: int,
    S: int,
    R: int,
    C_est: float,
    stat_res: float,
    non_id_mass: float,
    mean_weight: float,
    steps: int,
    eval_every: int,
    lr: float,
    warmup_steps: int,
    emulate_nvfp4: bool,
    nvfp4_rht: bool,
    gpu_name: str,
    writer: csv.DictWriter,
    csv_file,
    profile_steps: int = 0,
    profile_writer: csv.DictWriter | None = None,
    profile_file=None,
) -> None:
    device = x_train.device
    torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
    fwd_dt = forward_dtype(precision)
    bwd_backend = BackwardGemmBackend(
        precision, S, m, device, emulate_nvfp4=emulate_nvfp4, nvfp4_rht=nvfp4_rht
    )

    # Exact paper initialization: N(0, 1/m) with seed 1000 + seed
    theta0_np = np.random.default_rng(1000 + seed).normal(0.0, 1.0 / math.sqrt(m), size=m)
    theta0 = torch.tensor(theta0_np, device=device, dtype=torch.float64)

    # Pre-allocate reusable parity/flip buffers to avoid per-step allocation overhead
    c_sign_buf = torch.empty((S, m), device=device, dtype=fwd_dt)
    f_mat_buf = torch.empty((R, m), device=device, dtype=fwd_dt)

    # Untimed warmup to compile CUDA/cuBLAS/TE kernels before resetting state
    w_theta = theta0.clone()
    w_opt = AdamFP64(w_theta)
    w_gen = torch.Generator(device=device)
    w_gen.manual_seed(777777)
    for _ in range(warmup_steps):
        _, g = train_step(
            w_theta, x_train, pair_i, pair_j, S, R, n_qubits, mean_weight, non_id_mass,
            fwd_dt, bwd_backend, w_gen, c_sign_buf=c_sign_buf, f_mat_buf=f_mat_buf
        )
        w_opt.step(g, lr)
    _sync(device)

    # Optional component timing profile (once per precision on first seed/schedule)
    if profile_steps > 0 and profile_writer is not None:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timings = {
            "draw_and_targets_ms": 0.0,
            "parity_prep_ms": 0.0,
            "fwd_gemm_ms": 0.0,
            "elem_stats_ms": 0.0,
            "bwd_gemm_ms": 0.0,
            "grad_reduce_ms": 0.0,
            "adam_ms": 0.0,
        }
        for _ in range(profile_steps):
            _, g = train_step(
                w_theta, x_train, pair_i, pair_j, S, R, n_qubits, mean_weight, non_id_mass,
                fwd_dt, bwd_backend, w_gen, timings=timings, c_sign_buf=c_sign_buf, f_mat_buf=f_mat_buf
            )
            _sync(device)
            ta = time.perf_counter()
            w_opt.step(g, lr)
            _sync(device)
            timings["adam_ms"] += (time.perf_counter() - ta) * 1e3
        peak_gib = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        avg = {k: v / profile_steps for k, v in timings.items()}
        total_ms = sum(avg.values())
        profile_writer.writerow({
            "gpu_name": gpu_name,
            "precision": precision,
            "backend": bwd_backend.backend_label,
            "n_qubits": n_qubits,
            "n_generators": m,
            "S": S,
            "R": R,
            "total_ms": f"{total_ms:.4f}",
            "draw_and_targets_ms": f"{avg['draw_and_targets_ms']:.4f}",
            "parity_prep_ms": f"{avg['parity_prep_ms']:.4f}",
            "fwd_gemm_ms": f"{avg['fwd_gemm_ms']:.4f}",
            "elem_stats_ms": f"{avg['elem_stats_ms']:.4f}",
            "bwd_gemm_ms": f"{avg['bwd_gemm_ms']:.4f}",
            "grad_reduce_adam_ms": f"{avg['grad_reduce_ms'] + avg['adam_ms']:.4f}",
            "peak_mem_gib": f"{peak_gib:.3f}",
        })
        profile_file.flush()

    del w_theta, w_opt

    # Reset cleanly for timed training run
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    theta = theta0.clone()
    opt = AdamFP64(theta)
    step_gen = torch.Generator(device=device)

    early_steps = {0, 50, 100, 250, 500}
    elapsed_train_s = 0.0
    window_step_ms: list[float] = []

    def log_checkpoint(step: int) -> None:
        tr_mmd = evaluate_mmd2(theta, x_train, eval_masks, eval_z, pair_i, pair_j, non_id_mass)
        te_mmd = evaluate_mmd2(theta, x_test, eval_masks, eval_z, pair_i, pair_j, non_id_mass)
        med_ms = float(np.median(window_step_ms)) if window_step_ms else 0.0
        peak_gib = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        writer.writerow({
            "gpu_name": gpu_name,
            "precision": precision,
            "backend": bwd_backend.backend_label,
            "schedule": schedule,
            "lr": f"{lr:g}",
            "seed": seed,
            "n_qubits": n_qubits,
            "n_generators": m,
            "N": x_train.shape[0],
            "S": S,
            "R": R,
            "C_est": f"{C_est:.2f}",
            "step": step,
            "elapsed_train_s": f"{elapsed_train_s:.4f}",
            "step_ms_median": f"{med_ms:.4f}",
            "train_mmd2": f"{tr_mmd:.8e}",
            "test_mmd2": f"{te_mmd:.8e}",
            "test_mmd2_over_res": f"{te_mmd / stat_res:.4f}",
            "stat_resolution": f"{stat_res:.8e}",
            "peak_mem_gib": f"{peak_gib:.3f}",
        })
        csv_file.flush()
        print(
            f"[{precision:10s} | {schedule:8s} | seed {seed}] step {step:5d}/{steps} "
            f"t={elapsed_train_s:7.2f}s ({med_ms:6.2f} ms/step) "
            f"test_MMD2={te_mmd:.4e} ({te_mmd / stat_res:.2f}x res)",
            flush=True,
        )

    log_checkpoint(0)

    for step in range(1, steps + 1):
        # Deterministic per-(seed, step) RNG guarantees identical (Z_t, A_t) across all precision arms
        step_gen.manual_seed(1_000_000 * (seed + 1) + step)
        cur_lr = lr_at_step(step - 1, steps, lr, schedule)

        _sync(device)
        t_start = time.perf_counter()
        _, grad = train_step(
            theta, x_train, pair_i, pair_j, S, R, n_qubits, mean_weight, non_id_mass,
            fwd_dt, bwd_backend, step_gen, c_sign_buf=c_sign_buf, f_mat_buf=f_mat_buf
        )
        opt.step(grad, cur_lr)
        _sync(device)
        dt = time.perf_counter() - t_start

        elapsed_train_s += dt
        window_step_ms.append(dt * 1e3)

        if step % eval_every == 0 or step in early_steps or step == steps:
            log_checkpoint(step)
            window_step_ms.clear()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone PyTorch GPU time-vs-loss benchmark on 256-qubit 2D Ising."
    )
    parser.add_argument("--L", type=int, default=16, help="Lattice side length (default 16 -> 256 qubits).")
    parser.add_argument("--N", type=int, default=5000, help="Training (and test) sample count (default 5000).")
    parser.add_argument("--mean-weight", type=float, default=4.0, help="Gaussian kernel mean weight (default 4).")
    parser.add_argument("--S", type=int, default=None, help="Reference samples per step (default N).")
    parser.add_argument("--R", type=int, default=None, help="Observables per step (default ceil(C)).")
    parser.add_argument("--steps", type=int, default=16000, help="Training steps per run (default 16000).")
    parser.add_argument("--eval-every", type=int, default=250, help="Evaluation checkpoint interval.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate (default 1e-3).")
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "bf16", "fp16", "fp16_fp8", "fp16_nvfp4"],
        choices=["fp32", "tf32", "bf16", "fp16", "fp16_fp8", "fp16_nvfp4", "bf16_nvfp4"],
        help="Precision arms to benchmark.",
    )
    parser.add_argument(
        "--schedules",
        nargs="+",
        default=["constant", "cosine"],
        choices=["constant", "cosine"],
        help="Learning-rate schedules to run for each precision arm.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Paired seeds.")
    parser.add_argument("--eval-S", type=int, default=4096, help="Shared evaluation reference samples.")
    parser.add_argument("--eval-R", type=int, default=4096, help="Shared evaluation observables.")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed warmup steps per arm.")
    parser.add_argument("--profile-steps", type=int, default=20, help="Steps for component timing breakdown (0 to disable).")
    parser.add_argument("--emulate-nvfp4", action="store_true", help="Emulate NVFP4 in software (for CPU/non-Blackwell checks).")
    parser.add_argument("--nvfp4-rht", action="store_true", help="Enable Random Hadamard Transform in TE NVFP4BlockScaling.")
    parser.add_argument("--skip-unsupported", action="store_true", help="Skip precision arms unsupported on current GPU instead of exiting.")
    parser.add_argument("--cache-dir", type=Path, default=Path("./cache_ising"), help="Directory to cache generated Ising dataset.")
    parser.add_argument("--out", type=Path, default=Path("results_ising256_time_vs_loss.csv"), help="Output CSV path.")
    parser.add_argument("--verify", action="store_true", help="Verify analytical gradients against torch.autograd and exit.")
    parser.add_argument("--smoke", action="store_true", help="Quick local smoke test (64 qubits, 60 steps).")
    args = parser.parse_args()

    if args.verify:
        verify_gradients()
        return

    if args.smoke:
        args.L = 8
        args.N = 256
        args.steps = 60
        args.eval_every = 30
        args.eval_S = 256
        args.eval_R = 256
        args.seeds = [0]
        args.warmup = 2
        args.profile_steps = 5
        args.precisions = ["fp32", "fp16", "fp16_nvfp4"]
        args.emulate_nvfp4 = not (
            torch.cuda.is_available() and te is not None and getattr(te, "is_nvfp4_available", lambda: False)()
        )
        args.out = Path("smoke_results.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else f"cpu-{os.uname().machine}"
    n_qubits = args.L * args.L
    print(f"Device: {gpu_name} | PyTorch {torch.__version__} | TE available: {te is not None}", flush=True)
    if te is not None:
        print(f"TE NVFP4 available: {getattr(te, 'is_nvfp4_available', lambda: False)()}", flush=True)

    t0 = time.perf_counter()
    train_np, test_np = generate_ising_dataset(args.L, args.N, args.N, cache_dir=args.cache_dir)
    print(
        f"Dataset ready ({time.perf_counter() - t0:.1f}s): L={args.L} (n={n_qubits}), "
        f"train={train_np.shape}, test={test_np.shape}, "
        f"mean |m|={np.abs((1 - 2 * train_np.astype(np.float64)).mean(1)).mean():.3f}",
        flush=True,
    )

    x_train = torch.tensor(train_np, device=device, dtype=torch.uint8)
    x_test = torch.tensor(test_np, device=device, dtype=torch.uint8)
    pair_i, pair_j, m = two_local_pairs(n_qubits, device)

    C_est, stat_res, non_id_mass = compute_data_scales(x_train, args.mean_weight, device)
    S = args.N if args.S is None else args.S
    R = max(2, math.ceil(C_est)) if args.R is None else args.R
    print(
        f"Guideline scales: m={m}, C={C_est:.2f} -> S={S}, R={R}, "
        f"stat_resolution={stat_res:.4e}, non_id_mass={non_id_mass:.6f}",
        flush=True,
    )

    # Fixed shared evaluation bank (same across all arms and seeds)
    eval_m_gen = torch.Generator(device=device)
    eval_m_gen.manual_seed(EVAL_MASK_SEED)
    eval_masks = sample_nonidentity_gaussian_masks(args.eval_R, n_qubits, args.mean_weight, device, eval_m_gen)
    eval_z_gen = torch.Generator(device=device)
    eval_z_gen.manual_seed(EVAL_Z_SEED)
    eval_z = torch.randint(0, 2, (args.eval_S, n_qubits), device=device, dtype=torch.uint8, generator=eval_z_gen)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile_path = args.out.with_name(args.out.stem + "_profile.csv")

    profiled_precisions: set[str] = set()
    with args.out.open("w", newline="") as f_out, profile_path.open("w", newline="") as f_prof:
        writer = csv.DictWriter(f_out, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        prof_writer = csv.DictWriter(f_prof, fieldnames=PROFILE_COLUMNS)
        prof_writer.writeheader()

        for schedule in args.schedules:
            for precision in args.precisions:
                for seed in args.seeds:
                    do_prof = args.profile_steps if precision not in profiled_precisions else 0
                    try:
                        run_arm(
                            precision=precision,
                            schedule=schedule,
                            seed=seed,
                            x_train=x_train,
                            x_test=x_test,
                            eval_masks=eval_masks,
                            eval_z=eval_z,
                            pair_i=pair_i,
                            pair_j=pair_j,
                            n_qubits=n_qubits,
                            m=m,
                            S=S,
                            R=R,
                            C_est=C_est,
                            stat_res=stat_res,
                            non_id_mass=non_id_mass,
                            mean_weight=args.mean_weight,
                            steps=args.steps,
                            eval_every=args.eval_every,
                            lr=args.lr,
                            warmup_steps=args.warmup,
                            emulate_nvfp4=args.emulate_nvfp4,
                            nvfp4_rht=args.nvfp4_rht,
                            gpu_name=gpu_name,
                            writer=writer,
                            csv_file=f_out,
                            profile_steps=do_prof,
                            profile_writer=prof_writer if do_prof else None,
                            profile_file=f_prof if do_prof else None,
                        )
                        if do_prof:
                            profiled_precisions.add(precision)
                    except RuntimeError as exc:
                        if args.skip_unsupported:
                            print(f"[skip] {precision}: {exc}", flush=True)
                            break
                        raise

    print(f"Wrote {args.out} and {profile_path}", flush=True)


if __name__ == "__main__":
    main()
