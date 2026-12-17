# Standalone GPU Time-vs-Loss Benchmark (H100 / GB200)

`bench_time_vs_loss.py` is a self-contained PyTorch script (no dependency on `iqp-cond` or JAX) that measures **wall-clock training time vs. held-out test MMD$^2$** on the paper's 256-qubit 2D Ising lattice benchmark (Table I, Fig. 6b, Sec. V.D).

## Setup matched to the paper
- **Dataset:** 256-qubit periodic $16\times 16$ Ising lattice ($T=3$, coupling seed `666`, coupling scale `0.6194`, $N=5000$ train / $5000$ test, data seed `16`), generated directly inside the script and cached to `./cache_ising/`.
- **Ansatz:** Complete 2-local IQP circuit ($m = 32\,896$ generators, already a multiple of 32).
- **Kernel & counts:** Gaussian kernel (mean weight 4), data-driven guideline $S = N = 5000$ and $R = \lceil C \rceil \approx 1727$ (computed automatically from the training set).
- **Paired reproducibility:** Every precision arm receives the exact same dataset, initial parameters $\theta_0 \sim \mathcal{N}(0, 1/m)$ (seed `1000 + seed`), per-step $(Z_t, A_t)$ draws, and shared `fp32` evaluation bank (`eval_S = eval_R = 4096`). Evaluation time is paused off `elapsed_train_s`.
- **Precision arms:**
  - `fp32` (IEEE FP32, TF32 explicitly disabled)
  - `bf16` (native BF16 forward & backward)
  - `fp16` (native FP16 forward & dynamically scaled FP16 backward)
  - `fp16_fp8` (FP16 forward + native FP8 backward via Transformer Engine `Float8CurrentScaling` or `torch._scaled_mm`, for H100 & GB200)
  - `fp16_nvfp4` / `bf16_nvfp4` (FP16/BF16 forward + native Blackwell NVFP4 backward via Transformer Engine `NVFP4BlockScaling`, for GB200)
- **Schedules:** Both `constant` and `cosine` (decaying to 0 over `steps`) Adam (`lr = 1e-3`, `fp64` master parameters).

## Quick checks
```bash
# 1. Verify exact analytical gradients against torch.autograd (< 1e-6 rel error)
python bench_time_vs_loss.py --verify

# 2. Quick 64-qubit smoke test
python bench_time_vs_loss.py --smoke
```

## Full benchmark commands

### NVIDIA H100 (Hopper)
```bash
python bench_time_vs_loss.py \
  --precisions fp32 bf16 fp16 fp16_fp8 \
  --schedules constant cosine \
  --seeds 0 1 2 3 4 \
  --steps 16000 --eval-every 250 \
  --out results_h100_ising256.csv
```

### NVIDIA GB200 (Blackwell, with Transformer Engine NVFP4)
```bash
python bench_time_vs_loss.py \
  --precisions fp32 bf16 fp16 fp16_fp8 fp16_nvfp4 bf16_nvfp4 \
  --schedules constant cosine \
  --seeds 0 1 2 3 4 \
  --steps 16000 --eval-every 250 \
  --out results_gb200_ising256.csv
```

*(Optional additional check: add `--R 432` to compare the $R = C/4$ compute-budget allocation alongside $R = C$, or `--precisions tf32` for PyTorch's default TF32 baseline.)*

## Outputs
1. `results_<gpu>_ising256.csv`: checkpoint trajectory with `elapsed_train_s`, `step_ms_median`, `train_mmd2`, `test_mmd2`, `test_mmd2_over_res`, `stat_resolution`, and `peak_mem_gib` for every `(precision, schedule, seed, step)`.
