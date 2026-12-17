# IQP precision benchmark — GPU results

Time-to-loss trajectories for `experiments/gpu_benchmark/bench_time_vs_loss.py`
on four GPUs, at two problem sizes.

Software: `nvcr.io#nvidia/pytorch:26.06-py3` (torch 2.13.0a0+nv26.06, Transformer Engine 2.16.0).
Backends recorded in the `backend` column of every CSV:

    torch_fp32_ieee                 fp32
    torch_bf16 / torch_fp16_scaled  bf16, fp16
    te_fp8_current_scaling          fp16 forward + FP8 backward (Transformer Engine)
    te_nvfp4_block16                 fp16/bf16 forward + NVFP4 backward (Transformer Engine)

No emulated path is included (`emulated_*` rows filtered out).

## The two widths

| | 256 qubits (L=16) | 1024 qubits (L=32) |
|---|---|---|
| generators m | 32,896 | 524,800 |
| S / N | 5000 / 5000 | 5000 / 5000 |
| R = ceil(C_est) | 1723 | 3738 |
| stat resolution | 1.95438277e-04 | 1.96096198e-04 |
| steps | 16,000 (eval 250) | 4,000 (eval 250) |
| seeds | 0–4 | 0–2 |
| weight matrix (R,m) | 5.7e7 params | 1.96e9 params (14.6 GiB fp64 masters) |
| peak memory | 2.4 GiB | 41.2 GiB |

Every job is one process on one GPU (`--nodes=1 --ntasks=1 --gres=gpu:1`, no distributed code).

## Contents

    results_<gpu>_ising256.csv     one row per (dtype, schedule, seed, eval step)
    results_<gpu>_ising1024.csv
    SUMMARY.md         256-qubit tables (ms/step, paired time-to-target)
    SUMMARY_1024.md    1024-qubit tables + per-phase breakdown

GPU → arms: H100 4 dtypes (no NVFP4: `is_nvfp4_available()` is False on sm_90), GB200/GB300/RTX
PRO 6000 6 dtypes; both LR schedules everywhere.

## Headline — 1024 qubits (the interesting one)

    GPU            fp32    bf16    fp16   fp16+FP8  fp16+NVFP4  bf16+NVFP4   ms/step
    H100 80GB      980     218     228      203         —           —
    GB200         1071     278     284      239        236         228
    GB300          640     178*    183*     157*       154*        149*
    RTX PRO 6000   755     205     217      239        228         221
                                                     (* GB300 constant-LR arms still running)

At 256 qubits the same comparison was 1.8–2.6×. At 1024 qubits it is **4.1–4.8× on raw ms/step**
and **4.3–9.2× on paired time-to-target** — the fp32 arm becomes genuinely compute-bound once the
GEMMs are large enough to saturate it.

## Where the time goes, and why it is not a hardware ceiling

Per step on H100 (from `--profile-steps`):

                     GEMM ms   other ms    achieved      % of peak
    fp32              890.9      71.1     44.0 TF/s   65.7% of 67 TF/s CUDA-core
    fp16 + FP8        131.4      72.0    298.7 TF/s   15.1% of 1979 TF/s fp8 TC

DRAM traffic per step (modelled): 107 GB (fp32), 77 GB (bf16), 62 GB (fp8) → 3.3 %, 10.6 %, 9.1 %
of H100's 3.35 TB/s. Memory is nowhere near saturated, and the fp8-vs-bf16 difference is only 7 %
where the tensor cores differ by 2× — so the low-precision arms are latency-bound (the uncoalesced
parity gather plus the 39 GB/step of fp64-master optimizer traffic), not engine-bound. The measured
speed-ups are therefore a lower bound; Amdahl's ceiling for this step is ~13.5×.

Peak memory is the binding constraint for going wider: the (R,m) weight matrix grows ~n^2.6, so
1024 qubits (41 GiB) is the last size that fits an 80 GB H100.

## Reading the data

- Compare dtypes **within** a GPU. GB200 and GB300 are bit-identical, but H100 differs from step 0
  because θ₀ is drawn from a device RNG whose normal draw differs between sm_90 and sm_100/103.
- `elapsed_train_s` excludes held-out evaluation: it is pure training time.
- `test_mmd2_over_res` = test MMD² divided by the statistical resolution; the figures plot raw
  `test_mmd2` to match the paper's figure.
