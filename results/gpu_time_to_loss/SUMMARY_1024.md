# IQP precision benchmark - L=32 (1024 qubits)

n=1024, m=524800 generators, S=5000, R=3738, stat_resolution=1.9610e-04,
4000 steps, eval every 250, seeds 0-2, Adam lr 1e-3 with fp64 masters.

## Median ms/step

| GPU | dtype | constant | cosine | peak GiB |
|---|---|---|---|---|
| h100 | fp32 | 980 | 1022 | 41.2 |
| h100 | bf16 | 218 | 218 | 34.5 |
| h100 | fp16 | 228 | 228 | 34.5 |
| h100 | fp16_fp8 | 203 | 204 | 39.4 |
| gb200 | fp32 | 1071 | 1071 | 41.2 |
| gb200 | bf16 | 278 | 278 | 34.5 |
| gb200 | fp16 | 284 | 284 | 34.5 |
| gb200 | fp16_fp8 | 239 | 239 | 39.4 |
| gb200 | fp16_nvfp4 | 236 | 236 | 39.4 |
| gb200 | bf16_nvfp4 | 228 | 228 | 39.4 |
| gb300 | fp32 | 640 | 640 | 41.2 |
| gb300 | bf16 | - | 178 | 34.5 |
| gb300 | fp16 | - | 183 | 34.5 |
| gb300 | fp16_fp8 | - | 157 | 39.4 |
| gb300 | fp16_nvfp4 | - | 154 | 39.4 |
| gb300 | bf16_nvfp4 | - | 149 | 39.4 |
| rtxpro6000 | fp32 | 755 | 755 | 41.2 |
| rtxpro6000 | bf16 | 205 | 206 | 34.5 |
| rtxpro6000 | fp16 | 217 | 218 | 34.5 |
| rtxpro6000 | fp16_fp8 | 239 | 239 | 39.4 |
| rtxpro6000 | fp16_nvfp4 | 228 | 228 | 39.4 |
| rtxpro6000 | bf16_nvfp4 | 221 | 221 | 39.4 |

## Paired time-to-target (target = that seed's fp32 final loss)

Speed-up = fp32 seconds / low-precision seconds at equal held-out loss.

| GPU | schedule | fp32 s | bf16 | fp16 | fp8 | fp16+NVFP4 | bf16+NVFP4 |
|---|---|---|---|---|---|---|---|
| h100 | constant | 3920 | 8.10x | 7.93x | 9.19x | - | - |
| h100 | cosine | 4097 | 5.56x | 5.59x | 7.56x | - | - |
| gb200 | constant | 4289 | 4.77x | 4.48x | 5.36x | 4.79x | 5.82x |
| gb200 | cosine | 4286 | 5.10x | 5.04x | 8.27x | 6.80x | 7.13x |
| gb300 | constant | 2563 | - | - | - | - | - |
| gb300 | cosine | 2562 | 4.17x | 4.72x | 7.50x | 6.22x | 7.26x |
| rtxpro6000 | constant | 3020 | 5.56x | 4.79x | 4.34x | 4.90x | 5.58x |
| rtxpro6000 | cosine | 3019 | 4.50x | - | 3.98x | 5.66x | 4.84x |

## Where the time goes (H100, per step, from --profile-steps)

```
              GEMM ms   parity+optimizer ms   achieved        % of peak
fp32           890.9            71.1          44.0 TF/s   65.7% of 67 TF/s CUDA-core
fp16 + FP8     131.4            72.0         298.7 TF/s   15.1% of 1979 TF/s fp8 TC
```

Per-step DRAM traffic (modelled): fp32 107 GB, bf16 77 GB, fp8 62 GB -> 3.3%, 10.6%, 9.1%
of H100's 3.35 TB/s. The fp32 arm is compute-bound and saturated; the low-precision
arms idle both engines, so their speed-ups are a floor, not a hardware ceiling.

peak_mem: fp32 41.2 GiB, low precision ~39 GiB (51% of an H100; the (R,m) weight
matrix alone is 1.96 G params = 14.6 GiB in fp64 masters).
