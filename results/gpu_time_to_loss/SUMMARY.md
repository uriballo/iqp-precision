# IQP precision benchmark — results digest

Per arm (one Slurm job, single GPU):

```bash
python bench_time_vs_loss.py \
  --precisions <PREC> --schedules <SCHED> \
  --seeds 0 1 2 3 4 --steps 16000 --eval-every 250 \
  --out results/arms/<PREC>__<SCHED>.csv
```

Container `nvcr.io#nvidia/pytorch:26.06-py3` (torch 2.13.0a0+nv26.06, TE 2.16.0).
All jobs: `--nodes=1 --ntasks=1 --gres=gpu:1`.

## H100 80GB HBM3

| arm | ms/step | train s / seed | peak GiB | final test MMD^2/res | seeds complete |
|---|---|---|---|---|---|
| fp32 / constant | 29.17 | 467 | 2.41 | 4.9430e-03 | 5/5 |
| fp32 / cosine | 27.85 | 447 | 2.41 | 4.9217e-03 | 5/5 |
| bf16 / constant | 13.02 | 209 | 2.00 | 4.9252e-03 | 5/5 |
| bf16 / cosine | 12.91 | 207 | 2.00 | 4.9404e-03 | 5/5 |
| fp16 / constant | 13.24 | 212 | 2.00 | 4.9291e-03 | 5/5 |
| fp16 / cosine | 13.37 | 214 | 2.00 | 4.9299e-03 | 5/5 |
| fp16_fp8 / constant | 12.27 | 196 | 2.34 | 4.9312e-03 | 5/5 |
| fp16_fp8 / cosine | 12.30 | 196 | 2.34 | 4.9525e-03 | 5/5 |

## GB200

| arm | ms/step | train s / seed | peak GiB | final test MMD^2/res | seeds complete |
|---|---|---|---|---|---|
| fp32 / constant | 34.42 | 552 | 2.41 | 5.1998e-03 | 5/5 |
| fp32 / cosine | 34.43 | 552 | 2.41 | 5.2155e-03 | 5/5 |
| bf16 / constant | 15.69 | 252 | 2.00 | 5.2202e-03 | 5/5 |
| bf16 / cosine | 15.68 | 252 | 2.00 | 5.2331e-03 | 5/5 |
| fp16 / constant | 15.83 | 254 | 2.00 | 5.2003e-03 | 5/5 |
| fp16 / cosine | 15.84 | 254 | 2.00 | 5.2127e-03 | 5/5 |
| fp16_fp8 / constant | 13.81 | 222 | 2.34 | 5.2222e-03 | 5/5 |
| fp16_fp8 / cosine | 13.80 | 222 | 2.34 | 5.2204e-03 | 5/5 |
| fp16_nvfp4 / constant | 13.74 | 220 | 2.34 | 5.2308e-03 | 5/5 |
| fp16_nvfp4 / cosine | 13.73 | 220 | 2.34 | 5.2159e-03 | 5/5 |
| bf16_nvfp4 / constant | 13.10 | 210 | 2.34 | 5.2204e-03 | 5/5 |
| bf16_nvfp4 / cosine | 13.09 | 210 | 2.34 | 5.2119e-03 | 5/5 |

## GB300

| arm | ms/step | train s / seed | peak GiB | final test MMD^2/res | seeds complete |
|---|---|---|---|---|---|
| fp32 / constant | 20.65 | 331 | 2.41 | 5.1998e-03 | 5/5 |
| fp32 / cosine | 20.67 | 331 | 2.41 | 5.2155e-03 | 5/5 |
| bf16 / constant | 10.27 | 165 | 2.00 | 5.2202e-03 | 5/5 |
| bf16 / cosine | 10.27 | 165 | 2.00 | 5.2331e-03 | 5/5 |
| fp16 / constant | 10.40 | 167 | 2.00 | 5.2003e-03 | 5/5 |
| fp16 / cosine | 10.42 | 167 | 2.00 | 5.2127e-03 | 5/5 |
| fp16_fp8 / constant | 9.22 | 148 | 2.34 | 5.2222e-03 | 5/5 |
| fp16_fp8 / cosine | 9.25 | 149 | 2.34 | 5.2204e-03 | 5/5 |
| fp16_nvfp4 / constant | 9.20 | 148 | 2.34 | 5.2308e-03 | 5/5 |
| fp16_nvfp4 / cosine | 9.22 | 148 | 2.34 | 5.2159e-03 | 5/5 |
| bf16_nvfp4 / constant | 8.74 | 141 | 2.34 | 5.2204e-03 | 5/5 |
| bf16_nvfp4 / cosine | 8.77 | 141 | 2.34 | 5.2119e-03 | 5/5 |

## RTX PRO 6000 Blackwell

| arm | ms/step | train s / seed | peak GiB | final test MMD^2/res | seeds complete |
|---|---|---|---|---|---|
| fp32 / constant | 21.65 | 347 | 2.41 | 4.9381e-03 | 5/5 |
| fp32 / cosine | 21.55 | 345 | 2.41 | 4.9278e-03 | 5/5 |
| bf16 / constant | 10.23 | 164 | 2.00 | 4.9156e-03 | 5/5 |
| bf16 / cosine | 10.24 | 164 | 2.00 | 4.9428e-03 | 5/5 |
| fp16 / constant | 10.61 | 170 | 2.00 | 4.9486e-03 | 5/5 |
| fp16 / cosine | 10.60 | 170 | 2.00 | 4.9282e-03 | 5/5 |
| fp16_fp8 / constant | 11.13 | 178 | 2.34 | 4.9180e-03 | 5/5 |
| fp16_fp8 / cosine | 11.12 | 178 | 2.34 | 4.9358e-03 | 5/5 |
| fp16_nvfp4 / constant | 10.81 | 173 | 2.34 | 4.9131e-03 | 5/5 |
| fp16_nvfp4 / cosine | 10.82 | 174 | 2.34 | 4.9605e-03 | 5/5 |
| bf16_nvfp4 / constant | 10.32 | 166 | 2.34 | 4.9413e-03 | 5/5 |
| bf16_nvfp4 / cosine | 10.32 | 166 | 2.34 | 4.9410e-03 | 5/5 |

## Paired time-to-target

Target per seed = the fp32 arm's own final loss (same seed/data/θ₀). Cells are wall-clock speedups over fp32 at equal loss.

**H100 80GB HBM3**

| schedule | fp32 | bf16 | fp16 | fp16+FP8 | fp16+NVFP4 | bf16+NVFP4 |
|---|---|---|---|---|---|---|
| constant | 222 s | 2.63× | 2.56× | 3.54× | — | — |
| cosine | 249 s | 2.64× | 2.20× | 3.28× | — | — |

**GB200**

| schedule | fp32 | bf16 | fp16 | fp16+FP8 | fp16+NVFP4 | bf16+NVFP4 |
|---|---|---|---|---|---|---|
| constant | 262 s | 2.45× | 2.19× | 3.52× | 2.42× | 1.96× |
| cosine | 190 s | 2.01× | 2.17× | 2.95× | 2.46× | 2.36× |

**GB300**

| schedule | fp32 | bf16 | fp16 | fp16+FP8 | fp16+NVFP4 | bf16+NVFP4 |
|---|---|---|---|---|---|---|
| constant | 158 s | 2.24× | 2.00× | 3.16× | 2.16× | 1.76× |
| cosine | 114 s | 1.84× | 1.98× | 2.63× | 2.21× | 2.11× |

**RTX PRO 6000 Blackwell**

| schedule | fp32 | bf16 | fp16 | fp16+FP8 | fp16+NVFP4 | bf16+NVFP4 |
|---|---|---|---|---|---|---|
| constant | 135 s | 2.13× | 2.06× | 2.05× | 1.64× | 2.20× |
| cosine | 194 s | 2.23× | 2.19× | 2.58× | 2.05× | 2.11× |

