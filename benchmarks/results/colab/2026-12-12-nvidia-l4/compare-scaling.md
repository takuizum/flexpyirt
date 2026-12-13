Baseline: `cpu: cpu`; candidate: `cuda: NVIDIA L4`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2pl_n100000_j50 | none | plain | 3.436 | 1.079 | 3.18x | 5.61 | 8.71 | 30 / 30 | 267 | 9.3e-10 |
| 2pl_n100000_j50 | none | squarem | 2.801 | 1.021 | 2.74x | 5.30 | 8.86 | 8 / 8 | 267 | 4.7e-10 |
| 2pl_n100000_j50 | oakes | plain | 3.972 | 1.154 | 3.44x | 7.33 | 21.90 | 30 / 30 | 293 | 9.3e-10 |
| 2pl_n100000_j50 | oakes | squarem | 3.253 | 1.139 | 2.86x | 6.97 | 21.52 | 8 / 8 | 293 | 4.7e-10 |
| mirt2_2pl_n10000_j30 | none | plain | 1.132 | 0.264 | 4.29x | 3.86 | 10.58 | 20 / 20 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | none | squarem | 0.907 | 0.226 | 4.01x | 3.82 | 10.91 | 5 / 5 | 253 | 2.9e-11 |
| mirt2_2pl_n10000_j30 | oakes | plain | 1.317 | 0.319 | 4.13x | 5.65 | 23.13 | 20 / 20 | 273 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | oakes | squarem | 1.094 | 0.286 | 3.83x | 5.65 | 22.62 | 5 / 5 | 273 | 2.9e-11 |
| mirt3_2pl_n10000_j30 | none | plain | 5.526 | 0.636 | 8.69x | 8.98 | 12.71 | 21 / 21 | 706 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | none | squarem | 3.332 | 0.420 | 7.93x | 6.97 | 13.04 | 4 / 4 | 706 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | oakes | plain | 6.351 | 0.821 | 7.74x | 11.34 | 27.75 | 21 / 21 | 728 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | oakes | squarem | 4.064 | 0.598 | 6.80x | 9.70 | 27.82 | 4 / 4 | 728 | 0.0e+00 |
