Baseline: `cpu: cpu`; candidate: `cuda: NVIDIA A100-SXM4-40GB`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2pl_n100000_j50 | none | plain | 3.617 | 0.980 | 3.69x | 5.77 | 8.46 | 30 / 30 | 267 | 9.3e-10 |
| 2pl_n100000_j50 | none | squarem | 2.860 | 0.963 | 2.97x | 5.40 | 8.52 | 8 / 8 | 267 | 0.0e+00 |
| 2pl_n100000_j50 | oakes | plain | 4.025 | 1.009 | 3.99x | 7.67 | 15.80 | 30 / 30 | 293 | 9.3e-10 |
| 2pl_n100000_j50 | oakes | squarem | 3.451 | 1.020 | 3.38x | 7.07 | 16.31 | 8 / 8 | 293 | 4.7e-10 |
| mirt2_2pl_n10000_j30 | none | plain | 1.144 | 0.164 | 6.99x | 3.94 | 8.99 | 20 / 20 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | none | squarem | 0.920 | 0.153 | 6.01x | 3.90 | 9.56 | 5 / 5 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | oakes | plain | 1.326 | 0.189 | 7.02x | 5.83 | 17.19 | 20 / 20 | 273 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | oakes | squarem | 1.109 | 0.177 | 6.25x | 5.78 | 17.66 | 5 / 5 | 273 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | none | plain | 5.544 | 0.228 | 24.27x | 9.14 | 10.60 | 21 / 21 | 706 | 2.9e-11 |
| mirt3_2pl_n10000_j30 | none | squarem | 3.365 | 0.196 | 17.18x | 6.85 | 10.85 | 4 / 4 | 706 | 2.9e-11 |
| mirt3_2pl_n10000_j30 | oakes | plain | 6.134 | 0.321 | 19.13x | 11.58 | 19.42 | 21 / 21 | 728 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | oakes | squarem | 4.055 | 0.242 | 16.79x | 9.71 | 19.70 | 4 / 4 | 728 | 2.9e-11 |
