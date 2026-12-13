Baseline: `cpu: cpu`; candidate: `cuda: Tesla T4`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 2pl_n100000_j50 | none | plain | 6.122 | 1.338 | 4.58x | 12.01 | 9.12 | 30 / 30 | 267 | 9.3e-10 |
| 2pl_n100000_j50 | none | squarem | 4.721 | 1.222 | 3.86x | 10.93 | 8.78 | 8 / 8 | 267 | 4.7e-10 |
| 2pl_n100000_j50 | oakes | plain | 6.903 | 1.548 | 4.46x | 17.14 | 14.05 | 30 / 30 | 267 | 0.0e+00 |
| 2pl_n100000_j50 | oakes | squarem | 6.112 | 1.476 | 4.14x | 15.85 | 13.62 | 8 / 8 | 267 | 4.7e-10 |
| mirt2_2pl_n10000_j30 | none | plain | 2.916 | 0.397 | 7.35x | 11.05 | 7.94 | 20 / 20 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | none | squarem | 2.244 | 0.293 | 7.66x | 8.84 | 8.59 | 5 / 5 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | oakes | plain | 3.909 | 0.545 | 7.17x | 15.01 | 14.63 | 20 / 20 | 253 | 0.0e+00 |
| mirt2_2pl_n10000_j30 | oakes | squarem | 2.829 | 0.496 | 5.70x | 14.37 | 14.93 | 5 / 5 | 253 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | none | plain | 12.322 | 1.042 | 11.83x | 20.31 | 10.91 | 21 / 21 | 706 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | none | squarem | 7.772 | 0.630 | 12.33x | 15.74 | 9.87 | 4 / 4 | 706 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | oakes | plain | 14.411 | 1.590 | 9.06x | 28.01 | 17.26 | 21 / 21 | 706 | 0.0e+00 |
| mirt3_2pl_n10000_j30 | oakes | squarem | 10.192 | 1.249 | 8.16x | 23.55 | 18.31 | 4 / 4 | 706 | 0.0e+00 |
