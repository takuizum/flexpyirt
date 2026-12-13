Baseline: `cpu: cpu`; candidate: `cuda: NVIDIA A100-SXM4-40GB`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| manygroups_2pl_g10 | none | plain | 0.434 | 0.279 | 1.55x | 3.21 | 7.52 | 200 / 200 | 208 | 3.6e-12 |
| manygroups_2pl_g10 | none | squarem | 0.183 | 0.152 | 1.21x | 3.10 | 7.74 | 18 / 18 | 208 | 0.0e+00 |
| manygroups_2pl_g50 | none | plain | 4.266 | 0.977 | 4.36x | 6.98 | 8.22 | 777 / 777 | 209 | 2.9e-11 |
| manygroups_2pl_g50 | none | squarem | 1.175 | 0.367 | 3.20x | 4.13 | 7.81 | 58 / 58 | 209 | 2.8e-08 |
| manygroups_2pl_g200 | none | plain | 34.699 | 2.714 | 12.79x | 37.28 | 10.77 | 1440 / 1440 | 213 | 5.8e-11 |
| manygroups_2pl_g200 | none | squarem | 10.517 | 1.137 | 9.25x | 13.48 | 9.89 | 118 / 109 | 213 | 6.5e-04 |
