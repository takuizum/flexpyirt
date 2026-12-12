Baseline: `cpu: cpu`; candidate: `cuda: NVIDIA L4`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| manygroups_2pl_g10 | none | plain | 0.433 | 0.296 | 1.46x | 3.15 | 8.29 | 200 / 200 | 224 | 3.6e-12 |
| manygroups_2pl_g10 | none | squarem | 0.182 | 0.139 | 1.32x | 3.01 | 8.20 | 18 / 18 | 224 | 0.0e+00 |
| manygroups_2pl_g50 | none | plain | 4.082 | 1.387 | 2.94x | 6.91 | 9.49 | 777 / 777 | 225 | 0.0e+00 |
| manygroups_2pl_g50 | none | squarem | 1.166 | 0.464 | 2.51x | 4.06 | 9.20 | 58 / 58 | 225 | 7.6e-08 |
| manygroups_2pl_g200 | none | plain | 33.761 | 5.579 | 6.05x | 36.55 | 13.71 | 1440 / 1440 | 197 | 5.8e-11 |
| manygroups_2pl_g200 | none | squarem | 10.213 | 1.878 | 5.44x | 13.17 | 10.56 | 118 / 108 | 197 | 1.3e-03 |
