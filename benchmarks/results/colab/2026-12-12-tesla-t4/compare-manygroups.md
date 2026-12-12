Baseline: `cpu: cpu`; candidate: `cuda: Tesla T4`.

| case | SE | mode | base warm (s) | cand warm (s) | warm speedup | base cold (s) | cand cold (s) | iter base / cand | cand device peak (MiB) | abs dlogL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| manygroups_2pl_g10 | none | plain | 0.543 | 0.419 | 1.30x | 7.15 | 7.90 | 200 / 200 | 98 | 3.6e-12 |
| manygroups_2pl_g10 | none | squarem | 0.218 | 0.195 | 1.12x | 8.11 | 8.87 | 18 / 18 | 98 | 0.0e+00 |
| manygroups_2pl_g50 | none | plain | 9.687 | 2.312 | 4.19x | 15.83 | 9.97 | 777 / 777 | 106 | 1.5e-11 |
| manygroups_2pl_g50 | none | squarem | 2.239 | 0.706 | 3.17x | 10.38 | 9.88 | 58 / 58 | 106 | 2.8e-08 |
| manygroups_2pl_g200 | none | plain | 80.944 | 13.221 | 6.12x | 93.31 | 20.30 | 1440 / 1440 | 116 | 5.8e-11 |
| manygroups_2pl_g200 | none | squarem | 24.639 | 4.219 | 5.84x | 30.68 | 11.41 | 118 / 113 | 116 | 6.6e-04 |
