# Comparison with other libraries

English | [日本語](comparison.ja.md)

How flexpyirt compares with other IRT libraries in features and in speed.

## Features

What each library's own documentation states, as of 2026-11-25 (R
[mirt](https://cran.r-project.org/package=mirt) 1.48; on PyPI
[mirt](https://pypi.org/project/mirt/) 1.2.0, [IRTorch](https://pypi.org/project/irtorch/) 0.5.6,
[py-irt](https://pypi.org/project/py-irt/) 0.8.3, [girth](https://pypi.org/project/girth/) 0.8.0).
"—" means the documentation does not mention it, not that it is impossible. Corrections are
welcome on [GitHub Issues](https://github.com/takuizum/flexpyirt/issues).

| | flexpyirt | R mirt | mirt (Python) | IRTorch | py-irt | girth |
|---|---|---|---|---|---|---|
| Estimation | MML, Bock–Aitkin EM (SQUAREM, Anderson acceleration); MH-RM and SOMALA (minibatches) for multidimensional models | EM, MH-RM, MCEM / QMCEM, SEM | EM (SQUAREM), MH-RM, MCEM / QMCEM, Gibbs, GVEM (Rust core) | MML and JML by gradient descent, (variational) autoencoders | variational inference (Pyro) | MML, JML, conditional ML |
| Item models | Rasch, 2PL, 3PL, 4PL, GRM, GPCM, PCM, nominal | these and many more | these and more (5PL, rating scale, nested logit, GGUM, CDMs) | 1–3PL, GRM, GPCM, nominal, nested logit, spline / neural-network models | 1PL, 2PL, 4PL | Rasch, 1–3PL, GRM, PCM, GGUM |
| Multiple groups, DIF | ✓ | ✓ | ✓ | — | — | — |
| Fixed item parameter calibration | ✓ | ✓ | ✓ | — | — | — |
| Characteristic-curve linking | ✓ Haebara, Stocking–Lord, with SEs; also multidimensional | — (separate packages) | Stocking–Lord | linking through anchor items (splines, neural networks) | — | — |
| Latent density: histogram / Davidian / normal mixture | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | — | — | — | — |
| Multidimensional | exploratory and confirmatory (up to 9 factors with quasi-Monte Carlo quadrature), bifactor, two-tier | exploratory and confirmatory, bifactor, two-tier | exploratory and confirmatory, bifactor | several latent variables | — | multidimensional 2PL and GRM |
| Fit: $M_2$ / S-X2 / local dependence | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | — / — / Q3 | — | — |
| Standard errors of item parameters | Oakes, Hessian (exact by autodiff), sandwich, cross-product, Louis (MH-RM, SOMALA), bootstrap | many, incl. Oakes, Louis, sandwich | Louis / Oakes, sandwich, cross-product, bootstrap | — | — | bootstrap |
| Scoring | EAP, MAP, ML, WLE, plausible values, summed-score EAP | the same and more | EAP, MAP, ML, WLE, plausible values | ML, EAP, MAP, neural network | — | ML, MAP, EAP |
| GPU | ✓ (JAX) | — | ✓ (PyTorch, optional) | ✓ (PyTorch) | — | — |
| Checked numerically against R mirt | ✓ ([accuracy and validation](accuracy.md)) | (reference) | — | — | — | — |
| License | MIT | GPL (≥ 3) | MIT | MIT | MIT | MIT |

MCEM estimation and cognitive diagnosis models are out of scope for flexpyirt for now. The [features](features.md) page lists what flexpyirt supports in
detail and what it does not support yet.

## Performance

### Estimation time against other libraries

All packages fit the same simulated data with `TOL = 1e-4` and 61 quadrature points, without
standard errors, and each time is the median of repeated runs after a first call
([results and settings](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-libraries.md); Apple M3, 8 cores). Two times are shown: wall time, and CPU time summed
over all threads, which takes away the advantage of a package that uses several cores.

![Estimation time of flexpyirt, R mirt, TAM, ltm, Python mirt and IRTorch](images/benchmarks/libraries.png)

Wall time / CPU time in seconds. "—": the package has no such model. "*": the fit did not converge,
or its log-likelihood ended more than 0.5 below flexpyirt's.

| Case | flexpyirt | flexpyirt (SQUAREM) | mirt (Python) | IRTorch | R mirt | TAM | ltm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2PL (1000 × 20) | 0.017 / 0.021 | 0.015 / 0.018 | 0.006 / 0.038 | 1.6 / 5.8 | 0.065 / 0.064 | 0.033 / 0.034 | 0.88 / 0.88 |
| 2PL (5000 × 40) | 0.071 / 0.12 | 0.055 / 0.089 | 0.050 / 0.36 | 19 / 75 * | 0.48 / 0.48 | 0.50 / 0.50 | 13 / 13 |
| 2PL (20000 × 40) | 0.22 / 0.42 | 0.15 / 0.27 | 0.34 / 2.5 | 74 / 284 * | 1.1 / 1.1 | 1.8 / 1.8 | 63 / 61 |
| GRM K=4 (2000 × 20) | 0.055 / 0.081 | 0.041 / 0.057 | 0.094 / 0.13 | 1.2 / 3.9 * | 0.21 / 0.21 | — | 5.6 / 5.5 |
| 3PL (5000 × 30) | 0.11 / 0.19 | 0.068 / 0.11 | 0.10 / 0.57 | 2.2 / 7.5 * | 1.2 / 1.2 | 34 / 34 * | 13 / 13 |
| 2-group 2PL (2×3000 × 30) | 0.14 / 0.34 | 0.065 / 0.14 | 0.30 / 1.1 | — | 1.1 / 1.1 | 2.3 / 2.3 | — |

- **CPU time**: flexpyirt is the shortest in every case.
- **mirt (Python)**: it has a Rust core that runs on several cores, and it is the closest in wall
  time. It is faster than flexpyirt on the smallest 2PL and about as fast on the 2PL with 5000
  persons. flexpyirt with SQUAREM is faster on the larger 2PL, the GRM, the 3PL and the two-group
  model. Its CPU time is 2–9 times flexpyirt's (with SQUAREM).
- **R mirt and TAM**: they run on one core. Their wall time is 4–18 times (R mirt) and 2–35 times
  (TAM) flexpyirt's with SQUAREM. TAM did not converge on the 3PL within 2000 iterations.
- **ltm**: it reaches the same estimates but takes 60–420 times as long.
- **IRTorch**: it maximizes the likelihood by gradient descent without a convergence tolerance and
  stopped 0.2–7 short of the maximum of the log-likelihood.

The packages do not all offer the same settings: mirt (Python), ltm and IRTorch take Gauss–Hermite
points rather than equally spaced points on `[-6, 6]`, and IRTorch fits the GRM and the 3PL with
quasi-Monte Carlo integration because it diverges with Gauss–Hermite points there. The results page
lists the settings of each package.

### First call and standard errors

flexpyirt compiles the model with JAX/XLA on the first call of each model shape, which takes about
1 to 2.5 seconds. R `mirt` is faster for a single such fit without standard errors; once compiled,
flexpyirt is faster in every tested case, also with standard errors
([comparison with R mirt on an Apple M5](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-11-21-apple-m5.md); `0.12×–0.60×` of `mirt` time).

Times on a CPU, a GPU and with larger and multidimensional models are on the
[performance](performance.md) page.
