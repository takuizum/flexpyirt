# Validation plan (numerical agreement with R mirt)

English | [日本語](VALIDATION.ja.md)

## Approach
- Reference values come from R `mirt` and are committed as JSON in `tests/reference/`. CI does not
  run R.
- A path that starts with `flexpyctt/` is in the flexpyctt repository
  ([takuizum/flexpyctt](https://github.com/takuizum/flexpyctt)), where the tools without a fitted
  model and their reference values live (DESIGN.md §16.24).
- Generator scripts are `validation/r/<case>.R`. Each writes the R version, the mirt version and
  mirt's commit SHA into the JSON's `meta` (see "R and mirt versions" below).
- Comparisons use **the same conditions**: the same quadrature (e.g. 61 equally spaced points on
  $[-6,6]$), the same convergence criterion (a strict `TOL` on the mirt side, e.g. 1e-8), no
  acceleration, the same priors.
- Data are both simulated (fixed seeds) and public (e.g. mirt's bundled `LSAT7`, `Science`,
  `SAT12`).

## R and mirt versions
- **Policy (#74)**: references are generated with the latest R mirt on GitHub
  (`philchalmers/mirt`, default branch), not with a CRAN release, so a fix or a regression in mirt
  shows up here before it reaches CRAN. Every reference JSON records `mirt_version` and
  `mirt_sha` (the commit, `packageDescription("mirt")$RemoteSha`) in its `meta`;
  `tests/test_reference_meta.py` and `tests/test_reference_provenance.py` reject a reference
  without a commit SHA, a script that does not load mirt through `validation/r/setup.R`, and a
  script missing from `validation/r/run_references.sh`.
- **Regenerating**: `Rscript validation/r/install_mirt.R [ref]` installs mirt from GitHub into the
  user library (or `FLEXPYIRT_R_LIB`; to keep it inside the checkout, use
  `FLEXPYIRT_R_LIB=validation/r/lib`, which is git-ignored, so the installed library is never
  committed); `validation/r/run_references.sh` reruns every script that
  uses mirt, in two stages (the second reads JSON written by the first; `JOBS` sets the
  parallelism). `validation/r/setup.R` stops if the mirt it would load has no `RemoteSha`.
- **Scheduled check**: `.github/workflows/mirt-head.yml` (weekly and on demand, separate from the
  test CI, which still never runs R) installs R and mirt HEAD, reruns the scripts, and in a second
  job does the same with the commit the committed references record (the *baseline*, same kind of
  machine). `scripts/compare_references.py` compares the committed JSON with the HEAD JSON (SEs
  1e-3 relative, log-likelihoods and fit statistics 1e-6 relative, other values 1e-5 absolute +
  1e-6 relative, i.e. the strictest entry of the tolerance table for each kind), attributes each
  difference to mirt or to the machine with the baseline, and lists the failed scripts with their R
  error. The whole test suite runs on the HEAD references. On drift caused by mirt, a failed test or
  a failed script it opens an issue (or comments on the open one). References are never updated
  automatically.
- **Updating the references** (on an issue from the check, or to adopt a mirt change):
  1. `validation/r/compare_versions.sh <mirt commit>` installs that commit and the committed one
     into separate libraries (`$HOME/R/mirt-gh-<sha7>`), regenerates everything with both on copies
     of the repository files, and writes `validation/r/work/drift.md`. No library in use and no file
     in `tests/reference/` is changed. It takes a few hours (`m4_mirt_multigroup` alone takes
     hours); pass script names to run only some.
  2. Read the failed scripts first: a failed script leaves its committed files in place, so they are
     not compared. A script that stops at its own assertion usually says that mirt changed the
     behaviour the script relies on (often a fix of a known mirt bug: #357–#362, #367–#370, before them #20).
  3. Classify every file with differences from mirt: a regression in mirt, a fix of a known mirt
     bug (#357–#362, #367–#370), an intended change of behaviour, or a weakness of our script (a random start, a
     value at mirt's convergence tolerance). Differences marked *machine* need no explanation from mirt.
  4. Fix the scripts and rerun them, together with the second-stage scripts that read their output.
     When everything is classified, adopt the whole regenerated set (copy it from
     `validation/r/work/new/tests/reference/`), so that all files are from one commit and the next check
     has one baseline. Update the tests to assert the new agreement, and record the drift below.
     A test tolerance changes only with a written reason.
  5. Run the test suite, and open a PR.
  A failed script does not stop the others (`run_references.sh` runs both stages and exits non-zero
  at the end).
- **Current references**: R 4.6.2, mirt 1.49.4 at `f953e29` (philchalmers/mirt; its NEWS calls the
  version 1.50; #307). Every reference that uses mirt is from this commit, so that the next check has
  one baseline, except V78 (1.48.7, `c917f79`; the reason is in the table below). The scripts that call no mirt function (V63, V67, V68, V69a, V70–V72, V79, V80, V86, V100)
  record the mirt that was installed when they last ran. From #74 to #307 the references came
  from 1.48.5 (`2b342bb`) and, for four files, 1.48.7 (`c917f79`).
  Before #74 they came from CRAN mirt 1.46.1 (V1–V13, `v14_mirt2d`, V16–V20, V22, V23, `v26_local_dependence`, V31, V32, V43) and
  1.48 (the rest).
  The flexpyctt references V24 (`v24_polychoric`) and V27 (`v27_detect`) load mirt only for its
  bundled LSAT7 / Science data (the values come from lavaan, psych and sirt), so they are not
  regenerated on mirt HEAD and do not record `mirt_sha`.
- **Drift found when regenerating on mirt 1.48.5 (`2b342bb`, #74)**: all references were
  regenerated and compared with the committed ones (`scripts/compare_references.py`). Item
  parameters, latent parameters, SEs, log-likelihoods, EAPs and fit statistics of every case
  moved by less than the drift tolerances above, except:
  - **V18 (`v18_m2`)**: mirt's raw `M2()` for `threepl` (64.82 → 68.106) and `gpcm_sim`
    (5.266 → 5.901) now equals the exact R recomputation (rel. < 1e-9): the `dP()` derivative
    bugs (#20 items 14–15) are fixed upstream (philchalmers/mirt `337ada6`). The test now asserts
    the equality instead of the old > 4% / > 10% gaps. `rasch_free_var` is unchanged (item 16).
  - **V7c (`v7_3pl_map`)**: mirt's own BFGS run under the `expbeta` prior, recorded as a
    diagnostic, now reaches the exact MAP (log-posterior deficit 40.9 → 4.7e-8): the prior
    derivatives are on the logit scale since `eedbd05` (#20 item 1). The test now asserts that
    flexpyirt and mirt's BFGS agree. The exact MAP and SEs that V7 compares with are unchanged.
  - **V13 (`v13_fscores`, 3PL case)**: the generator drops patterns whose mirt ML score is finite
    with an `NA` SE (#20 item 5); on 1.48.5 two fewer patterns hit it (114 instead of 112 scored
    patterns). The other scores are unchanged.
  - **V14 ML/WLE (`v14_mirt_mlwle`) and V53 (`v53_person_fit`)**: ML scores of patterns whose
    ML diverges moved by up to 6e-4 in absolute value (θ between −14 and ±20, near the bound
    mirt's optimizer stops at), and in the multidimensional ML of V14 one coordinate of 14
    patterns switched between a large finite value (θ ≈ −14 to −20, SE 0 or `NA`) and −∞ (10
    to −∞, 4 back to finite). The tests compare these patterns by their non-finite / boundary
    status, not by value, so no tolerance changed.
  - **V15 multiple-group S-X2 (`v15_sx2_multigroup`) and V42 (`v42_m2_groups_missing_map`)**:
    multiple-group estimates moved by up to 1.1e-5 (focal mean of `science_grm_2g`) and 2e-5,
    below the 1e-4 parameter tolerance; S-X2 by up to 1.3e-5 relative. One tolerance changed
    (#143): mirt stops short of the MLE on a flat ridge in `science_grm_2g`, and on 1.48.5 its
    focal mean is 1.9e-5 from flexpyirt's (8.2e-6 on 1.48), so the focal mean / variance check of
    that refit goes from 1e-5 to 5e-5. The log-likelihood checks (rel. 1e-9, flexpyirt's higher)
    are unchanged.
  - **Run diagnostics**: EM iteration counts and timings of the V22 mixture fits, `nlm`
    convergence codes of V20 and the R-side optimizer iterations of V19, and one random-start
    row of V23 (`alt_starts`: mirt HEAD's random starting values differ; the default-start NR
    still stops at the saddle, #20 item 21a). Not compared since #74.
  - JSON layout only: matrices in `v6_twogroup_fipc_eh` are written one row per line (same content).

  No other test tolerance was changed. The #20 issues were re-checked on 1.48.5: items 1, 14 and 15
  are fixed upstream; all the others behave as on 1.48 (re-check posted on #20).
- **Drift found on mirt 1.48.7 (`c917f79`, #264)**: the scheduled check (run 48093359034, R 4.6.2)
  changed 17 of 119 files. Three contain fixes in mirt; their references were replaced by the files
  that run wrote, and the tests now assert the agreement. The other 14 do not come from mirt and
  stay at 1.48.5. Classification per file is in #264.
  - **V75 (`v75_exploratory`, case `gpcm_2d`)**: `coef(rotate = )` and `fscores()` of an exploratory
    GPCM model now use the fitted model (philchalmers/mirt `ced91ea`): the rotated slopes no longer
    carry the factor $\sqrt{(K-1)\,1.702}$ (1.845 for $K=3$) and the row sign of the standardized
    loadings. The test compares the rotated slopes directly (observed $\le9\times10^{-7}$; promax
    $5\times10^{-4}$) and now also the GPCM EAPs, unrotated ($2\times10^{-7}$) and rotated
    ($\le10^{-6}$; promax $6\times10^{-4}$), with the tolerances of the 2PL and GRM cases. The
    unrotated first slopes have the opposite sign in the new file (first factor reflected, same
    log-likelihood to 13 digits): this comes from the machine, not from mirt (`2b342bb` and
    `c917f79` give the same signs on one machine), and the tests align the signs.
  - **V60 (`v60_qmc`, `mirt_qmcem`)**: mirt's `QMCEM` no longer double-weights the latent density
    (philchalmers/mirt `5e02e1d`). Its correlations went from 0.91–0.97 to 0.29–0.58 and its
    log-likelihood from −24571.62 to −24319.71 (EM on the $13^4$ grid: −24319.78). The record of
    the failure became a comparison with flexpyirt at the V60 tolerances (observed: estimates
    $4.1\times10^{-3}$, correlations $1.6\times10^{-3}$, log-likelihood 0.41).
  - **V62 (`v62_latent_regression`)**: mirt's `SE.type = "Richardson"` SEs of the regression
    coefficients now equal the inverse Hessian of its log-likelihood (philchalmers/mirt `6aa02d9`,
    found by installing `2b342bb`, `5e02e1d` and `6aa02d9` on one machine): 2PL 0.0357 / 0.0677 →
    0.0371 / 0.0681, GRM 0.0334 / 0.0606 → 0.0349 / 0.0620, Rasch 0.0547 → 0.0454. A new test
    compares flexpyirt's Oakes SEs of the coefficients with them (1e-6 relative; observed
    $3.4\times10^{-8}$). The Oakes SE of the Rasch residual variance also moved (0.0948 → 0.1081;
    flexpyirt 0.1077) and the Oakes SEs of the coefficients did not (still too small), so the other
    SEs are still checked through the log-likelihood.
  - **Not caused by mirt (not adopted, except `v78_mhrm`)**: `v13_fscores`, `v14_mirt_mlwle`, the three `v19_davidian_*`,
    `v23_nominal_science`, `v26_local_dependence_extensions`, `v40_linking_multidim`,
    `v42_m2_groups_missing_map` and `v53_person_fit` drift by the same amounts in a run at the
    committed commit `2b342bb` (run 46327804862, whose files equal this run's), so they follow
    the machine, not mirt: ML scores at the optimizer's bound, one pattern more or less
    with an `NA` SE, run diagnostics, a random start, and values at mirt's convergence tolerance.
    `v65_wald_plci` (3PL profile-likelihood bounds, up to $5\times10^{-4}$; test tolerance
    $10^{-2}$), `v87_latent_regression_downstream` ($M_2$ from a numerical Jacobian, $3\times10^{-5}$
    relative; test tolerance $10^{-4}$), `v88_exploratory_items` (the 4PL fit mirt does not converge
    on, with the factors reflected) and `v78_mhrm` are identical for `2b342bb` and `c917f79` on one
    machine. For `v78_mhrm` that machine's values equal the CI's, and the committed file is the one
    that differs (another Monte Carlo path at the same seeds: log-likelihoods
    −29148.1 / −29154.6 / −29143.2 against −29154.2 / −29150.5 / −29152.4). The file is replaced
    with the reproducible one (the same values at `2b342bb`, `e49ff53` and `c917f79`, on the CI
    runner and on a Mac), and V74c / V78c were re-measured on it (2026-12-09). The seeds are closer
    to each other (largest SD over items: intercepts 0.021 → 0.019, communalities 0.020 → 0.011,
    aligned oblimin loadings 0.013 → 0.010). V78c: intercepts 0.037 → 0.049, communalities
    0.032 → 0.035, loadings 0.053 → 0.056 (tolerance 0.06). V74c: intercepts 0.035 → 0.031,
    communalities 0.027 → 0.029, the worst seed's loadings 0.056 → 0.054 (tolerance 0.08). Both
    tests pass as they are.

  No test tolerance was changed.

- **Drift found on mirt 1.49.4 (`f953e29`, #307)**: the scheduled check on 1.49.3 (run 50683201507)
  had seven failed scripts, and because a failure in the first stage stopped the second one, 33
  files were not rewritten and looked like "no drift"; its header showed the version of the first
  file, which was one of them. The check now runs both stages, counts the versions over all files and
  lists the failed scripts. Classification:

  | Files | What changed | Class |
  |---|---|---|
  | V12 (`m4_irtpars`, failed) | the SE of the GPCM's $b_1$ is the delta method's (`6682add`, #20 item 4) | known bug fixed |
  | V18, V39, V42 (`m6_m2_groups_missing_map`, failed) | `M2()` has the free latent parameters in $\Delta_2$, weights the groups, uses the covariance of the margins under missing data and handles the rank of the polytomous null model (#20 items 16 and 17) | known bug fixed |
  | V7a, V7b | Richardson SEs include the priors; the sign of the `lnorm` Hessian (#20 items 3 and 2) | known bug fixed |
  | V89 (priors case) | Oakes SEs with `lnorm` priors, as V7b | known bug fixed |
  | V19a, V19b | `dentype = "Davidian-k"` standardizes the curve itself and reaches the exact MMLE (it was 21 and 139 log-likelihood units below; #20 item 18) | known bug fixed |
  | V22 | mixture Oakes SEs are the observed-information SEs (`3e5a9e5`, #20 item 23) | known bug fixed |
  | V23 | NR leaves the saddle, so every start reaches the maximum (`3e9624b`); ML scores of all-lowest / all-highest patterns with an interior maximum are finite (#20 item 21) | known bug fixed |
  | V62 | Oakes SEs of the regression coefficients, when the residual variance is fixed (with a free one, Rasch, still 0.0480 against 0.0454) | known bug fixed |
  | V66 (record of `lagrange()`) | the information belongs to the right model (`242212f`, `a8c7dd5`); splitting an equality across groups still uses only the released scores | known bug partly fixed |
  | V20, V69, V87 (failed), V21, V54, V57, V62, V85, V91 | normalization of the latent density (below) | intended change |
  | V6 (`m3_eh`, failed), V35 (EH case) | the EM stops only when the histogram, too, has settled to `TOL` | intended change |
  | V60 (`mirt_qmcem`) | the default number of QMC points is 5,000 again (`f134f60`); the script now asks for 10,000 | intended change |
  | V85 (failed) | the Oakes information of a two-factor latent regression with a free correlation cannot be inverted; in a small example ($N=400$) the SE of the correlation is 0.022, below the 0.042 it would have with $\boldsymbol\theta$ observed. The script needed those SEs only for the record and no longer asks for them | regression in mirt |
  | V65 (3PL) | `PLCI.mirt()` stops early on the lower end of t04.d (0.890; −0.072 on 1.48.5, and flexpyirt's end point gives the cut-off on a refit) | regression in mirt |
  | V38, V40, V74, V75, V88 | values at mirt's convergence tolerance, near-zero $X^2$ and covariances, reflected factors (V88: the 4PL fit mirt does not converge on) | no real change |
  | V26 (M7) | the empirical-histogram and Davidian cases follow V6 and V19; mirt's Davidian estimates are now standardized (mean 0, variance 1), which the script records, and the test takes the sum of the grid weights out of the two-group log-likelihood (1.5e-4 in the GRM case, exactly). With free correlations on coarse grids the estimates move too (three factors: correlations by up to 2.3e-3, log-likelihood 5.5e-4); the test fixes the parameters at mirt's estimates | as V6 and V19; the rest no real change |
  | V13 (3PL), V14, V53 | ML scores of patterns whose ML diverges switch between the bound ($\pm20$) and $\pm\infty$; V13 has one pattern fewer. These values flip with the mirt version on one machine and with the machine on one version (#264) | no real change |
  | V19c | differs between machines, not between versions | machine |
  | V78 | the machine used here follows another Monte Carlo path than the CI runner, on 1.48.5 as on 1.49.4; the CI values are the same on 1.48.7 and 1.49.3, so the committed file (#264) is kept | machine, not adopted |

  - **Normalization**: since 1.49 mirt divides a normal latent density on the grid by the sum of the
    $N(0,\mathbf I)$ density over the grid, not by its own sum. The weights then sum to 1 only up to the mass
    outside the grid. The estimates do not change (the constant drops out of the M-step), but
    log-likelihoods and SEs do when a density with a free mean or variance is cut off: 6.8e-4 in the
    log-likelihood of V87 on $[-6,6]$, reproduced exactly from mirt's stored prior, and 5e-3
    relative in the SE of a focal variance of 1.6 in V21. flexpyirt keeps the normalized
    weights (DESIGN §4). The scripts use grids on which nothing is cut off: V21 $[-9,9]$ (81 points per
    dimension), V54 (single group), V57, V62, V69, V87 and V91 $[-10,10]$ (101 points), V42 $[-8,8]$ (81 points, 41 per
    dimension) and V85 $[-8,8]$ (41 per factor); the V20
    script compares its weights with the normalized prior. V87 scores infit, outfit and person fit on the
    grid of the fit (mirt's default is $[-6,6]$).
  - **V6**: `TOL` is 5e-7 (1e-9 before; also V35's EH case, 1e-7 before). The weights creep along a flat
    ridge, and mirt now waits for them: V6a takes 30,814 cycles for 1e-6 and 45,932 for 5e-7.
  - Tests that asserted a mirt bug now assert the agreement (V7, V12, V18, V19, V22, V23, V39, V42,
    V62), and V21 compares every parameter on its wide grid (the block left out before was an effect
    of the old grid), and V66 compares with mirt's own `lagrange()` when a fixed parameter is released (2e-5 relative,
    a new check; measured 9.4e-6). V65 excludes the lower end of t04.d from the comparison and checks it
    through the refit instead. V75's GPCM fit can end in the mirror image (both factors reflected, same
    log-likelihood; the machine decides, as on 1.48.7), so its test aligns one sign per factor for the rotated slopes and the EAPs together.

  No existing test tolerance was changed.

## Tolerances (initial values, revised as needed)
| Quantity | Tolerance (max. absolute difference) |
|---|---|
| Log-likelihood | 1e-6 (relative) |
| Item parameters (internal scale $a, d$) | 1e-4 |
| Latent-distribution parameters (mean, SD) | 1e-4 |
| Standard errors | 1e-3 (relative) |
| EAP | 1e-5 |
| MAP / ML / WLE ($\theta$) | 1e-4 |
| MAP / ML / WLE (SE) | 1e-3 (relative) |
| Scale linking $(A, B)$ / criterion, on identical item estimates | 1e-9 / 1e-9 (relative) |
| Scale linking delta-method SE / `vcov`, on identical estimates and covariance | 1e-5 (relative) |
| Scale linking $(A, B)$ / criterion / SE, end-to-end (calibration + linking) | 1e-6 / 1e-5 (relative) / 1e-3 (relative) |
| Polychoric correlation vs lavaan / psych; thresholds; smoothing vs `cor.smooth` (both implementations) | 1e-6 / 1e-3; 1e-12; 1e-12 |
| flexpyctt (NumPy) vs flexpyirt (JAX) polychoric correlation on the V24 cases; $\Phi_2$ by Owen's $T$ vs Plackett's integral | 1e-9, equal flags; 1e-14 |
| EKC, MAP, observed eigenvalues on the same matrix; normal reference mean / 95th percentile | 1e-11; $\lvert z\rvert\le4.5$ / 6e-3 |
| LD $X^2$ / $G^2$; signed $V$, Q3 (refitted models); model-based PA observed / simulated mean / 95th percentile | 1e-5 (relative) and 1e-8 absolute (#152: an LSAT7 pair with $X^2\approx10^{-5}$ moves by 2e-10 with the EM stopping point); 1e-6; 2e-4 / $\lvert z\rvert\le4.5$ / 0.02 |
| DETECT conditional covariances, indices (both halves), Ward heights | 1e-12 |
| EFA implied $\Lambda\Lambda^\top$ / communalities; CAF, CFI, RMSEA; $\chi^2$; Hull fit / $st$ | 1e-4; 2e-4; 1e-4 (relative); 1e-5 / 1e-2 (relative) |
| CD: PAF $\Lambda\Lambda^\top$; one-factor population from the same draws; rank-sum $p$; mean RMSE (retained $k$ / the rejected extra $k$) | 1e-12; exact; 1e-10 (relative); 15% / 60% (relative) |
| DIMTEST (simulation study; small version in the tests): type I error at .05 / power | $\le 0.15$ of 20 / $\ge 8$ of 10 |
| Observed-score DIF: MH / GMH statistics, $\hat\alpha_{MH}$, its log variance, Mantel statistic, cumulative odds ratio and its SE; logistic LRT, $\Delta R^2$, coefficients / SEs and Wald; flags and purification paths | 1e-10 (relative); 1e-8 / 1e-6 (relative); equal |
| Cross-product / sandwich covariance at mirt's estimates (entries relative to $\sqrt{v_{ii}v_{jj}}$); parameters / SEs end-to-end | 1e-9 / 1e-6; 1e-6 / 1e-5 (relative) |
| Classical item analysis (alpha, standardized alpha, if-deleted values, Feldt interval, item–total / item–rest, point-biserial, two-step polyserial / biserial, keyed scores, option statistics) vs psych / ltm / polycor / base R; omega total and its loadings vs psych | 1e-12 (scores exact); 1e-6 / 1e-5 |
| Person / item fit at mirt's $\theta$ ($l_z$, infit, outfit, $z$); $l_z^*$ vs the R recomputation; end-to-end with flexpyirt's own estimates | 1e-9 (relative); 1e-7; 1e-4 |
| Rotation on identical loadings (V76a): rotated loadings, $\boldsymbol\Phi$, criterion value | 1e-6, 1e-6, 1e-8 (relative) |
| Rotated results end-to-end against mirt (V76b): loadings / $\boldsymbol\Phi$; rotated EAP | 1e-4 (promax 1e-3); 1e-4 |
| Rotated SEs against the R numerical delta method (V77) | 5e-3 (relative) |
| MH-RM (V74; Monte Carlo, tolerances from the spread over seeds): estimates against BA-EM / mirt EM; Louis SEs against Oakes; log-likelihood at the MH-RM estimate on the same quadrature | 0.06 (absolute) for $D\le3$, 1 SE for weakly determined parameters at $D=6$; 6% (relative; 10% for exploratory GPCM); 0.5 below the maximum (3.0 with adaptive QMC) |

## Cases (by milestone)
| ID | Contents | mirt call | MS |
|---|---|---|---|
| V1 | 2PL, single group (LSAT7) | `mirt(LSAT7, 1, "2PL", SE=TRUE, SE.type="Oakes")` | M1 |
| V2 | Rasch, single group | `mirt(..., "Rasch")` | M1 |
| V3 | GRM, single group (Science) | `mirt(Science, 1, "graded")` | M2 |
| V4 | 2PL, two groups, partial anchors, focal group free | `multipleGroup(..., invariance=c(anchors, "free_means","free_var"))` | M2 |
| V5 | FIPC (fixed items + latent distribution estimated) | `pars='values'` with `est=FALSE` | M2 |
| V6 | EH under FIPC (single group, two groups) | `mirt(..., dentype = "EH", pars = <bank fixed>)` / `multipleGroup(...)` | M3 |
| V7 | 3PL + priors (MAP) | equivalent of `PRIOR = (1-30, g, expbeta, ...)` in `mirt.model` | M3 |
| V8 | GPCM and PCM (Science + simulated) | `mirt(..., "gpcm")` / `mirt(..., "Rasch")` (polytomous) | M3 |
| V9 | Missing data (MAR) | data with NA | M2 |
| V10 | SE (Oakes; crossprod / sandwich are V35) | `SE.type=` | M1–M3 |
| V11 | 3PL and 4PL, single group (simulated) | `mirt(..., "3PL")` / `mirt(..., "4PL")` | M3 |
| V12 | Display IRT thresholds and delta-method SEs (2PL, Rasch, GRM, GPCM, PCM, 2-group 2PL) | `coef(m, IRTpars = TRUE, printSE = TRUE)` | M4 |
| V13 | Ability scoring: MAP, ML, WLE (2PL, GRM, GPCM, 3PL, 2-group, missing) | `fscores(m, method = "MAP"/"ML"/"WLE", response.pattern = ..., full.scores.SE = TRUE)` | M4 |
| V15 | S-X2 item fit (GRM, GPCM, PCM with free variance, 3PL, FIPC 2PL; `mincell` 1 and 3; two-group 2PL and GRM, per group) | `itemfit(m, fit_stats = "S_X2")` | M5 |
| V16 | Equality constraints across items (LSAT7 common slope; 2PL + graded with cross-model constraints; two groups with anchors and a common slope) | `mirt(..., mirt.model("... CONSTRAIN = (1-5, a1)"))` / `multipleGroup(...)` | M5 |
| V17 | DIF likelihood-ratio tests on the V4 data (`add` for `a`+`d` and for `d`; `drop` for `a`+`d` from the fully invariant model) | `DIF(mg, which.par = ..., scheme = ...)` | M5 |
| V18 | M2 / M2* limited-information goodness of fit (LSAT7 2PL, simulated 2PL, 3PL, Rasch with free variance, GRM $K=3$, GPCM $K=4$) | `M2(m, quadpts = 61, theta_lim = c(-6, 6))` | M5 |
| V14 | Confirmatory 2–3D MIRT (2PL simple, 2PL cross-loading, GRM, 3D 2PL) | `mirt(..., mirt.model("F1 = ...\nF2 = ...\nCOV = F1*F2"), SE = TRUE, SE.type = "Oakes")` | M4 |
| V19 | Davidian-curve latent distributions (2PL $k=3$, GRM $k=2$, FIPC 2PL $k=3$ with free mean/var) | `mirt(..., dentype = "Davidian-k")` & `mirt(..., customGroup = ..., SE.type = "Oakes")` | M5 |
| V20 | Scale linking: Haebara & Stocking–Lord (non-symmetric & symmetric) + Ogasawara SEs (2PL, GRM, GPCM, 3PL, non-standard source grid, mixed 2PL + GPCM) | separate `mirt()` calibrations + base-R criteria via `probtrace()` / `expected.item()` | M5 |
| V21 | Multiple-group confirmatory 2D MIRT (simple structure, cross-loading; anchors on both factors, focal means/variances free) | `multipleGroup(..., invariance = c(anchors, "free_means", "free_var"))` with `COV = F1*F2` | M4 |
| V22 | Normal-mixture latent distributions (2PL $k=2$ bimodal, GRM $k=2$ with a small component, GPCM $k=3$) | `multipleGroup(..., dentype = "mixture-k", invariance = c(<all items>, "free_means", "free_var"))` on the image grid, plus an independent R implementation of the standardized likelihood (Newton polish, Richardson-Hessian SEs, EAP) | M5 |
| V23 | Nominal response model (Science; simulated with unordered/negative scoring coefficients; nominal + 2PL mixed; mostly non-monotone items; two-factor confirmatory) | `mirt(..., "nominal")` with `pars` starting at the GPCM point (or the best alternative start); `itemfit(fit_stats = "S_X2")` | M5 |
| V24 | Polychoric / tetrachoric correlations (simulated tetrachoric, mixed 2–5 categories, 10% MCAR, one-empty-cell 2 x 2 tables, LSAT7, Science) and smoothing | lavaan `lavCor(..., ordered = , missing = )`; psych `polychoric(..., smooth = FALSE, correct = 0)`, `cor.smooth()` | M5 |
| V25 | Number of dimensions: EKC, MAP (squared and fourth power), PCA / SMC eigenvalues on the V24 matrices; normal-data parallel-analysis references (3 sizes) | EFAtools `EKC()`, `PARALLEL()`; psych `vss()$map`; EFA.dimensions `MAP()`; independent R fourth-power MAP | M5 |
| V26 | Local dependence (LSAT7 2PL, Science GRM, simulated 2PL with a dependent pair and 5% MCAR) and model-based parallel analysis (LSAT7) | `residuals(m, type = "LD" / "LDG2" / "Q3")`; ltm `unidimTest(data = , thetas = cbind(d, a1), IRT = FALSE)` | M5 |
| V26 (M7) | Local dependence for two groups (2PL with 4% MCAR, GRM; two factors 2PL), `EmpiricalHistogram`, `DavidianCurve(2)`, `NormalMixture(2)` (V22a's estimates), two factors (2PL with a cross-loading and 3% MCAR, GRM) and three factors (2PL) | `residuals()` on `multipleGroup()`, `dentype = "EH"` / `"Davidian-2"` (`use_dentype_estimate = TRUE`; `Theta = fscores(m, use_dentype_estimate = TRUE)` for Q3) and `mirt.model()` fits; for the mixture a single-group mirt object with the mixture weights as its prior | M7 |
| V27 | DETECT: confirmatory (simulated 2D with true / wrong partitions, 1D, Science) and exploratory (simulated 3 clusters, given split) | sirt `conf.detect(use_sum_score = TRUE, smooth = FALSE)`, `expl.detect(use_sum_score = TRUE, estsample = )` | M5 |
| V28 | EFA (ULS, ML; every $k$ up to Hull's bound) and the Hull method (CAF, CFI, RMSEA) on the V24 matrices with $\ge 6$ variables and two simulated matrices | EFAtools `EFA(method = , rotation = "none")`, `HULL(method = , gof = )`; psych `fa(fm = "minres" / "ml", rotate = "none")` | M5 |
| V29 | Comparison data: PAF, the one-factor population generator from exported draws, rank-sum tests, `CD()` on 3-factor continuous, 2-factor ordinal and 1-factor binary data | EFAtools `.paf_iter`, `.simulate_cfm_empirical`, `CD()`; `wilcox.test(x, y, "less")` | M5 |
| V30 | DIMTEST: type I error and power (2PL; $N$ 1000–2000, $J$ 20–30; unidimensional and two dimensions correlated 0.7–0.8; 200 replications each) | none (no implementation outside DIMPACK): `flexpyctt/validation/simulation/dimtest_study.py` | M5 |
| V31 | Jackknife slope index (LSAT7 2PL, Science GRM, simulated 2PL with two dependent pairs and 5% MCAR, simulated GPCM with a dependent pair); the Newton and one-step approximations against the refit | `residuals(m, type = "JSI", fold = FALSE, TOL = 1e-10)` | M5 |
| V32 | Bifactor models with dimension reduction (2PL with three specific factors and three general-only items; GRM $K=4$ with three testlets) | `bfactor(data, model, itemtype = , SE = TRUE, SE.type = "Oakes", quadpts = 31)`; `fscores(method = "EAP", quadpts = 15)` | M7 |
| V33 | Two-tier models with dimension reduction (2PL with two correlated primary factors and three specific factors, one spanning both; GRM $K=4$ with a cross-loading item and two testlets) | `bfactor(data, model, model2 = mirt.model("F1 = ...\nF2 = ...\nCOV = F1*F2"), SE = TRUE, SE.type = "Oakes", quadpts = 15)`; `fscores(method = "EAP")` | M7 |
| V34 | Sampling weights: 2PL with non-integer weights (sum $\ne N$, five zero weights), Science GRM with weights normalized to $N$, two groups with anchors, free focal latent and 5% missing, FIPC with a free latent, a bifactor 2PL with dimension reduction; estimates, log-likelihood, AIC, BIC, Oakes SEs | `mirt(..., survey.weights = w)`, `multipleGroup(..., survey.weights = w)`, `bfactor(..., survey.weights = w)`, `SE.type = "Oakes"` | M7 |
| V35 | Robust standard errors: cross-product and sandwich covariance matrices (2PL under misspecification with 5% MCAR; 3PL + GRM + GPCM + nominal; MAP with normal priors; two groups with a free focal mean and variance; FIPC with an equality across items; two and three correlated factors; EH under FIPC) | `mirt(..., SE.type = "crossprod")` / `SE.type = "sandwich"` (`"Richardson"` for the EH bread) | M7 |
| V36 | Summed-score distribution kernel (Poisson-binomial: five probability vectors, $J$ 10–300; polytomous: GRM $K=4$ and mixed 2PL + GRM) | `poibin::ppoibin(method = "RF" / "DFT-CF" / "RNA" / "NA")`, `poibin::dpoibin()`, `stats::dpois()`; mirt `fscores(method = "EAPsum", full.scores = FALSE)` | M7 |
| V37 | Information, expected score, reliability and summed-score EAP at mirt's estimates (2PL $J=12$; the same with 8% missing; 3PL $J=12$; GRM and GPCM $K=4$, $J=8$; nominal $K=4$, $J=6$; mixed 2PL + 3PL + GRM + GPCM + nominal, $J=14$; two groups, 2PL + GRM, focal mean and variance free) | `iteminfo()`, `testinfo()`, `expected.item()`, `expected.test()`, `marginal_rxx()`, `empirical_rxx()`, `fscores(method = "EAPsum", full.scores = FALSE / TRUE)` | M7 |
| V38 | Local dependence for bifactor and two-tier models at mirt's estimates (bifactor 2PL, $J=11$, three specific factors, two general-only items, 3% MCAR; bifactor GRM $K=3$, $J=8$; two-tier 2PL, $J=10$, two correlated primary factors with a cross-loading item and two specific factors) | `residuals(bfactor(...), type = "LD" / "LDG2" / "Q3")`, `bfactor(model2 = )` for two-tier; Q3 with `Theta = fscores(m, quadpts = <the fit's>)` | M7 |
| V39 | $M_2$ / $M_2^*$ and S-X2 for confirmatory multidimensional models (the four V14 models: 2D 2PL simple structure, 2D 2PL with a cross-loading, 2D GRM $K=4$, 3D 2PL; correlated factors; `mincell` 1 and 3 for the GRM) | `M2(m, quadpts =, theta_lim =)`, `itemfit(m, fit_stats = "S_X2", quadpts =, theta_lim =)` at mirt's V14 estimates, plus an exact R $M_2^*$ with the correlation columns in $\Delta_2$ | M6 |
| V40 | Scale linking for 4PL, nominal and mixed 2PL + nominal common items; multidimensional linking $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta$ (diagonal, orthogonal, oblique $\mathbf A$) for two-factor 2PL and GRM and three-factor 2PL; Haebara & Stocking–Lord (non-symmetric & symmetric) + Ogasawara covariances | separate `mirt()` calibrations + base-R criteria via `probtrace()` / `expected.item()` minimized with `optim()` | M6 |
| V42 | $M_2^*$ for multiple groups, missing data and MAP fits (two-group 2PL with unequal groups and anchors, complete and 15% MCAR; two-group GRM $K=3$; two-group two-factor 2PL; single-group 2PL with 20% MCAR; 2PL MAP) | `M2(m, quadpts =, theta_lim =)` on `multipleGroup()` / `mirt()` fits at mirt's estimates, plus an independent R computation of DESIGN §16.20 and R code with mirt's conventions | M6 |
| V43 | Information matrix, directional information and expected scores of multidimensional models at chosen parameters (two correlated factors with 2PL, 3PL, 4PL, GRM, GPCM and nominal items and four cross-loadings; three factors with 2PL, 3PL, GRM and GPCM and two cross-loadings; bifactor 2PL + GRM with three specific factors; two-tier 2PL + GRM with two correlated primary factors and two specific factors) | `iteminfo(item, Theta, multidim_matrix = TRUE)`, `iteminfo(item, Theta, degrees = )`, `testinfo(m, Theta, degrees = )`, `expected.item()`, `expected.test()` on `mirt()` / `bfactor()` objects built with `pars =` and `TOL = NaN` | M7 |
| V45 | Optional unconstrained M-step scale (`BAEM(m_step_scale="unconstrained")`) on the V3, V4, V5, V7, V9, V11 and V14 cases; `LogitNormalPrior` (`"natural"`: no mirt equivalent, independent numerical check; `mode_scale="logit"`: mirt `norm` on `g`) | the existing references of those cases; SciPy (`stats.norm`, `integrate.quad`) and a stationarity condition written from the formula; `v45_3pl_logit_norm_map.json` (mirt) and the flexMIRT logit-metric mode computed in the test | #15 |
| V46 | Classical item analysis (flexpyctt): keyed scoring, alpha (pairwise and listwise), item statistics, point-biserial / biserial / polyserial correlations, omega total (Pearson and polychoric), option analysis; simulated 10-item multiple-choice (complete, 5% MCAR) and 6-item 0–4 data (complete, 6% MCAR) | none (not mirt): psych `alpha()`, `score.multiple.choice()`, `responseFrequency()`, `polyserial()`, `biserial()`, `fa()`, `omega(nfactors = 1)`; ltm `cronbach.alpha()`, `biserial.cor()`; polycor `polyserial(ML = FALSE)`; lavaan `lavCor()`; base R for option statistics | flexpyctt |
| V47 | Observed-score DIF (flexpyctt, #102): Mantel–Haenszel with and without continuity correction, Holm / BH, purification, user anchors, an external matching variable (`difR::verbal`, simulated 2PL with uniform and non-uniform DIF); generalized MH for three groups and for nominal categories (simulated graded responses); Mantel's test and the Liu–Agresti odds ratio; logistic regression (both / uniform / non-uniform, LRT / Wald, purification, anchors, matching) | difR 6.1.0 `difMH()`, `difGMH()`, `difLogistic()`, `difMantel.poly()`, `liu_agresti_ccor()`; `stats::mantelhaen.test()`; direct R implementations: `flexpyctt/validation/r/ctt_dif_reference.R`; the worked example of Liu & Agresti (1996, Table 1) | — |
| V48 | The numbers behind the plots at mirt's estimates (empirical item curves with `leave_item_out=False`, mirt's binning by the EAP from all items; 2PL $J=10$, $N=1003$; 2PL with 10% missing; GRM $K=4$, $J=6$; mixed 2PL + 3PL + GPCM + nominal, $J=10$; two groups, 2PL + GRM, focal mean and variance free; TAM's GPCM $K=4$, $J=6$): empirical item curves, trace lines, Thurstonian thresholds | `itemfit(fit_stats = "X2", return.tables = TRUE, group.bins = 10, mincell.X2 = 0, Theta = fscores(method = "EAP"))` (per group via `extract.group()`), `probtrace()`, `uniroot()` on `probtrace()`, `coef(IRTpars = TRUE)`; TAM `tam.threshold()` | #103 |
| V49 | DIF screening with anchor purification (all others as anchors, sequential freeing, sequential constraining; two groups, 8 2PL + 4 GRM $K=3$; three groups 2PL), Wald DIF tests, signed / unsigned expected-score differences, DTF, ESSD / ETSSD and RMSD at mirt's estimates | `DIF(scheme = "drop" / "drop_sequential" / "add_sequential", seq_stat = 0.05, p.adjust = "BH", max_run = )`, `DIF(Wald = TRUE)`, `mirt:::calc_DRFs(best_fitting = TRUE)` (behind `DRF()`), `empirical_ES()`, `RMSD_DIF(probfun = FALSE)` | M5 |
| V50 | Common-item screening for linking (#105): robust z (Huynh & Meyer, 2010), displacement and RMSD of expected item score curves; removal order, linking constants at every purification step and the final item table (2PL; mixed 2PL + GRM + GPCM) | separate `mirt()` calibrations + base-R recomputation (`median()`, `quantile(type = 7)`, `expected.item()`, V20 linking); `equateIRT::dif.test` as a cross-check of the drifted items | field |
| V51 | IRT true-score and observed-score equating and raw-to-scale tables (dichotomous: 20 + 20 items, 3PL + 2PL, with a link; polytomous: 4 GRM $K=4$ + 6 2PL vs 3 GPCM $K=3$ + 2 GRM $K=4$ + 5 3PL + 3 2PL, with a link; populations new / old / synthetic $w_1=0.5$; scale table true score and EAPsum) | `equateIRT:::score_compute(method = "TSE" / "OSE")`, `SNSequate::irt.eq(method = "TS")`; mirt `expected.test()`, `probtrace()`, `testinfo()`, `fscores(method = "EAPsum", full.scores = FALSE)` with `uniroot()`, and `equate::equate(type = "equipercentile")` | #106 |
| V52 | Classification accuracy and consistency for cut scores (#107): Lee (summed-score cuts) and Rudner ($\theta$ cuts), D and P approaches, one to three cuts, non-integer cuts, both cut-scale conversions (3PL $J=20$; GRM $K=4$, $J=10$; two-group 2PL $J=15$, focal mean and variance free) | cacIRT 1.4 `class.Lee()`, `Lee.poly.D()` / `Lee.poly.P()`, `Rud.D()` / `Rud.P()` with mirt's `testinfo()` SE; independent recomputation from mirt `probtrace()` / `expected.test()` / `testinfo()` (kappa, false positive / negative rates, per-category indices, tables) | field |
| V53 | Person fit ($l_z$, $l_z^*$, person infit / outfit with $z$) and item infit / outfit at the EAP, MAP, ML and WLE estimates, on V37's data and estimates (2PL; 2PL with 8% missing; 3PL; GRM and GPCM $K=4$; nominal $K=4$; mixed 2PL + 3PL + GRM + GPCM + nominal; two groups 2PL + GRM) and a Rasch refit | `personfit(m, Theta = )`, `itemfit(m, fit_stats = "infit", Theta = )`; `sirt::personfit.stat()`; $l_z^*$ recomputed in R from the formulas | — |
| V54 | Model-comparison table (Rasch vs 2PL vs 3PL on the V11a data; PCM vs GPCM on the V8b data; a fully invariant two-group 2PL vs the anchored model and vs the model with the last item free, V4 data) and simulation of responses (deterministic inversion for 2PL, Rasch, 3PL, 4PL, GRM, GPCM and nominal items, unidimensional and two-factor; distributional and recovery checks per latent distribution) | `anova(mod1, mod2, ...)`; `probtrace()` with the same $\theta$ and uniform numbers (random streams cannot match `simdata()`) | #109 |
| V55 | Many groups with the group-blocked E-step: 2PL, 10 groups of unequal size (200–470), 15 items, anchors q01–q06 invariant, q07–q15 free per group, focal means and variances free, 5% MCAR missing; regression of the blocked against the flat E-step | `multipleGroup(invariance = c(<anchors>, "free_means", "free_var"), SE.type = "Oakes")`, `fscores(extract.group(m, g), method = "EAP")`; the flat path for the regression | #79 |
| V56 | `DavidianCurve` and `NormalMixture` per group: (a) 2PL, three groups (bimodal, right-, left-skewed), `DavidianCurve(2)`, anchors q01–q06, 3% missing; (b) 2PL $J=15$, two groups, `NormalMixture(2)`, every item invariant; (c) FIPC, two groups, `DavidianCurve(2)`, every latent free. Estimates, R Hessian SEs, EAP, S-X2 per group | `multipleGroup(customGroup = createGroup(...))` with the standardized densities normalized on the grid (`dcurver::ddc`), Newton-polished on an independent R marginal log-likelihood; R Richardson-Hessian SEs; EAP in R; `itemfit(use_dentype_estimate = TRUE)` on single-group objects fixed at each group's estimates | #75 |
| V57 | Weighted and cluster-robust sandwich SEs: (a) 2PL $J=10$, 40 schools of 25 with a school effect in $\theta$, unequal weights, 3% missing; (b) 2PL $J=8$, ref/focal with anchors q01–q05, focal mean and variance free, 30 schools spanning the groups. Middle matrices (weighted, cluster, unweighted cluster, singleton clusters) at mirt's estimates, `se="crossprod"` with weights, mirt's weighted sandwich reproduced, SEs end to end | `mirt()` / `multipleGroup()` with `survey.weights`, `SE.type = "Oakes"` (bread), `"crossprod"`, `"sandwich"`; per-person scores by `numDeriv::jacobian` on mirt's grid (checked against `estfun.AllModelClass`); $H^{-1}BH^{-1}$ computed in R | #84, #85 |
| V58 | Optional mixture (EMM) M-step for 3PL / 4PL items (`BAEM(asymptote_m_step="mixture")`) on the V11 3PL and 4PL cases, with SQUAREM | the existing V11 references (`v11_3pl.json`, `v11_4pl.json`) | #165 |
| V59 | Optional `float32` warmup (`BAEM(warmup_dtype="float32")`) on the V11 (3PL/4PL) and V14 (2–3 factors) cases; 2PL, GRM $K=4$, two groups with anchors, empirical histogram and MAP (simulated) against fits without warmup | the existing references of those cases; flexpyirt's own pure `float64` fits | #156 |
| V60 | Fixed-node QMC quadrature (DESIGN §31): 4-factor confirmatory 2PL, 5 items per factor, $N=2{,}000$, correlations 0.3–0.5; flexpyirt `Quadrature.qmc(10_000)` (two stages) against a fine product grid. Estimates within 1.5e-2 (measured 5.3e-3), correlations 5e-3 (2.0e-3), log-likelihood 1.0 (0.48), Oakes SEs 2% relative (0.55%) | `mirt()` EM, `quadpts = 13`, `theta_lim = c(-4.8, 4.8)` (13^4 = 28,561 nodes, `MAXQUAD` raised), `TOL = 1e-6`, `SE.type = "Oakes"`; `method = "QMCEM"` at its defaults as a second comparison with the same tolerances (it failed on this case up to mirt 1.48.5, below) | #164 |
| V61 | Projective IRT: (a) the bifactor 2PL of Ip (2010, Table 3; three specific factors of five items, $N=2000$, 3% MCAR); (b) a bifactor GRM $K=4$, $J=10$, two testlets and two general-only items. MML-PIRT estimates and SEs (`"oakes"`, `"complete"`, `"hessian"`), logistic-kernel and normal-ogive closed forms with the delta-method SEs, at mirt's parent estimates and end to end. Estimates within 2e-5 at mirt's parent estimates (closed forms agree to about 1e-8; MML differs by up to about 5e-6 because mirt keeps the E-table of its last E-step, one iteration before convergence, DESIGN §32.3) and 1e-4 end to end; SEs 2e-3 relative | `bfactor(..., SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, TOL = 1e-10, SE.type = "Oakes" / "complete" / "Richardson")`, `pirt(m, estimator = "LKA")`, `pirt(m, estimator = "FA")` | field |
| V61c-e | Projective IRT for other item models (DESIGN §32.1): (c) a bifactor 3PL, $J=15$ in three testlets, $N=4000$, items hard enough that every parent $g$ stays off 0 (the reference script checks $g>0.02$; at $g=0$ the information for mirt's logit-$g$ is singular and the parents' delta-method SEs are not comparable); MML with $g$ and $u$ fixed at the parent's estimates, `"logistic_kernel"` and `"normal_ogive"`; (d) a bifactor GPCM $K=4$, $J=10$; (e) a bifactor nominal model $K=3$, $J=8$ (MML only). At mirt's parent estimates and end to end, with the V61 tolerances (2e-5, 1e-4, SEs 2e-3 relative). Observed: closed forms agree to 1e-14 at mirt's estimates and 5e-8 end to end (normal-ogive SEs 4e-8 relative); MML estimates differ by up to 1.7e-6 (3PL), 1.5e-5 (GPCM) and 3.6e-6 (nominal), as in V61 because mirt keeps the E-table of its last E-step; MML SEs within 6e-6 relative. The reference also records `pirt()`'s default fit with $g$ free, which moves $g$ by up to 0.012 from the parent's | `bfactor(..., itemtype = "3PL" / "gpcm" / "nominal", SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, pars = sv, TOL = 1e-10, SE.type = ...)` with `sv$est = FALSE` for `g` / `u`, `pirt(m, estimator = "LKA" / "FA")` | field |
| V61f | Projective IRT of a weighted fit (DESIGN §32.2): a bifactor 2PL, $J=12$ in three testlets, $N=1500$, fitted with log-normal sampling weights that do not sum to $N$; `project(..., weights=)` by MML (`"oakes"`, `"complete"`, `"hessian"` SEs) and the two closed forms, at mirt's parent estimates and end to end, with the V61 tolerances. Observed: closed forms agree to 1e-14 at mirt's estimates and 2e-9 end to end (normal-ogive SEs 3e-9 relative); MML estimates within 2.6e-6 (mirt's last E-table, as in V61) and SEs within 2e-6 relative. Also checks that the weights must be given for a weighted parent, rejected for an unweighted one, and match the parent's sum | `bfactor(..., survey.weights = w, SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, survey.weights = w, TOL = 1e-10, SE.type = "Oakes" / "complete" / "Richardson")`, `pirt(m, estimator = "LKA" / "FA")` | field |
| V62 | Latent regression (DESIGN §34, #179): (a) 2PL, 12 items, $N=1500$, $x_1\sim N(0,1)$, $x_2\sim$ Bernoulli(0.5), 5% MCAR; (b) GRM $K=4$, 8 items, $N=1000$, $x_1$ normal, $x_2\sim U(-1,1)$; (c) Rasch, 10 items, $N=1000$, one covariate, residual variance free. 101 points on $[-10,10]$. Log-likelihood 1e-8 relative (observed $\le2\times10^{-12}$ absolute), all estimates 1e-4 (observed $\le7\times10^{-8}$), EAP 1e-5 (observed $\le3\times10^{-7}$), MAP 1e-4 (observed $\le3\times10^{-5}$ in the SE). The SEs are checked through the log-likelihood: flexpyirt's log-likelihood must equal mirt's at 6 parameter vectors around the estimates (1e-6; observed $\le4\times10^{-12}$), and its Oakes SEs must equal those from a central-difference Hessian of that function (1e-4 relative). The SEs of the coefficients are also compared with mirt's Richardson SEs (1e-6 relative; observed $3.4\times10^{-8}$), which equal the Hessian's since mirt 1.48.6 (2PL $\beta$ 0.0371 / 0.0681; 0.0357 / 0.0677 before), and for (a) and (b) with its Oakes SEs, which do since 1.49 (0.0262 / 0.0378 before) | `mirt(dat, 1, itemtype, covdata = cov, formula = ~ x1 + x2, SE = TRUE, SE.type = "Oakes" / "Richardson", TOL = 1e-10)`; `mirt(..., pars = <values with est = FALSE>)` for the log-likelihood at given parameters; `fscores(method = "EAP" / "MAP")` | field |
| V63 | Equated-score standard errors and chain links (DESIGN §35, #180): equateIRT's `est2pl` forms test1–test3 (2PL, 20 items each, estimates and covariance matrices); Haebara and Stocking–Lord links test1 → test2, test2 → test3 on `gauss.quad.prob(30, "normal")`; chain test1 → test3; TSE and OSE (synthetic weight 0.5, 61 equispaced nodes on $[-6,6]$) for test2 → test1 (inverse of the direct link) and test3 → test1 (inverse of the chain). Constants $10^{-7}$ (observed $\le1.1\times10^{-9}$), their covariance $10^{-6}$ relative (observed $\le2\times10^{-9}$), equated scores $10^{-6}$ (observed $\le6\times10^{-9}$), SEs $10^{-6}$ relative or $10^{-12}$ absolute (observed $\le4\times10^{-9}$; the maximum TSE score is 0 against $4\times10^{-15}$), $\theta$ on the new form's scale $10^{-6}$ | `modIRT()`, `alldirec(method = "Haebara" / "Stocking-Lord")`, `chainec()`, `score(method = "TSE" / "OSE", se = TRUE, w = 0.5, theta =, weights =)` (equateIRT 2.5.2, no mirt) | #180 |
| V64 | Bootstrap (DESIGN §36, #181): (a) nonparametric bootstrap SEs against `boot.mirt()` (2000 replicates on each side, other random draws): 2PL, 10 items, $N=1500$, 5% MCAR, and GRM $K=4$, 6 items, $N=1000$; 81 points on $[-8,8]$. Tolerance from the Monte Carlo error (about 1.6% per side): every SE within 12% and the mean ratio within 4%; observed largest difference 6.3% (2PL) and 4.7% (GRM), mean ratios 1.005 and 0.991 (flexpyirt 102 s and 203 s for 2000 replicates on CPU, mirt 833 s and 544 s). (b) Type I error of the parametric bootstrap M2 test (`validation/simulation/bootstrap_type1.py`: 200 data sets from a 2PL, 8 items, $N=500$, $B=99$): rejection 0.050 at 0.05 and 0.065 at 0.10 (binomial SEs 0.015 and 0.021; the test allows 3 SEs); the p-values lie on the grid $k/100$ and their upper tail is somewhat thin (Kolmogorov–Smirnov distance 0.11, $p=0.015$), so the test is slightly conservative above 0.05. A small rerun (10 data sets) runs with the tests | `boot.mirt(m, R = 2000)` on `mirt(..., SE.type = "Oakes", TOL = 1e-6)`; simulation study (no reference implementation of the bootstrap M2 test) | #181 |
| V65 | General Wald tests and profile-likelihood intervals (DESIGN §37, #182): LSAT7 2PL (Wald: $a_1=a_3$; $a_1=a_2=a_3$, two rows; $d_1+d_2=0.5$), LSAT7 Rasch with the latent variance free, and a 3PL (8 items, $N=2000$); 81 points on $[-8,8]$. Wald $W$ within $10^{-6}$ relative (observed $\le3\times10^{-8}$). PLCI end points within $10^{-4}$ for 2PL and Rasch (observed $\le2.2\times10^{-5}$) and $10^{-2}$ for the 3PL where mirt converged, t04.a and the lower end of t04.d excluded (observed: t07.d upper 5.6e-3). mirt's `PLCI.mirt()` cannot profile the 3PL guessing parameter, does not converge on t07.a (upper; it returns 30) and stops early on t04.a (guessing at its bound; deviance 0.59 at mirt's end) and, since 1.49, on the lower end of t04.d, so every flexpyirt 3PL end point is also checked to give the cut-off on a refit with the parameter fixed there ($2\times10^{-3}$) | `wald(m, L, C)`; `PLCI.mirt(m, parnum = <estimated, not g>)` on `mirt(..., optimizer = "NR", TOL = 1e-10)` | #182 |
| V66 | Lagrange multiplier (score) tests (DESIGN §38, #183): LSAT7 Rasch with a free variance (release each fixed slope; slopes 2 and 3 jointly) and a two-group 2PL, 8 items, $N=2\times1000$, intercept DIF in item 3 (release group B's $d$, $a$ and both, every item); 81 points on $[-8,8]$. mirt's `lagrange()` uses only the released parameters' scores, which is wrong when an equality is split, so the reference is the score statistic built from mirt's pieces: the Richardson gradient of mirt's log-likelihood over every free parameter of the released model and mirt's Oakes information of that model. $X^2$ within $10^{-5}$ relative (observed $\le9.2\times10^{-8}$); log-likelihoods $10^{-6}$ (observed $2\times10^{-12}$). mirt's own values agree in the Rasch case ($2\times10^{-5}$ relative; measured $9.4\times10^{-6}$) and not in the DIF case (for example 1.532 against 2.203) | `mirt(..., "Rasch")`, `multipleGroup(..., invariance = c(<items>, "free_means", "free_var"))`; `lagrange(m, parnum)`; `mirt:::numerical_deriv(type = "Richardson")` on `mirt(..., pars = <released>, TOL = NaN)` and its `vcov()` with `infoAsVcov = TRUE` | #183 |
| V67 | Item designs (DESIGN §39, #184): Rasch LLTM (12 items, $N=1500$, $\mathbf Q=(1,f_1,f_2)$, latent variance free) and a 2PL with designed intercepts (10 items, $N=2000$, $\mathbf Q=(1,f_1)$, free slopes, $N(0,1)$); 81 nodes on $[-8,8]$. Coefficients, slopes and variance within $10^{-6}$ (observed $\le4\times10^{-8}$), log-likelihood $10^{-6}$ (observed $10^{-9}$). TAM's `se.xsi` are not the inverse observed information (0.017 against 0.040; smaller than $1/\sqrt{I_{kk}}$), so the SEs are checked against a central-difference Hessian of the marginal log-likelihood in the design parameterization ($10^{-4}$ relative). The identity design reproduces the unstructured Rasch fit (unit test) | TAM 4.3.25 `tam.mml(A = )`, `tam.mml.2pl(A = , irtmodel = "2PL")` with `control = list(nodes = <81 on [-8, 8]>, conv = 1e-10, convD = 1e-10)` | #184 |
| V68 | LPCM and designs on two parameters (DESIGN §39, #184): a PCM LPCM (10 items, 4 categories, $N=2000$, $d_{jk}=k\,(\beta_0+\beta_1f_1+\beta_2f_2)+\sum_{h=2}^k\tau_h$, latent variance free); GPCM items with free slopes and designed intercepts (8 items, 3 categories, $N=2000$, $N(0,1)$); a 2PL with designed intercepts and slopes shared in two groups, written as one design on `a` and `d` (10 items, $N=2000$); 81 nodes on $[-8,8]$. Coefficients, slopes and variance within $10^{-6}$ (observed $6\times10^{-7}$ for the LPCM, $\le4\times10^{-8}$ otherwise), log-likelihood $10^{-6}$ (observed $\le3\times10^{-8}$; for the LPCM flexpyirt's is the higher by $3\times10^{-8}$, so the $6\times10^{-7}$ is TAM stopping slightly early). SEs against a central-difference Hessian ($10^{-4}$ relative), as in V67; TAM's `se.xsi` are again smaller (0.009 against 0.038 for the LPCM location). GRM thresholds (no TAM counterpart): designs of indicator columns on `d1`, or on `a` and `d1`, reproduce `equal_across_items()`, and $\mathbf Q=\mathbf I$ on all PCM thresholds reproduces the unstructured fit (unit tests) | TAM 4.3.25 `tam.mml(A = )`, `tam.mml.2pl(A = , irtmodel = "GPCM")`, `tam.mml.2pl(A = , irtmodel = "2PL.groups", est.slopegroups = )` with `control = list(nodes = <81 on [-8, 8]>, conv = 1e-10, convD = 1e-10)` | #184 |
| V69 | Latent regression, stage 2 (DESIGN §34.10–11, #179). (a) Rubin's rules: `pool_plausible_values()` on the coefficients and covariance matrices of `lm()` fits to $M=5$ and $M=10$ imputed outcomes ($n=60$, 3 coefficients), and a case with $B=0$. Pooled estimates, total covariance, Rubin's df and fraction of missing information against mitools; per-coefficient $\bar Q,\bar U,B,T,r,\gamma,\nu$ against mice with `dfcom = Inf` and `dfcom = n - 3` (Barnard–Rubin). Within $10^{-10}$ relative (observed $3\times10^{-14}$). mitools' own small-sample df uses $\bar U/(\bar U+B)$ for Barnard and Rubin's $1-\lambda$, so it is not a reference for that. (b) Two groups ($N=2\times1000$, 2PL, 10 items equal across groups, $x_1$ normal, $x_2$ binary, 5% MCAR, 101 points on $[-10,10]$). mirt's `multipleGroup()` stops on `formula =`, so: `shared` (focal intercept free, variances 1, shared $\boldsymbol\beta$) against the single-group `mirt(covdata =, formula = ~ gB + x1 + x2)` with the group dummy; `by_group` (group-specific $\boldsymbol\beta$ through the table) against `formula = ~ gB * (x1 + x2)`; `free_var` (`by_group` with the focal variance free, no single-group form) against the maximizer of an R marginal log-likelihood (analytic gradient, nlminb and two Newton steps, largest gradient $6\times10^{-14}$) that equals mirt's log-likelihood of `shared` within $2\times10^{-12}$ at mirt's estimates and 6 perturbed points. Log-likelihood 1e-8 relative (observed $\le4\times10^{-11}$ absolute), estimates 1e-4 (observed $\le8\times10^{-8}$), log-likelihood at 6 perturbed points 1e-6 (observed $\le5\times10^{-11}$), Oakes SEs against a central-difference Hessian 1e-4 relative (observed $2\times10^{-10}$), EAP 1e-5 (observed $\le3\times10^{-7}$), MAP 1e-4 (observed $\le4\times10^{-5}$); mirt's SEs not used (V62) | (a) mitools 2.7 `MIcombine(results, variances)`, mice 3.20.0 `pool.scalar(Q, U, dfcom =)` (no mirt); (b) `mirt(dat, 1, "2PL", covdata =, formula =, TOL = 1e-10)`, `mirt(..., pars = <est = FALSE>)`, `fscores(method = "EAP" / "MAP")`; R marginal likelihood with `nlminb()` | #179 |
| V70 | Simultaneous linking of several forms (DESIGN §35, #180): equateIRT's `est2pl` and `est3pl` (five forms of 20 items each; forms 1–2, 2–3, 3–4, 4–5 and 5–1 share 10 items), estimates and covariance matrices from `modIRT()` converted to flexpyirt's $(a,d,g)$ by the delta method; `link_multiple()` with `"mean_mean"`, `"mean_geometric_mean"`, `"haebara"`, `"stocking_lord"` on base form 1 and `"haebara"` on base form 3, on `gauss.quad.prob(30, "normal")`; TSE and OSE (synthetic weight 0.5, 61 equispaced nodes on $[-6,6]$) from the base form to every other form through the inverse links. Constants $10^{-8}$ (observed $\le1.9\times10^{-10}$), covariance $10^{-8}$ of its largest entry (observed $\le3\times10^{-10}$), equated scores and SEs $10^{-6}$. Mean–mean: constants $5\times10^{-7}$ (observed $2.3\times10^{-7}$) and covariance $10^{-3}$ of its largest entry (observed $3.4\times10^{-4}$), because equateMultiple stops its proportional fitting at $10^{-7}$ and differentiates it numerically with a stopping rule of $10^{-5}$; flexpyirt's SEs of every method equal central differences of the whole pipeline to $10^{-4}$ (`tests/test_link_multiple.py`) | `modIRT()`; `multiec(method = "mean-mean" / "mean-gmean" / "irf" / "trf", base = 1 / 3, se = TRUE, nq = 30)`; `score(method = "TSE" / "OSE", se = TRUE, w = 0.5, theta =, weights =)` (equateMultiple 1.2.0, equateIRT 2.5.2, no mirt) | #180 |
| V71 | Residual-dependence copulas (DESIGN §40.1–40.7, results in §40.9): likelihoods of all $2^9$ patterns at fixed parameters (three families, at most $5\times10^{-15}$ absolute, `tests/test_copulas.py`) and six end-to-end cases (log-likelihood within $8\times10^{-12}$, estimates within $6\times10^{-9}$, `tests/test_copula_fit.py`). The comparison with `copula::pCopula` is not done (no GSL on the development machine). Original plan: copula values (Frank, Cook–Johnson, 2–4 dimensions), person likelihoods at sirt's estimates on sirt's grid (boundary mixture, Cook–Johnson, Frank; Rasch and estimated slopes), end-to-end log-likelihood and estimates. Tolerances are set after measuring | R `copula::pCopula()`, sirt 4.2.133 `rasch.copula2(dat, itemcluster, copula.type = "bound.mixt" / "cook.johnson" / "frank", est.a = )`, `IRT.likelihood()` | field |
| V72 | Factor-copula item model (DESIGN §40.8, results in §40.9): bivariate normal, Frank, Gumbel, survival Gumbel and a mix of them, $K=2$ and $K=4$ (9 cases); $\delta_j$ (within $6\times10^{-5}$) and the log-likelihood (within $10^{-7}$) with thresholds fixed at the sample proportions. The bivariate normal agrees with the closed-form normal ogive (unit test). `tests/test_factor_copula.py` | FactorCopula 0.9.3 `mle1factor(ordinal = , copF1 = , gl = list(nodes = pnorm(theta), weights = <normalized dnorm(theta)>), hessian = TRUE)`, 61 nodes on $[-6, 6]$ | field |
| V74 | MH-RM estimation (DESIGN §42): (a) against BA-EM on product grids, $N=2000$: a confirmatory 2PL with two correlated factors (10 items; over five seeds the largest difference is 0.059 and the RMS 0.014, with `tol=2e-4` 0.042 and 0.009; Louis SEs within 2.2% of Oakes for seeds 0 and 1), exploratory GRM ($K=4$) and GPCM ($K=3$) with $D=2$ (intercepts within 0.06, oblimin loadings within 0.05, communalities within 0.03; the GPCM SEs within 9.3% for seed 1, where one slope is 0.55 SE from the MLE, and within 3.5% for seed 2: the SEs are taken at the MH-RM estimate and inherit its error); log-likelihood on the same grid at most 0.5 below the maximum. (b) The six-factor independent-cluster 2PL of V78a against separate unidimensional fits: RMS error 0.15 SE, the weakly determined slope q22.a6 (2.36, SE 0.40) off by up to 0.87 SE (0.35) with seed 2; median SE ratio within 1%, that slope's SE 34% low at its estimate. (c) mirt: the six-factor exploratory 2PL of V78c (intercepts, communalities and every seed's aligned oblimin loadings within mirt's spread, at least 0.04 / 0.04 / 0.08); a confirmatory GRM ($K=4$, 12 items, three correlated factors, two cross-loadings, $N=2000$): estimates against mirt EM at most 0.045 off (RMS 0.013; mirt's MH-RM seeds 0.054, RMS 0.015), Louis SEs within 4% of mirt's Oakes SEs (mirt's MH-RM SEs: 0.85-1.69 of Oakes). (d) Unit tests: per-item derivatives mapped onto shared and latent parameters against `jax.hessian` of the whole complete-data likelihood ($10^{-9}$), the same key gives the same fit, specification errors, JSON round trip | `validation/r/v74_mhrm_reference.R`: `mirt(..., method = "MHRM", SE.type = "MHRM", technical = list(set.seed = s))` for three seeds and `mirt(..., method = "EM", quadpts = 21, SE.type = "Oakes", TOL = 1e-6)`; V78c's `v78_mhrm.json` | §42 |
| V75 | Exploratory MIRT, unrotated (DESIGN §41): 2PL with $D=2$ ($J=10$, $N=2000$) and $D=3$ ($J=12$, $N=2500$), GRM ($K=4$) and GPCM ($K=3$) with $D=2$ ($J=8$, $N=1500$), simulated with cross-loadings; mirt's echelon identification on the last items on both sides. Unrotated slopes and intercepts within 1e-4, log-likelihood 1e-6 (relative), Oakes SEs 1e-3 (relative), unrotated EAP 1e-4 (scored on mirt's `fscores()` grid: 31 points per dimension also for three factors; GPCM EAPs are compared since mirt 1.48.7, below). Four factors ($J=16$, $N=2000$) with one-stage `Quadrature.qmc(10_000)` against mirt EM on an $11^4$ grid (`TOL = 1e-6`): log-likelihood within 1.5 (flexpyirt 1.4 higher) and intercepts within 0.05 (0.038); not the slopes or SEs, because mirt's default anchor i14 has an own slope of about 0 and the likelihood is flat there (mirt's estimates are 0.97 below flexpyirt's maximum on the same QMC nodes, with $\mathbf A\mathbf A^\top$ differing by up to 0.63) | `mirt(data, D, itemtype = , quadpts = , TOL = 1e-8, accelerate = "squarem", SE = TRUE, SE.type = "Oakes")`; for $D=4$ `quadpts = 11`, `theta_lim = c(-5, 5)`, `TOL = 1e-6` | §41 |
| V76 | Analytic rotation (DESIGN §41): (a) `rotate()` on Harman's 24 tests (4-factor ML loadings) and a 3-factor matrix in an arbitrary orientation, 11 rotations each (quartimin, oblimin $\gamma=0.5$, Kaiser-normalized oblimin, oblique and orthogonal geomin, varimax with and without normalization, quartimax, oblique and orthogonal partially specified target, promax): loadings and $\boldsymbol\Phi$ within 1e-6, criterion 1e-8 (relative); observed agreement about 1e-12. (b) On the V75 fits, `loadings()` for oblimin, quartimin, geominQ / geominT, varimax, quartimax and promax against mirt `summary(rotate = )` (loadings, $\boldsymbol\Phi$, $h^2$ within 1e-4; promax 1e-3 because mirt's own varimax stops at `eps = 1e-5`), `rotate()` slopes against `coef(rotate = )` and rotated EAPs against `fscores(rotate = )` within 1e-4 (2PL, GRM) | GPArotation 2026.8.2 `GPForth()` / `GPFoblq()` (`eps = 1e-10`), mirt's promax with `varimax(eps = 1e-14)`; mirt `summary()`, `coef()`, `fscores()` | §41 |
| V77 | Standard errors of rotated loadings, factor correlations and rotated slopes (DESIGN §41.7): flexpyirt's implicit differentiation against an R delta method (numDeriv Richardson Jacobian of GPArotation rerun from the rotation at the estimate, times mirt's Oakes covariance of the slopes), 2PL with $D=2,3$, oblimin, geominQ and varimax: within 5e-3 (relative); flexpyirt's own fit and covariance enter, so the tolerance covers V75's differences. A unit test also checks the SEs against central differences of the whole rotation within 1e-4 (relative) | numDeriv `jacobian()`, GPArotation, mirt `vcov()` | §41 |
| V78 | Adaptive QMC for $D\ge6$ (DESIGN §41.11): (a) six uncorrelated factors of four items each ($N=1500$) against six unidimensional Gauss–Hermite fits: estimates within 2e-2 (measured 8.9e-3), SEs 2e-2 (relative; 1.1%), log-likelihood 2.0 ($-1.09$). (b) A two-factor exploratory fit against a 41-point Gauss–Hermite grid (log-likelihood 0.3, intercepts and oblimin loadings 2e-2, EAP 5e-2). (c) A six-factor exploratory 2PL ($J=24$, $N=2000$) against mirt MH-RM with three seeds: intercepts and communalities within four Monte Carlo SDs of the seed mean or 0.03 (measured 0.049 and 0.035 against SDs of 0.019 and 0.011), aligned oblimin loadings within 0.06 (0.056) | `mirt(data, 6, method = "MHRM", technical = list(NCYCLES = 4000, set.seed = s))`, $s=1,2,3$ | §41 |
| V79 | Item designs with multiple groups and factors (DESIGN §39.9, #184): a Rasch LLTM in two groups ($N=1000$ each, 10 items, $\mathbf Q=(f_1,f_2)$, each group $N(\mu_g,\sigma_g^2)$); a 2PL with free slopes and designed intercepts common to two groups (10 items, first group $N(\mu_1,1)$); a between-item two-dimensional Rasch LLTM (12 items, $N=1500$, free means and covariance matrix). 81 nodes on $[-8,8]$; in two dimensions the product of 41. Coefficients within $10^{-6}$ (observed $\le2\times10^{-8}$), slopes and latent moments $10^{-6}$ (observed $\le2\times10^{-8}$; $10^{-5}$ for the 2PL, observed $1.2\times10^{-6}$, where TAM stops with its latent moments still moving because it sets its variance-convergence flag once and never clears it), log-likelihood $10^{-6}$ (observed $\le3\times10^{-9}$; $10^{-5}$ for the 2PL, whose reported deviance is $1.5\times10^{-6}$ below the likelihood at TAM's own estimates). flexpyirt's log-likelihood at TAM's estimates equals its maximum within $10^{-7}$ (observed $\le3\times10^{-9}$). SEs against a central-difference Hessian ($10^{-4}$ relative), as in V67; TAM's `se.xsi` are 0.57–0.78 of them. Two TAM properties shape the cases. (1) TAM's covariance update centres the posterior second moments at the estimated means and resets fixed means afterwards (`tam_mml_mstep_regression`), so with a mean fixed at 0 its variance is not the maximum-likelihood one: in a first version with fixed means and an intercept column, TAM's covariance was off by $1.5\times10^{-3}$, flexpyirt's log-likelihood was $9\times10^{-4}$ higher, TAM's own deviance at flexpyirt's covariance was higher than at its estimate, and warm restarts of TAM drifted to lower likelihoods. Every mean is therefore free and the designs have no intercept column (items with all-zero rows fix the location). (2) TAM's log-likelihood does not renormalize the prior on the grid, an offset of the tail mass outside it ($6$–$8\times10^{-5}$ on $[-6,6]$), so the grids reach $\pm8$. Unit tests: designs of indicator columns reproduce `equal_across_items()` to machine precision in two groups, two correlated factors and a bifactor model | TAM 4.3.25 `tam.mml(A = , group = , beta.fixed = FALSE)`, `tam.mml.2pl(A = , group = , irtmodel = "2PL", beta.fixed = FALSE)`, `tam.mml(A = , Q = , beta.fixed = FALSE)` with `control = list(nodes = <81 on [-8, 8]> (41 in 2D), conv = 1e-10, convD = 1e-10)` | #184 |
| V80 | Item designs with sampling weights (DESIGN §39.10, #184): a weighted Rasch LLTM (12 items, $N=1500$, weights $U(0.5,2)$, $N(\mu,\sigma^2)$) and a weighted 2PL with free slopes and designed intercepts (10 items, $N=1500$, $N(\mu,1)$); 81 nodes on $[-8,8]$, every mean free and no intercept column (as V79). Coefficients, slopes and latent moments within $10^{-6}$; TAM rescales `pweights` to sum to $N$, so its log-likelihood is flexpyirt's times $N/\sum w$ (checked at $10^{-6}$). TAM has no design-based sandwich: `se="sandwich"` keeps the estimates, and the weighted sandwich, cross-product and cluster-robust SEs of indicator designs equal those of `equal_across_items()` to machine precision (unit tests; that path is validated in the weighted-sandwich case) | TAM 4.3.25 `tam.mml(A = , pweights = , beta.fixed = FALSE)`, `tam.mml.2pl(A = , pweights = , irtmodel = "2PL", beta.fixed = FALSE)` with `control = list(nodes = <81 on [-8, 8]>, conv = 1e-10, convD = 1e-10)` | #184 |
| V82 | Testlet copulas, methods of DESIGN §40.6 (results in §40.9): item information (to $4\times10^{-15}$) and test information (to $5\times10^{-10}$; tolerance $10^{-8}$) at fixed parameters, four families, binary and graded items, `tests/test_copula_methods.py`; JSI against refits of the reduced models, equated-score SEs against finite differences, simulation from a `Model` (comparisons with own computations) | `validation/r/v82_copula_information_reference.R`: mirt `iteminfo()` / `probtrace()`, testlet information computed in R from the copulas' defining formulas | §40 |
| V83 | `with_copula()` combined with other model structures (DESIGN §40.3–40.6, results in §40.9, #216). (a) R: the log-likelihood of every response pattern, and of 40 patterns with missing responses, at fixed parameters under Frank testlets in a model with two correlated factors (424 patterns, $15^2$ nodes; a testlet inside a factor and one across the factors), a bifactor model (808 patterns, $11^3$ nodes; testlets inside a specific factor, across a specific-factor item and an item without one, and among items without a specific factor) and a two-tier model (424 patterns, $7^4$ nodes); each case has a 3-category graded item inside a testlet. R sums over the full product grid, flexpyirt uses the dimension reduction for the bifactor and two-tier cases. Tolerance $10^{-10}$ relative; observed at most $5\times10^{-15}$. (b) Own computations (`tests/test_copula_combinations.py`, `tests/test_copula_combinations_factors.py`, `tests/test_copula_combinations_bifactor.py`, `tests/_copula_direct.py`: the Frank formula and the inclusion–exclusion sum row by row, on the full grid): for `EmpiricalHistogram`, `DavidianCurve` and `NormalMixture` latent distributions, parameters shared across items and testlets (one slope for all items and one $\delta$ for both testlets; a testlet item with an outside item; two groups), two correlated factors and a bifactor model: log-likelihood ($10^{-11}$ relative), Fisher's identity ($10^{-8}$), SEs against central differences of the gradient, recovery of $\delta$ and of the shared parameters, EAP / MAP / ML and the directional test information of the two-factor model against the definition | `validation/r/v83_copula_combinations_reference.R`: `mirt::probtrace()` of an object with every parameter fixed (`TOL = NaN`) for the category probabilities; the Frank copula, the inclusion–exclusion sum over the corners and the sum over the product grid (weights the normalized multivariate normal density) are written in the script. No R package fits these models | #216 |
| V85 | Latent regression with two correlated factors (DESIGN §34.12, #179): confirmatory 2PL, 10 items (5 per factor), $N=1000$, $x_1\sim N(0,1)$ and $x_2\sim$ Bernoulli(0.5) on both factors, 5% MCAR, residual variances 1, residual correlation free, 41 points per factor on $[-8,8]$. Log-likelihood 1e-8 relative (observed $3\times10^{-9}$ absolute), all estimates 1e-4 (observed $3\times10^{-6}$), EAP 1e-5 (observed $7\times10^{-6}$), MAP 1e-4 (observed $3\times10^{-5}$ in the SE). SEs as in V62: log-likelihood at 4 perturbed parameter vectors 1e-6 (observed $2\times10^{-12}$) and Oakes SEs against a central-difference Hessian 1e-4 relative; mirt's Oakes SEs of $B$ were too small (0.029 / 0.042 against 0.047 / 0.087), and mirt 1.49 cannot invert its information here | `mirt(dat, mirt.model("F1 = 1-5\nF2 = 6-10\nCOV = F1*F2"), "2PL", covdata =, formula = list(F1 = ~ x1 + x2, F2 = ~ x1 + x2), TOL = 1e-10)`; `mirt(..., pars = <est = FALSE>)`; `fscores(method = "EAP" / "MAP")` | #179 |
| V86 | Latent regression, cross-product and sandwich SEs (DESIGN §34.13, #179): (a) two groups, 2PL 8 items equal across groups, shared coefficients, $N=600$, 41 points on $[-6,6]$, unweighted and with sampling weights U(0.5, 2) and 40 clusters; (b) two correlated factors, $N=500$, 21 points per factor. Estimates 1e-5, `crossprod` / `sandwich` / cluster-sandwich SEs 1e-5 relative (all pass) | R marginal likelihood (nlminb + Newton, max gradient $\le10^{-6}$), `numDeriv::jacobian` person scores and `numDeriv::hessian`; no mirt (its latent-regression SEs are unreliable and it has no weights / clusters with `covdata`) | #179 |
| V87 | Latent regression, statistics after the fit (DESIGN §34.14, #179): 2PL, 10 items, $N=1000$, $x_1$ normal, $x_2$ binary, complete data, 101 points on $[-10,10]$. Against mirt: infit / outfit (`itemfit(fit_stats = "infit")`, 1e-4 relative), `personfit()` ($Z_h$, infit, outfit, 1e-4) and `testinfo()` (1e-4 relative). Recomputed in R from mirt's estimates with each person's prior (mirt's S-X2 and EAPsum ignore the covariates; its `M2()` and LD stop): S-X2 with the persons' prior mixture (Lord–Wingersky in R, mirt's `collapseCells()`; 1e-4 relative, df exact), per-person EAPsum (1e-4), LD $X^2$ / $G^2$ (1e-4 relative), M2 with $\Gamma=N^{-1}\sum_i(E_i[\mathbf m\mathbf m^\top]-\pi_i\pi_i^\top)$ and a numDeriv $\Delta$ (1e-4 relative, observed $2.4\times10^{-5}$; df exact; $p$ 1e-3 relative), JSI for removing items 1–4 (mirt refits, SEs from a numDeriv Hessian of the R likelihood, which equals mirt's log-likelihood; 1e-3) | `mirt(dat, 1, "2PL", covdata =, formula = ~ x1 + x2, TOL = 1e-10)`, `itemfit()`, `personfit()`, `testinfo()`; R recomputation with `numDeriv` | #179 |
| V88 | Exploratory MIRT with 3PL, 4PL and nominal items (DESIGN §41.3, §41.6), two factors on mirt's echelon identification: (a) 3PL ($J=12$, $N=5000$) and (c) nominal ($K=4$, $J=8$, $N=2500$, scoring functions out of order): unrotated estimates within 1e-4 (measured about 2e-6), log-likelihood 1e-6 (relative), Oakes SEs 1e-3 (relative), unrotated and rotated loadings (oblimin, geominQ, varimax, promax) against `summary(rotate = )` with the nominal rescaling $\max_k\mathrm{ak}_k/(K-1)$, and for 3PL `coef(rotate = )` slopes and `fscores(rotate = )` EAPs. (b) 4PL ($J=12$, $N=10000$, $g\sim\mathrm{Beta}(3,17)$, $u\sim\mathrm{Beta}(17,3)$): mirt does not reach the maximum (below), so flexpyirt's log posterior must be at least mirt's at mirt's estimates and within 0.1 of it (measured +0.018), with asymptotes and intercepts within 0.05 (the slopes are not compared: the posterior is flat along them, and $\mathbf A\mathbf A^\top$ differs from mirt's by up to 25%). A unit test checks the nominal rotated SEs (scale differentiated through $\mathrm{ak}$) against finite differences | `mirt(data, 2, itemtype = , quadpts = 31, TOL = 1e-8, accelerate = "squarem", SE.type = "Oakes")`; 4PL with `expbeta` priors set in `pars` | §41 |
| V89 | Adaptive QMC beyond the first stage (DESIGN §41.11, second stage): two-factor models with `Quadrature.adaptive_qmc()` (2048 points) against R mirt's EM on a $41^2$ grid: (a) two groups (2PL, $N=1200+1000$, every item equal across groups, the focal group's means, variances and covariance free) and (b) a GRM ($K=3$) with a free correlation and lognormal / normal priors (MAP): estimates within 1e-2, SEs 3e-2 (relative; measured 2.4% for one slope with a prior), log-likelihood 0.3. Against flexpyirt's BA-EM on a 41-point Gauss–Hermite grid: two groups, slopes shared across items, weights with clusters (sandwich SEs), and a 3PL with a Beta prior on $g$ (estimates within 0.1 SE or 1e-2, SEs 3e-2, 3PL 4e-2: one slope 3.5%); EAP within 2e-2 and MAP / ML / WLE within 5e-2 of the grid fit's, and within 1e-5 at the same parameters (they need no quadrature); PV draws reproduce the adaptive EAP and SD (5%); three starts reach the same maximum. The study behind the proposal-scale default (1.5 with free latent variances) is in DESIGN §41.11 | `multipleGroup(data, model, group = factor(, levels = c("ref", "foc")), invariance = c(items, "free_means", "free_var"), quadpts = 41, SE.type = "Oakes", TOL = 1e-8)`; `mirt(..., PRIOR = (..., a1, lnorm, 0.2, 0.5), (..., d1, norm, 1, 2), (..., d2, norm, -1, 2))` | §41 |
| V90 | MH-RM with multiple groups (DESIGN §42.1, second stage): a two-group confirmatory 2PL ($D=2$, $N=1500+1500$, every item equal across groups, the focal group's means, variances and covariance free) against mirt's EM on a $41^2$ grid: estimates within 0.06 or one EM SE (Monte Carlo error of the stopped Robbins–Monro iterates, as V74; the focal `COV_11`, SE 0.133, was 0.035–0.086 low over three seeds, mirt's own MH-RM seeds 0.02–0.12 off), and no farther from the EM maximum than 1.5 times mirt's MH-RM seeds; Louis SEs at the MH-RM estimate within 20% of Oakes (they inherit the estimate's error); grid log-likelihood at the MH-RM estimate within $0.05\,p$ below the maximum. At the EM maximum the sampler-averaged complete-data score moves every parameter by at most 0.007 (no bias of the fixed point), and Louis SEs there agree with Oakes within 0.4% (4000 cycles; unit test 5% with 8000 cycles on other data). Unit tests: group-wise derivatives against `jax.hessian` and against the complete-data likelihood written out per group, agreement with BA-EM | `multipleGroup(data, model, group = factor(, levels = c("ref", "foc")), invariance = c(items, "free_means", "free_var"), method = "MHRM", SE.type = "MHRM", technical = list(set.seed = s))`, $s=1,2,3$; the same with `method = "EM"`, `quadpts = 41`, `SE.type = "Oakes"`, `TOL = 1e-8` | §42 |
| V91 | Design-based bootstrap under sampling weights and clusters (DESIGN §36.8, #217): (a) every replicate of the rescaling bootstrap against mirt refits with `survey.weights` = weight × survey's `subbootweights()` multiplier (30 replicates; flexpyirt fed the same multipliers): a 2PL with 40 schools of 20 (one stratum, PSU = school, 3% MCAR) and a two-group 2PL, 700 respondents (strata = groups, PSU = respondent, focal mean free and variance fixed at 1, because with the variance free mirt's EM stopped short of the weighted maximum). Full fit and replicates within $10^{-6}$ (measured $1.0\times10^{-9}$, $5.1\times10^{-7}$), log-likelihood $10^{-6}$ ($2\times10^{-12}$), bootstrap SEs (survey's `scale = 1/(B-1)`) $10^{-5}$ relative ($1.0\times10^{-6}$). (b) Repeated sampling (`validation/simulation/weighted_bootstrap.py`): 200 informative two-stage samples (40 of 1000 schools, students with probability proportional to $e^{0.5\theta}$), $B=200$: mean bootstrap SE / empirical SD 0.97–1.10 for 14 of 16 parameters, 1.78 and 1.93 for the item with $d=2.7$ (a few extreme replicates; sandwich 0.92–0.94); percentile coverage 0.932 (0.905–0.960), sandwich Wald 0.950 | survey 4.5 `subbootweights()`; `mirt(..., survey.weights = w * m_b)` and `multipleGroup(..., invariance = c(<items>, "free_means"), survey.weights = )`, `TOL = 1e-10`, 101 points on $[-10,10]$; simulation study | #217 |
| V92 | Profile intervals and score tests under sampling weights and clusters (DESIGN §37.8, §38.8, #217): (a) `profile_ci()` on a weighted 2PL (40 schools of 25, 3% MCAR) for four parameters, with the weights alone and with the clusters: design effects $\delta_k$ (1.54–6.40) from numDeriv person scores and a numDeriv Hessian of a weighted log-likelihood written in R (the Hessian's inverse within $8.5\times10^{-8}$ of mirt's Oakes covariance), end points by `uniroot` on mirt refits with the parameter fixed and `survey.weights`. $\delta_k$ within $10^{-5}$ relative (measured $1.6\times10^{-7}$), end points $10^{-6}$ ($4.3\times10^{-8}$). (b) `lagrange()` on a weighted two-group 2PL (30 schools spanning the groups; intercept DIF in q05): focal q05.d, q05.a + q05.d jointly and q02.a, with the weights alone and with the clusters, as $\mathbf s^\top\mathbf H^{-1}\mathbf C^\top(\mathbf C\mathbf V\mathbf C^\top)^{-1}\mathbf C\mathbf H^{-1}\mathbf s$ from numDeriv scores and Hessian at mirt's weighted restricted estimates: within $10^{-5}$ relative ($1.1\times10^{-7}$); for the DIF item 8.17 (weights) and 4.46 (clusters) against the model-based 15.66 | `mirt(..., survey.weights = )` and `multipleGroup(..., invariance = c(<items>, "free_means", "free_var"), survey.weights = )`, `TOL = 1e-10`, 61 points on $[-6,6]$; numDeriv `jacobian()` / `hessian()`; `uniroot()` | #217 |
| V93 | `bootstrap()` and `profile_ci()` on MH-RM fits (DESIGN §42.9, #217): (a) `profile_ci()` of an MH-RM fit (confirmatory 2PL, two correlated factors, 10 items, $N=1000$; i0.a1, i7.d, the correlation) equals `profile_ci()` of the BA-EM fit on the same quadrature within $10^{-6}$. (b) `validation/simulation/mhrm_bootstrap.py`: the same model fitted by MH-RM (default settings) and bootstrapped nonparametrically with 200 MH-RM replicates (all converged); each replicate's rows also fitted by BA-EM: the MH-RM replicate estimates differ from the BA-EM ones by at most 0.21 bootstrap SE (RMS; MH-RM's Monte Carlo error), the MH-RM bootstrap SEs are 0.992–1.042 of the BA-EM bootstrap SEs of the same replicates and 0.94–1.15 of the BA-EM Oakes SEs (14 min on CPU). (c) Unit tests: a replicate is `fit_mhrm` on its rows with its key; keys reproduce | BA-EM fits of flexpyirt on the same quadrature (validated in V65, V74); simulation study | #217 |
| V94 | Simultaneous linking of multidimensional forms (DESIGN §35.16, #206; no reference implementation exists: equateMultiple and sirt are unidimensional, plink chains pairwise links). (a) One factor: on V70's `est2pl` / `est3pl` forms (every common-item parameter free), the multidimensional criterion and its gradient equal the unidimensional one within $10^{-13}$ / $10^{-11}$ relative, its solution equals equateMultiple's constants within $10^{-8}$ (Haebara and Stocking–Lord on base 1, Haebara on base 3), and the $\kappa$ Jacobians with respect to the item parameters equal the unidimensional ones within $10^{-9}$ (so the covariance is V70's). (b) Four noiseless two-factor 2PL forms in a cycle generated by known diagonal, orthogonal and oblique transformations: constants within $10^{-8}$, criterion $\le10^{-18}$. (c) The same forms with noise: criterion and `between(s, t)` identical for base 1 and base 3 within $10^{-8}$. (d) Three two-factor 2PL forms: `vcov` equals the covariance from central differences of the whole pipeline within $10^{-4}$ relative (diagonal, oblique) | `equateMultiple::multiec()` through V70's reference; recovery, invariance and numerical derivatives (`tests/test_link_multiple_multidim.py`) | #206 |
| V95 | Gibbs sampler, experimental (DESIGN §43). (a) Probit 2PL posterior means and SDs of $a_j$, $d_j$ and $\theta_i$ against `MCMCpack::MCMCirt1d` (4 chains × 200,000 iterations, thin 40; 500 persons, 6 items, 5% missing; the same priors, MCMCirt1d's slope prior untruncated but its smallest slope draw 0.27): every item mean and SD within 4 MCSE of the difference (largest 2.0), every person within 4.5 (largest 3.0), mean squared z-score of the persons in (0.75, 1.3). (b) Split-$\hat R$, rank-normalized $\hat R$, bulk/tail/basic ESS and MCSE of the mean and SD equal R `posterior` 1.8.1 on fixed arrays within $10^{-9}$ relative ($\hat R$ $10^{-5}$: one-ulp ties at the fold), including an odd chain length, ties and one chain. (c) Joint-distribution test (Geweke, 2004) of the plain sweep, of each move, of the ASIS item step and of the HMC item step (fixed step size and metric; probit and logit, alone and with both moves): prior means and variances within 4 MCSE, a broken scale-move Jacobian and a missing log-Jacobian of the HMC transform $u=\log a$ detected (> 8 MCSE); HMC posterior means and SDs agree with the collapsed step within 4 MCSE of the difference. (d) Recovery on simulated data. (e) Truncated-normal draws against the exact moments far in the tail. (f) Logistic 2PL (Pólya–Gamma): PG(1, c) draws against BayesLogit 2.4 `rpg` (empirical CDF at 11 quantiles of $10^6$ reference draws, $c$ from 0 to 15, $|z|<4$, largest 2.8), the exact mean, variance and Laplace transform within 4.5 MCSE; joint-distribution test of the plain logistic sweep and of the collapsed step with both moves; recovery, and agreement of the two item steps. (g) Logistic Rasch (non-centered common slope, DESIGN §43.11): joint-distribution test (Geweke, 2004) of the plain sweep, each group move, the collapsed step and all together, with $a$, $d_1$, $z_1$ and $\theta_1=az_1$ against the prior within 4 MCSE, and the 2PL Jacobian of the scale move ($N-J$ instead of $N-1$) detected (> 8 MCSE); recovery of $\tau$ and $\mathbf d$ with both item steps; with generating slopes 1, intercepts within 1.5 posterior SDs (mean 0.6) and $\tau$ within 0.1 of the mean slope of the logistic 2PL. Posterior against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them: MCMCpack and sirt sample only the probit IRT model, `MCMCpack::MCMChlogit` has an inverse-Wishart prior on the variance; 500 persons, 8 items, $\tau=1.3$, 5% missing; 4 × 25,000 NUTS draws, no divergences, against 4 × 5,000 Gibbs draws): means and SDs of $\tau$ and every $d_j$ within 4 MCSE of the difference (largest 2.0), every person within 4.5 (largest 3.2), mean squared $z$ of the persons in (0.75, 1.3) (1.05). (h) Several groups (DESIGN §43.13; probit and logistic 2PL, reference group at $N(0,1)$): joint-distribution test (Geweke, 2004) with three groups for the plain sweep, each move, the collapsed step, ASIS and all together (logistic: all together), with $a_1$, $d_1$, a reference and a focal $\theta$, $\mu_2$ and $\sigma_2$ against the prior within 4 MCSE; a location move that leaves the focal means in place and a scale move with the one-group shape (offset $-(G-1)$) both detected (> 8 MCSE); one-group runs equal the one-group kernel draw for draw; recovery of the focal means and SDs with both links. Posterior against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them: `MCMCirt1d` has one $N(0,1)$ population, `MCMCirtHier1d` a common variance; 300/200/200 persons, 8 items, 5% missing; 4 × 25,000 NUTS draws, no divergences, against 4 × 5,000 Gibbs draws): means and SDs of every $a_j$, $d_j$, $\mu_g$ and $\sigma_g$ within 4 MCSE of the difference (largest 1.8), every person within 4.5 (largest 3.9), mean squared $z$ of the persons in (0.75, 1.3) (1.01). (i) Logistic 2PL posterior against NUTS in NumPyro 0.22 with the same model and priors (500 persons, 8 items, slopes 0.8 to 2.5, 5% missing; 4 × 25,000 NUTS draws, no divergences, against 4 × 5,000 Gibbs draws): means and SDs of every $a_j$ and $d_j$ within 4 MCSE of the difference (largest 2.4), every person within 4.5 (largest 3.5), mean squared $z$ of the persons in (0.75, 1.3) (1.09). (j) Probit graded model (DESIGN §43.14; items with 2, 3 and 4 categories, thresholds drawn from their ordered prior by sorting): joint-distribution test (Geweke, 2004) for the plain sweep (Albert & Chib, 1993), each move, the collapsed step, all together and with three groups, with $a$, the binary item's $d$, the three thresholds of the 4-category item (exact moments of normal order statistics) and a $\theta$ against the prior within 4 MCSE; a collapsed step without the proposal density in its Metropolis ratio and a location move that shifts only the first threshold both detected (> 8 MCSE). Recovery with both item steps (items with 2 to 5 categories, 5% missing); on binary items the posterior means and SDs equal those of the probit 2PL sampler within 4 MCSE of the difference; an empty category and missing responses run. Posterior against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them: `MCMCpack::MCMCordfactanal` has flat cut points with the first fixed at 0; 500 persons, 8 items with 2 to 5 categories, 5% missing; 4 × 25,000 NUTS draws, no divergences, against 4 × 5,000 Gibbs draws): means and SDs of every $a_j$ and threshold within 4 MCSE of the difference (largest 2.2), every fifth person within 4.5 (largest 3.0), mean squared $z$ of those persons in (0.6, 1.5) (1.16 for the means, 0.96 for the SDs). (k) 3PL, probit and logistic (DESIGN §43.15; latent guessing indicators, Béguin & Glas, 2001; Sahu, 2002; $g_j$ drawn from a Beta(2, 5) prior): joint-distribution test (Geweke, 2004) for the plain sweep, each move, the collapsed step, ASIS, the joint step on $(a_j,d_j,\mathrm{logit}\,g_j)$, all together, the logistic sweep (plain and all together) and all together with three groups, with $a_1$, $d_1$, $g_1$, $g_3$ and a $\theta$ against the prior within 4 MCSE; indicators drawn without $1-g_j$ in the denominator and a joint step without the logit Jacobian both detected (> 8 MCSE; 52 and 45). Recovery of $a_j$, $d_j$ and $g_j$ with both links (1,500 persons, 10 items, $g_j$ 0.1 to 0.3, 5% missing); with a Beta(1, $10^6$) prior on $g_j$ the posterior means and SDs of $a_j$ and $d_j$ equal those of the probit 2PL sampler within 4 MCSE of the difference; binary, graded, Rasch and several-group runs are bit-identical to the kernel before the 3PL. Marginal person step for the one-factor 3PL (DESIGN §43.22, #263; the guessing indicators integrated out when $\theta_i$ is redrawn): joint-distribution test of the step alone, with all moves, logistic and with three groups within 4 MCSE; the step without its proposal density detected (> 8 MCSE); on the design of #263 (3,000 persons, 12 items, $g_j=0.2$) the minimum bulk ESS is at least 3 times that without the step (slow test), the posterior means of $a$ and $d$ agree with those of the sampler without it within 4 combined MCSE, and the true values lie in the 99% intervals. Posterior of the logistic 3PL against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them: MCMCpack has no 3PL, sirt's `mcmc.3pno.testlet` samples a probit 3PL with its own priors; 600 persons, 10 items, $g_j$ 0.1 to 0.3, 5% missing, Beta(5, 17) prior; 4 × 25,000 NUTS draws, no divergences, against 4 × 5,000 Gibbs draws with the joint step): means and SDs of every $a_j$, $d_j$ and $g_j$ within 4 MCSE of the difference (largest 2.4), every fifth person within 4.5 (largest 3.1), mean squared $z$ of those persons in (0.6, 1.5) (1.08 for the means, 1.05 for the SDs). (l) Several factors (DESIGN §43.16): with one factor the sweep equals the one-factor sweep draw for draw (relative $10^{-9}$; every move set, both links, with groups and graded items) and the public functions with `factors={"F": all items}` equal those without; the closed-form Jacobian of the partial-correlation transform equals automatic differentiation ($K=2,3,4$). Joint-distribution test (Geweke, 2004) with two factors (two items each and a cross-loading item), $\boldsymbol\Phi$ from the LKJ prior by the C-vine method: the plain sweep, each move, the collapsed step, all together, the logistic link (plain and all), graded items (plain and all), orthogonal factors with three groups (collapsed and augmented), and the scale moves under LKJ(0.5); the correlation step alone with $K=3$ (LKJ(1)) and $K=4$ (LKJ(2)); slopes, an intercept or threshold, both coordinates of a $\theta$, the correlation and the focal groups' parameters within 4 MCSE. A correlation step without the Jacobian (33.8 MCSE) and scale moves that ignore the correlation (the one-factor move; 11.2 MCSE on the mean of $\theta_{i1}^2$, LKJ(0.5), 160,000 sweeps) are detected. Recovery of loadings, intercepts and the correlation with both item steps, the logistic link and graded items. Posterior against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them: `MCMCpack::MCMCirtKd` has independent factors; 500 persons, 10 items, four per factor and two cross-loading, $\rho=0.5$, 5% missing; 4 × 25,000 NUTS draws, no divergences, largest $\hat R$ 1.0002, against 4 × 5,000 Gibbs draws): means and SDs of every free slope, intercept and the correlation within 4 MCSE of the difference (largest 2.2), both coordinates of every fifth person within 4.5 (largest 3.5), mean squared $z$ of those persons in (0.6, 1.5) (0.88 for the means, 1.13 for the SDs). (m) Exploratory models (DESIGN §43.17): confirmatory, one-factor, graded, multiple-group, 3PL and Rasch draws unchanged bit for bit against develop (35 configurations of the public functions). Joint-distribution test (Geweke, 2004) with $K=2$, five items and $\mathbf a_j\sim N(\mathbf 0,\mathbf I)$ on rotation-invariant statistics ($\lVert\mathbf a_1\rVert^2$, $\mathbf a_1^\top\mathbf a_2$, $\mathbf a_1^\top\boldsymbol\theta_1$, $\lVert\boldsymbol\theta_1\rVert^2$, an intercept or threshold, the mean of $\lVert\boldsymbol\theta_i\rVert^2$): the plain sweep, each move, the collapsed step, all together, the logistic link (plain and all) and graded items (plain and all) within 4 MCSE (largest 2.1); the confirmatory, truncated slope step under the exploratory prior is detected (63.9 MCSE on $\mathbf a_1^\top\mathbf a_2$). The rotation and alignment recover known rotations, sign flips and permutations (oblimin, varimax, geomin, none; every draw the same matrix to $10^{-6}$, equal to `rotate()` up to one signed permutation, $\eta_{ij}$ unchanged to $10^{-10}$). Recovery up to rotation: Tucker congruence after Procrustes above 0.95 with both item steps, the logistic link (geomin) and graded items (varimax) (0.996 and 0.997 for the probit, collapsed). Posterior means of the oblimin loadings within 0.06 of BA-EM's `loadings(rotation="oblimin")` (largest 0.027; $\phi$ 0.328 against 0.335; logistic 2PL, 1,000 persons). Posterior against NUTS in NumPyro 0.22 with the same model and priors (500 persons, 8 items, two cross-loading, generated with correlated factors, 5% missing; 4 × 25,000 NUTS draws thinned by 5, no divergences, largest $\hat R$ 1.0006, against 4 × 5,000 Gibbs draws, oblimin): means and SDs of the communalities, intercepts and off-diagonal entries of $\boldsymbol\Lambda\boldsymbol\Lambda^\top$ within 4 MCSE of the difference (largest 3.7), $\lVert\boldsymbol\theta_i\rVert^2$ of every fifth person within 4.5 (largest 3.1), mean squared $z$ of those persons in (0.6, 1.5) (1.07 for the means, 0.96 for the SDs). The mean squared $z$ of the eight communalities is 2.5 with the committed Gibbs key and 0.20 and 1.34 with two other keys, with signs that change, so it is the noise of a few correlated $z$, not a bias. (n) Several factors with 3PL guessing (DESIGN §43.18; the two-factor pattern of (l), $g_j$ from a Beta(2, 5) prior): joint-distribution test (Geweke, 2004) of the sweep given the guessing indicators, each move, the collapsed step, the joint step on $(\mathbf a_j,d_j,\mathrm{logit}\,g_j)$ with masked slopes and all together, probit and logit, correlated (LKJ(1)) and orthogonal factors and orthogonal factors with three groups (14 cases): slopes including the cross-loading, an intercept, two guessing parameters, both coordinates of a $\theta$, the correlation and the focal groups' parameters within 4 MCSE (largest 3.1); indicators drawn from the first factor's predictor only (38.5 MCSE) and a joint step that checks only the first slope's sign (23.9 MCSE) are detected. With one factor the sweep equals the one-factor 3PL sweep draw for draw (largest relative difference $1.3\times10^{-11}$ over 60 sweeps; both links, both `guessing_step` values, both item steps, with groups) and the public functions with `factors={"F": all items}` equal those without; every existing configuration (binary, graded, Rasch, groups, HMC, the 3PL with one factor, factors without guessing; 76 runs) is bit-identical to the kernel before this change. Recovery of loadings, intercepts, $g_j$ and the correlation with both links (2,000 persons, 10 items, $g_j$ 0.1 to 0.3, 5% missing). Posterior of the logistic two-factor 3PL against NUTS in NumPyro 0.22 with the same model and priors (no R package matches them; 600 persons, 10 items, four per factor and two cross-loading, $\rho=0.5$, $g_j$ 0.1 to 0.3, 5% missing, Beta(5, 17) prior; 4 × 25,000 NUTS draws, no divergences, largest $\hat R$ 1.0003, against 4 × 5,000 Gibbs draws with the joint step): means and SDs of every free slope, intercept, $g_j$ and the correlation within 4 MCSE of the difference (largest 2.4), both coordinates of every fifth person within 4.5 (largest 2.9), mean squared $z$ of those persons in (0.6, 1.5) (0.92 for the means, 1.02 for the SDs). Mixing (bulk ESS of 20,000 Gibbs draws, smallest to largest, and the largest $\hat R$): $g_j$ 2,393 to 4,322, $\hat R$ 1.0020; the correlation 1,057, $\hat R$ 1.0025 (NUTS: $g_j$ 31,611 to 48,670 and the correlation 17,428 of 100,000). (o) Correlated factors with several groups (DESIGN §43.19; each focal group with its own means, SDs and LKJ correlation matrix, the reference group with its own correlation matrix): with one group the new kernel path equals the correlated sampler of (l) draw for draw (relative $10^{-9}$; plain, all moves, logistic, graded), and existing configurations are bit-identical to the code before. Joint-distribution test (Geweke, 2004) with two factors and three groups (8/4/4 persons), every $\boldsymbol\Phi_g$ from the LKJ prior: the plain sweep, each move, the collapsed step, all together, the logistic link (plain and all), graded items, and the scale moves under LKJ(0.5); two slopes, a reference and a focal $\theta$, a focal mean and SD, the reference and a focal correlation, an intercept and the mean of $\theta_{i1}^2$ over the reference persons within 4 MCSE (plain sweep: largest 1.5). An SD step that ignores the correlation (17.2 MCSE on a focal SD, LKJ(0.5), 80,000 sweeps) and a scale move with the one-group shape (26.0 MCSE on the variance of a focal mean) are detected. Recovery of the focal means, SDs and every group's correlation (1,700 persons). Posterior against NUTS in NumPyro 0.22 with the same model and priors (300/150/150 persons, 10 items, correlations 0.4/0.7/0.0, 5% missing; 4 × 25,000 NUTS draws, no divergences, largest $\hat R$ 1.0003, against 4 × 5,000 Gibbs draws): means and SDs of every free slope, intercept, focal mean and SD and every group's correlation within 4 MCSE of the difference (largest 2.8), both coordinates of every fifth person within 4.5 (largest 2.9), mean squared $z$ of those persons in (0.6, 1.5) (1.09 for the means, 1.02 for the SDs). (p) Several groups for Rasch (DESIGN §43.21; logistic, common slope, the groups' means and SDs on the $z$ scale with their priors there, reported on the $\theta$ scale): joint-distribution test (Geweke, 2004) with three groups for the plain sweep, each move, the collapsed step and all together, with $\tau$, $d_1$, a reference and a focal $z$, $m_2$ and $s_2$ against the prior within 4 MCSE (largest 1.9); a location move that leaves the $m_g$ in place and a scale move with the one-group shape (offset $-(G-1)$) both detected (26 and 69 MCSE); one-group runs equal the one-group Rasch kernel draw for draw, and every existing configuration is bit-identical to the kernel before; recovery of $\tau$, $\mu_g$ and $\sigma_g$ with both item steps. Posterior against NUTS in NumPyro 0.22 with the same model and priors (250/150/100 persons, 8 items, $\tau=1.3$, 5% missing; 4 × 20,000 NUTS draws thinned by 2, no divergences, largest $\hat R$ 1.0004, against 4 × 5,000 Gibbs draws): means and SDs of $\tau$, every $d_j$, $\mu_g$ and $\sigma_g$ within 4 MCSE of the difference (largest 2.5), every person within 4.5 (largest 3.6), mean squared $z$ of the persons in (0.75, 1.3) (1.12 for the means, 1.06 for the SDs) (q) Joint person–item HMC for the 3PL (`guessing_step="hmc"`, DESIGN §43.23; one static HMC transition on $(\boldsymbol\theta,\log\mathbf a,\mathbf d,\mathrm{logit}\,\mathbf g)$ with the guessing indicators integrated out, then the location and scale moves): joint-distribution test (Geweke, 2004) of the sweep with a fixed step size and block-diagonal metric (10 persons, 3 items, $g_j$ from a Beta(2, 5) prior, 40,000 iterations), both links with and without the moves, largest $|z|$ 1.9; dropping the log-Jacobian of $u_j=\log a_j$ fails it ($z=-425$, mean of $a_1$), and so does dropping that of $\lambda_j=\mathrm{logit}\,g_j$ ($z=-75$, mean of $g_3$). The target equals item 15's joint-step target plus the persons' $N(0,1)$ prior and the Jacobian of $\log a_j$ to $10^{-12}$; small steps conserve energy; a rejected transition keeps the state bit for bit. Recovery with both links (1,500 persons, 10 items, 5% missing). Against the V95k NUTS reference (4 × 2,500 draws after 1,000 warm-up): the means and SDs of every $a_j$, $d_j$, $g_j$ within 4 MCSE of the difference (largest 2.1 for the means, 3.1 for the SDs), every fifth person within 4.5 (largest 3.4), mean squared $z$ of those persons 1.19 for the means and 0.61 for the SDs; bulk ESS of the item parameters 3,569 to 7,459 of 10,000 draws (NUTS: 28,211 to 62,163 of 100,000), largest $\hat R$ 1.0012. | `MCMCpack::MCMCirt1d` (`validation/r/v95a_mcmcirt1d_reference.R`), R `posterior` (`v95b_posterior_diagnostics_reference.R`), BayesLogit (`v95d_polya_gamma_reference.R`), NumPyro NUTS (`validation/numpyro/v95_nuts_references.py`, `v95h_groups_reference.py`, `v95j_graded_reference.py`, `v95k_3pl_reference.py`, `v95l_factors_reference.py`, `v95m_exploratory_reference.py`, `v95n_factors_3pl_reference.py`, `v95o_factors_groups_reference.py`, `v95p_rasch_groups_reference.py`); `tests/test_experimental_gibbs.py`, `tests/test_experimental_gibbs_hmc.py`, `tests/test_experimental_gibbs_rasch.py`, `tests/test_experimental_gibbs_groups.py`, `tests/test_experimental_gibbs_graded.py`, `tests/test_experimental_gibbs_3pl.py`, `tests/test_experimental_gibbs_factors.py`, `tests/test_experimental_gibbs_exploratory.py`, `tests/test_experimental_gibbs_factors_3pl.py`, `tests/test_experimental_gibbs_factors_groups.py`, `tests/test_experimental_gibbs_rasch_groups.py`, `tests/test_experimental_gibbs_joint_hmc.py`, `tests/test_experimental_gibbs_reference.py` | §43 |
| V96 | Factor copulas, stage 3 (DESIGN §40.8, results in §40.9, #216): the $t_\nu$ link ($\nu=1,3,5,9$, one factor, $K=4$ and $K=2$) and two factors (bivariate normal, $t_3$, Frank, Gumbel, survival Gumbel; $K=4$, and $K=2$ for normal and Gumbel), 13 cases, $N=800$, 6 items. Thresholds fixed at the sample proportions, started at FactorCopula's estimates: log-likelihood within $10^{-6}$ below and $10^{-5}$ above ($2\times10^{-3}$ for survival Gumbel), $\delta$ within $10^{-3}$ ($2\times10^{-2}$ for survival Gumbel). Unit tests: the $t$ conditional against the SciPy formula and the copula density, derivatives finite at $z=0$, the two-factor normal link against the ordered probit model, margins. `tests/test_factor_copula.py`, `tests/reference/factorcopula/v96_factor_copula_two_factors.json` | FactorCopula 0.9.3 `mle1factor(copF1 = "bvt<nu>")` and `mle2factor(copF1 =, copF2 =)`, `gl` = flexpyirt's default grid (61 points for one factor, 31 for two); R 4.5.2 | field |
| V97 | Stochastic optimisation by MALA with minibatches (DESIGN §46). mirt has neither MALA nor minibatches, so the estimates are compared, not the algorithm. (a) The MALA kernel: one step equals the proposal and the acceptance ratio written with scipy's normal densities (GRM, missing responses), and a vanishing step size is always accepted. With the parameters fixed at the BA-EM estimate, the mean and SD of 20,000 steps per person agree with the EAP and its SE on the product grid (300 persons; two-factor 2PL: largest difference of means 0.021, SDs within 3.1%, acceptance 0.57 at the tuned $h=0.36$; the random walk of §42 with the same number of draws: 0.043 and 5.6%; tolerances 0.05 and 7%; also a GRM). (b) `MHRM(sampler="mala")` on the two-factor confirmatory 2PL of V74a ($N=2000$) against BA-EM: seeds 0–2 largest difference 0.022, 0.036, 0.033 (RMS 0.009–0.015), Louis SEs within 1.4–3.0% of Oakes (the tolerances of V74a: 0.06 and 4%). (c) `SOMALA()` and `SOMALA(batch_size=500)` against BA-EM. The 2PL of V74a, seeds 0–2: all persons 0.024, 0.056, 0.046 (RMS 0.09–0.17 SE), SEs within 1.8–4.8%, 250–300 epochs; batches of 500: 0.018, 0.032, 0.054 (0.07–0.14 SE), SEs within 1.8–4.8%, 250–700 epochs; batches of 250: 0.017, 0.019, 0.039. A two-factor confirmatory GRM ($K=4$, cross-loadings, $N=2000$), seeds 0–1: 0.025 (0.12 SE RMS), SEs within 2.2%; batches of 500: 0.044, 0.034, SEs within 4.4%. Tolerances: 0.06 (GRM 0.07), RMS 0.3 SE, SEs 7%, log-likelihood 0.5; the fits converge and no step is halved. (d) The six-factor independent-cluster 2PL of V78a against the separate unidimensional fits, batches of 500, seeds 2–3: largest 0.25 and 0.53 SE (RMS 0.10, 0.15), SE ratios 0.89–1.09 (median within 0.3%); all persons: 0.36 and 0.61 SE (the bounds of V74b: 1 SE, RMS 0.3 SE, median SE ratio 3%). (e) mirt: the confirmatory GRM of V74c against mirt EM, batches of 500, seeds 4–5: largest difference 0.035, Louis SEs within 2.7% of mirt's Oakes SEs (all persons: 0.030, 0.021; the tolerances of V74c: 0.06 and 6%); the six-factor exploratory 2PL of V78c against mirt's MH-RM, seed 3: intercepts within 0.041, communalities 0.039, oblimin loadings 0.049 (the tolerances of V78c). `MHRM(sampler="mala")` on the same cases (not in the tests): V78a 0.59 and 0.24 SE, V74c 0.030 and 0.028, V78c 0.039, 0.037, 0.053. (f) Unit tests: the batch gradient equals the mean of the per-person scores and the curvature the diagonal of the complete-data information; an epoch equals its updates composed by hand; an infeasible step is halved; the same key gives the same fit; JSON round trip (schema 19) and a schema-18 `MHRM` file; specification errors. (h) The log-likelihood setting (DESIGN §46.13): with `loglik=None` the result has NaN, the same estimates, a working quadrature and a JSON round trip, and `compare_fits()` refuses it; the importance-sampling estimator at the BA-EM estimate against the log-likelihood on the product grid (two-factor 2PL and GRM, $N=2000$, 1000 draws, 8 seeds): differences $-0.55$ to $+0.07$ and $-0.55$ to $-0.01$ with reported standard errors 0.37 and 0.32, smallest effective sample size 545–801 (tolerances: every difference within 4 standard errors, their mean within 3 standard errors of the mean, standard error below 0.5); `SOMALA(loglik="importance")` and `MHRM(loglik="importance")` within 1.5 of the quadrature value at the same estimate. (i) The update of a free correlation matrix along its Cholesky rows (DESIGN §46.6): a correlation matrix whatever the step (three factors, steps up to 3), equal to the plain step to first order (error quadratic in the step), equal to the formula written out, and the plain step for a group with fixed correlations. The numbers of (c)–(e) were measured before the defaults changed on 2026-12-14 (ten consecutive windows instead of three, an average over 500 epochs instead of 100, the step size tuned after the burn-in, the Cholesky-row update) and on 2026-12-22 (the relative stopping rule of (n)); the tests pass with the new defaults within the same tolerances, and the numbers have not been measured again. (j) `batch_sampling` (DESIGN §46.5): the batches of `"permutation"` are the cut permutation and those of `"independent"` are draws of $n$ of $N$ without replacement, every person with frequency $n/N$ (within 0.03 over 2000 batches); a two-factor 2PL fit ($N=2000$, $n=250$, the same key) differs between the two by at most 0.015 in the estimates and 0.04 in the log-likelihood (tolerances 0.1 and 1.0). Speed is not measured yet (DESIGN §46.9 (g)). (k) The complete-data derivatives taken in chunks of persons equal those of one pass (DESIGN §46.5; 203 persons in chunks of 41, two groups, missing responses; relative $10^{-12}$; `tests/test_mhrm.py`). All numbers 2026-12-14 (l) The preconditioner keeps the whole block of the latent distribution (DESIGN §46.4, #313): `curvature` equals the masked `complete_derivatives`, a step solves with it, and a block that is not positive definite falls back to the diagonal; eight factors with every correlation 0.6 (six 2PL items each, $N=2000$, 300 epochs) give correlations with mean within 0.04 of 0.6 and all above 0.48 (measured 0.581, 0.520–0.659; with the diagonal alone 0.489, 0.426–0.570). (m) Starting values from a linear factor model (DESIGN §46.7, #323): from an exact correlation matrix the EM recovers the loadings and factor correlations within 0.02 with cross-loadings, with a general factor and with correlations fixed at 0.4; the draws are standardised, follow the traits (correlation above 0.6) with a reverse-keyed item and a cross-loading, have the correlation of the traits within 0.08, and change by less than 0.02 for the other persons when one person has missing responses; the start applies to a confirmatory model without a table; on eight factors ($N=500$) it is close to a stationary point of the complete-data log-likelihood given the draws (the next scaled step is below $10^{-2}$) and its correlations are those of the draws to $10^{-8}$; the latent parameters set from the moments of the draws equal the correlations of the draws to $10^{-12}$ with a gradient below $10^{-10}$; on 30 factors (435 correlations, $N=400$, factors correlated through one common factor) the start has the correlations of the draws to $10^{-8}$ (with sum scores, Newton steps alone left them off by 0.55 on these data, and by up to 0.33 on the authors' data; with four common factors or 20 factors they reached them, so those data do not detect the fault). (n) The stopping rule (DESIGN §46.7, #322): the complete-data standard error equals $\sqrt{[\mathbf C^{-1}]_{kk}/N}$ (relative $10^{-10}$) and falls back to the floored diagonal when the latent block is not positive definite; the drift compares the two halves; the fit stops at the first check that passes, looks at the epochs it averages, and never before `n_average` epochs; on two factors with $N=200$ the relative rule stops at its first check (550 epochs with the burn-in) and the absolute rule not within 650; a schema-19 file reads as `stopping="absolute"`. Measured, not in the tests (2026-12-22, `validation/simulation/somala_stopping/`): the relative rule stops with an error of 0.05–0.25 complete-data SE (RMS) with two and eight factors ($N$ = 200 to 10,000) and of 1.7 from the library's starting values and 1.1 from the linear-model start on the authors' IPIP-NEO-300 data (30 factors, 30,000 persons, against the maximum of the marginal likelihood found without SOMALA; the table of DESIGN §46.7). (g) `bootstrap()` and `profile_ci()` of SOMALA fits (DESIGN §46.15): a replicate is `fit_somala` on its rows with its key from the estimates, and keys reproduce; in a two-group fit (SOMALA and MH-RM) the groups keep their sizes, respondents and missing cells; `profile_ci()` equals that of the BA-EM fit on the same quadrature within $10^{-6}$ (three parameters including the correlation). `validation/simulation/somala_bootstrap.py` (two factors, $N=1000$, 200 replicates, all converged, each also fitted by BA-EM; full batch / `batch_size=200`): replicate differences at most 0.12 / 0.13 bootstrap SE (RMS), bootstrap SEs 0.984–1.008 / 0.974–1.004 of BA-EM's, slope of the replicate estimates on BA-EM's 0.980–1.006 / 0.967–1.002. Eight factors (16 replicates, against long SOMALA fits of the same rows started from the data): bootstrap SEs 0.97–0.99 and slopes 0.95–0.98 of the long fits' by kind of parameter. | flexpyirt's BA-EM on product grids (checked in V65 and V74), the exact factorization of V78a, the mirt references of V74c and V78c (`tests/reference/v74_mhrm.json`, `v78_mhrm.json`); `tests/test_somala.py` | §46 |
| V98 | Robust Haebara linking, `link(..., loss=)` (DESIGN §47). `tests/test_robust_linking.py` (the comparisons are marked slow and run nightly). (a) `loss="power", power=2` and `loss="pseudo_huber"` with a large `huber_scale` return the constants of the squared loss (to $10^{-8}$); the criterion at fixed constants equals the R reference to $10^{-12}$ (relative). (b) A reference built in R: the criterion written from its formula and minimised with `optim` and `nlminb` (2PL, 3PL and graded anchors with 3 of 20, 2 of 15 and 2 of 12 drifted; $p\in\{1,0.5\}$, $\varepsilon\in\{10^{-3},10^{-4}\}$, $\delta\in\{0.05,0.1\}$; `symmetric` on and off): the criterion at the reference's constants to $10^{-12}$ (relative), the constants to $10^{-8}$, minimised criterion $10^{-10}$; result: $4\times10^{-11}$ and $6\times10^{-15}$ over 42 links. (c) `sirt::linking.haebara` (`dist="Lp"`) with a weight of $10^4$ on the source form, whose joint estimator then tends to the pairwise link ($A=1/\sigma$, $B=-\mu/\sigma$): constants to $10^{-4}$ (sirt 4.2.133: $6\times10^{-6}$ to $3\times10^{-5}$). (d) Jacobians against central differences, and `vcov` against links recomputed on draws of the item parameters (Jacobians $10^{-6}$ relative, SEs 6% relative for $\varepsilon\ge10^{-3}$ and $\delta\ge0.03$; DESIGN §47.6 has the grid). (e) Recovery with 20% of the anchors drifting: the RMSE of $p=1$, $\varepsilon=10^{-3}$ below 0.6 of the squared one. Against `screen_common_items()` followed by the squared link: `validation/simulation/robust_linking/drift.py` (0–40% of the anchors drifting, in both or one direction, with parameter noise and with fitted forms); the test runs the public functions on 5 replications with 30% drifting in one direction and requires displacement screening to beat the robust losses, these to beat the squared loss, and robust z screening to be worse than $\delta=0.03$ (DESIGN §47.8 has both tables). (f) Several factors (`tests/test_robust_linking_multidim.py`), without a reference implementation: the criterion against a NumPy recomputation ($10^{-12}$ relative; $D=2,3$, all transformations), its minimum against SciPy's Nelder–Mead ($10^{-5}$), $D=1$ against the links of (b) and simple structure against one link per factor, and Jacobians against central differences. (g) `screen_common_items(loss=)`: every step equals `link()` with the same loss, the displacement is recomputed (`tests/test_screening.py`); the simulation is in DESIGN §47.8. (h) `item_weights=` (`tests/test_item_weights.py`): the forms of (b) with a weight on every common item, squared, power and pseudo-Huber losses, both directions, constants to $10^{-8}$ and criterion to $10^{-10}$ relative; sirt with weight $10^4/\omega_j$ on the source study to $10^{-4}$; `vcov` against central differences of a NumPy criterion ($10^{-5}$ relative); weight 0 equals leaving the item out, also with two factors; the checks of (f) (criterion, minimum, Jacobians; $D=2$, and $D=3$ for the criterion) repeated with a weight on every item. | `optim` + `nlminb` on the criterion written in R (`validation/r/v98_robust_haebara_reference.R`); `sirt::linking.haebara(dist="Lp", pow=, eps=)` with a weight column; (h) `validation/r/v98h_item_weights_reference.R` | §47 |
| V99 | Precision-weighted linking (DESIGN §48, #315). (a) The published example of van der Linden & Barrett (2016): Table 1 gives Table 3's $\hat u_j$, $\hat v_j$ within 4.9e-4 (tolerance 6e-4, the rounding of Table 1), and Table 2 gives the delta-method $\hat\sigma_{u_j}$ within 3.0% and $\hat\sigma_{v_j}$ within 10.6% (tolerances 3.5% and 12%; Table 2 prints three decimals, so a variance printed as 0.001 lies anywhere in [0.0005, 0.0015)). Table 3 gives Table 4's precision-weighted row (1.226, 0.026, −0.684, 0.023) within 1e-3. With a block-diagonal covariance the delta method equals Eq. 62 to 1e-12. (b) `validation/r/v99_pw_linking_reference.R` repeats the computation in base R with hand-derived gradients, on mirt's estimates and Oakes covariance blocks of V20a (2PL), V20d (3PL), V20b (GRM, $K=4$), V20c (GPCM, $K=4$) and V20f (5 2PL + 3 GPCM anchors). For the polytomous cases it forms one $\hat v_{jk}$ per GRM boundary or GPCM step and the within-item weights $\hat\Sigma_j^{-1}\mathbf 1$ by `solve()` (§48, item 8). On identical inputs, the item constants, item SEs, weights and the covariance of $(A,B)$ agree within 7e-15 (tolerance 1e-10 relative). End to end, with both forms calibrated in flexpyirt, $(A,B)$ agree within 6.9e-10, item constants within 7.6e-10 and SEs within 7.4e-10 relative in all five cases (tolerances 1e-7, 1e-7 and 1e-6). The full-covariance SE of $A$ is 0.0432 against 0.0343 from Eq. 62 for V20a, 0.0663 against 0.0660 for V20d, 0.0393 against 0.0309 for V20b, 0.0401 against 0.0308 for V20c and 0.0422 against 0.0341 for V20f; $B$ is 0.5129 (V20b), 0.4806 (V20c) and 0.5376 (V20f), none of the within-item weights negative. (c) Unit tests: exact recovery on fixed items (2PL, and 2PL + GRM + GPCM anchors); agreement of simulated 2PL + GRM + GPCM forms with a NumPy delta method with per-item GLS weights; the paper's estimator on the dichotomous subset; negative within-item weights and a singular block; the zero-variance rules; one multiple-group fit on both sides (shared anchors give $(1,0)$ with zero covariance); agreement with a NumPy delta method; the sensitivities through `inverse()`, `link_chain()` and `irt_equate(se=True)`; errors. All numbers 2026-12-15. | the paper's tables; base R on mirt 1.48.5 (`2b342bb`) calibrations from V20; `tests/test_pw_linking.py`, `tests/reference/v99_pw_linking.json` | §48 |
| V98i | The default `huber_scale` (DESIGN §47, a study, not in CI): $\delta\in\{0.01,0.015,0.02,0.03,0.05\}$ against the squared loss, with noise on the parameters (57 conditions, 4,000 draws each) and with calibrated forms (33 conditions, 2,000 each, new seeds). In every calibrated condition one replication equals `link()` ($10^{-6}$; largest difference $3\times10^{-10}$). No value meets the three criteria set beforehand; the default stays 0.03. | true constants; the spread over replications (`validation/simulation/robust_linking/huber_scale.py`) | §47 |
| V100 | Likelihood-based simultaneous linking (DESIGN §35.18): `link_multiple(method="likelihood")` on base forms 1 and 3 and `"independent_likelihood"` on base form 1, on V70's forms (the fits and covariance matrices of `tests/reference/v70_link_multiple.json`). `multiec()` stops its BFGS at `optim()`'s default relative tolerance of $10^{-8}$, so the reference also stores the minimum of equateMultiple's own objective functions (`profLikRcpp`, `ProfLik_unc_Rcpp`, with the arguments `multiec()` builds) found by `nlminb()` from that solution (largest gradient $1.8\times10^{-5}$). Constants: $2\times10^{-7}$ against that minimum (observed $\le3.2\times10^{-8}$) and $2\times10^{-4}$ against `multiec()` itself (observed $\le5.9\times10^{-5}$). Covariance (delta method, `obsinf = FALSE`, which equateMultiple computes at its own solution with forward differences): $2\times10^{-3}$ of its largest entry (observed $\le3.6\times10^{-4}$), SEs $2\times10^{-3}$ relative. `criterion` equals the `indlik` objective to $10^{-9}$ relative and is the same for both base forms (`lik`'s objective differs from `criterion`/2 by a constant holding $\log\det\mathbf V$, so it is not compared). equateMultiple's default SEs (`obsinf = TRUE`) are stored for information: 0.89–1.00 times the delta method's, checked to lie in $[0.9,1.05]$ for base form 1. Internally (`tests/test_link_multiple.py`): exact recovery, the same criterion and `between()` for every base, and SEs equal to central differences of the whole pipeline with the weight matrix fixed to $10^{-4}$ | `modIRT()`; `multiec(method = "lik", obsinf = FALSE / TRUE, base = 1 / 3)`, `multiec(method = "indlik")` (equateMultiple 1.2.0, equateIRT 2.5.2, no mirt); `validation/r/v100_link_multiple_likelihood_reference.R` | §35.18 |
| V101 | Hierarchical item prior with item covariates and its consensus across periods, experimental (DESIGN §49). `tests/test_experimental_gibbs_hierarchical.py`, `tests/test_experimental_population.py`, `tests/test_experimental_consensus_population.py` (the joint-distribution tests, the recovery, the NUTS comparison and the simulation are marked slow and run nightly). (a) Joint-distribution test (Geweke, 2004) of the sweep with $\xi_j=(\log a_j,b_j)\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$, probit and logit, with and without the group moves, and with the location move alone: first and second moments of $\log a_1$, $b_1$, $\theta_1$, $B_{11}$, $B_{12}$ and the three elements of $\boldsymbol\Sigma$ against $2\times10^6$ forward draws within 4 MCSE; a broken scale-move Jacobian detected (> 5 MCSE). (b) NUTS in NumPyro 0.x (`validation/numpyro/v101_hierarchical_reference.py`; 4 × 25,000 draws, 3 divergences, largest $\hat R$ 1.0003, smallest bulk ESS 36,426) on the same model and priors, 400 persons, 12 items, two covariates plus the intercept, 5% missing, logistic link: means and SDs of every $a_j$, $d_j$, coefficient and element of $\boldsymbol\Sigma$ within 4 MCSE of the difference (largest: $a$ 1.06 / 1.68, $d$ 1.46 / 1.72, coefficients 0.99 / 1.13, $\boldsymbol\Sigma$ 1.44 / 1.43), persons within 4.5 (largest 2.85 / 2.89, mean squared $z$ 1.05 / 0.97). Before the defensive mixture proposal of DESIGN §49.4 one chain kept items about 10 SDs away ($\hat R$ 1.55, ESS 7); after it $\hat R\le1.02$, ESS $\ge$ 306 of 1,600. (c) Recovery, logit and probit (2,000 persons, 40 items): every coefficient within 3 posterior SDs of the truth, each SD of $\boldsymbol\Sigma$ within 30% (logit: 0.30 / 0.55 for true 0.3 / 0.6). (d) `link_population` equals the regression of the linked item parameters and the linked sample covariance to $10^{-12}$; a link and its inverse return the input; per-draw links. (e) `log_cholesky_mean` against a BFGS minimisation of the weighted log-Cholesky Fréchet functional ($k$ = 2, 3; $10^{-8}$) and its special cases. (f) `combine_gaussian` against the pooled posterior of a conjugate normal model ($10^{-12}$), the fixed prior with absent items, rejection of an indefinite result; `population_from_items` with exactly known items against the conjugate posterior of $(\mathbf B,\boldsymbol\Sigma)$. (g) Three periods of 800 persons (40 items, 10 anchors and 10 of their own each, probit) combined by `consensus_population` against one pooled hierarchical fit, linked from the persons' posterior means: with `population="items"` coefficients within 0.25 pooled SDs (measured 0.03), SD ratios in (0.85, 1.15) (0.96–1.01), the SDs of $\boldsymbol\Sigma^*$ within 10% (0.996, 1.001), items within 0.4 (0.19), item SD ratios in (0.85, 1.3) (0.95–1.18); the paper's combination (`population="periods"`) is overconfident with anchors (coefficient SD ratios 0.83–0.95, required < 1). (h) Per-draw links with their uncertainty (`link_periods`, `consensus_population(..., links=)`; DESIGN §49.14): the formula equals the joint posterior variance for shift-only links ($10^{-10}$); item SDs within 0.93–1.10 of a directly computed Gaussian joint posterior with free links; constant links equal fixed `scales=` / `shifts=` ($10^{-8}$); three logistic periods with different populations against one NUTS posterior of all responses with free period means and SDs (`validation/numpyro/v101_linked_periods_reference.py`; slow): median item SD ratios within 15% (anchors) and 10% (unique) of 1 (measured 1.08 / 1.01 and 0.99–1.06), means within 0.8 SD (0.54), coefficients within 0.5 SD (0.16) with SD ratios in (0.85, 1.3) (1.00–1.19); without the uncertainty of the reference's means the anchors' $b$ has a ratio below 0.85 (0.70). | 2026-12 |
| V102 | Consensus calibration, stage 2, experimental (`flexpyirt.experimental.consensus_calibration`; DESIGN §47.11–§47.20). No reference implementation exists. `tests/test_consensus.py` (the simulation is marked slow). (a) `combine_gaussian` against a NumPy loop (absent periods, per-item priors, $P=1,2,3$; $10^{-10}$), the reduction to $\sum\Lambda_m-(M-1)\Omega$, the fallback to the prior, and exactness on a conjugate linear–Gaussian model. (b) The per-draw links against `link(..., method="haebara")` on fits fixed at single draws, for the squared, pseudo-Huber and power losses ($10^{-8}$); exact recovery of known constants for the logistic and probit 2PL; the probit criterion against NumPy ($10^{-12}$); R-hat screening and mean–sigma purification on constructed draws. (c) Three simulated periods against one pooled multiple-group Gibbs fit (`studies/consensus_calibration.py`, not in CI): posterior means within 0.34 pooled SD (median 0.04–0.17), RMSE against the generating values equal to the pooled fit's; SDs of the unique items within 0.78–1.15 of the pooled ones, those of the anchors 15–25% too small (DESIGN §47.20). (d) 3 of 12 anchors drifting: the pseudo-Huber link's error in $A$ 0.05 against 0.17 for the squared loss, the unique items' slope RMSE 0.145 against 0.264 (3 replications); the nightly test is replication 1. (e) The error of the links' target (`target_uncertainty=True`, the default; DESIGN §47.21): item SDs within 0.90–1.12 of a joint posterior with free links computed directly in $(a,d)$, below 0.8 for the anchors' $d$ without it; against the pooled fit of (c) (study) median SD ratios 1.00 / 1.02 for the anchors ($a$ / $d$; 0.85 / 0.74 without it) and 1.01 / 1.00 for the unique items. (f) Multiple-group periods (DESIGN §47.22): two simulated periods of two groups (800 persons each, 12 anchors, 6 unique items per period) against one pooled Gibbs fit of the four groups: means within 0.34 pooled SD; median SD ratios ($a$ / $d$) 0.99 / 1.00 for the anchors (0.85 / 0.74 without the error of the links' target) and 0.99–1.02 for the unique items; mean link (1.19, 0.42) for the generating (1.2, 0.4). Slow. (g) Graded periods (DESIGN §47.23; `tests/test_consensus_graded.py`): the normal-ogive graded kernel against NumPy ($10^{-13}$); two-category items equal to the probit 2PL ($10^{-8}$); exact recovery with 2 to 4 categories; SDs within 0.88–1.14 of a joint posterior with free links (slow); against one pooled two-group fit (1,000 persons per period, slow) means within 0.24 SD and median SD ratios 0.99–1.01. (h) Rasch periods with shift-only links (DESIGN §47.24; `tests/test_consensus_rasch.py`): shifts against SciPy ($10^{-6}$); SDs within 5% of the exact joint posterior with free shifts; against one pooled three-group fit (800 persons per period, slow) means within 0.41 SD and median SD ratios 1.03 (anchors) and 1.00–1.02 (unique items), 0.70 for the anchors without the error of the links' target. (i) Links through an intermediate period (DESIGN §47.25; `tests/test_consensus_chain.py`): SDs within 6% of the exact joint posterior of a tree of five periods; a chain of three 2PL periods against one pooled fit (600 persons per period, slow): means within 0.69 SD, median SD ratios 1.00–1.09 (0.73–0.94 without the error of the targets). | none (no implementation of the method exists); NumPy, `link()` and a pooled `gibbs_logistic_2pl(..., group=)` | §47 |
| V103 | Observed-score equating of multidimensional forms (DESIGN §35.17, #206; no reference implementation is known). (a) One factor through the $(Q,D)$ code path: V51's equated scores (dichotomous and polytomous; new, old and synthetic population) within V51's tolerances ($10^{-11}$, $10^{-8}$), and V63's observed-score equated scores ($10^{-6}$) and SEs ($10^{-6}$ relative), direct and chain links. (b) Two correlated factors, 2PL and GRM items with cross-loadings, oblique $\mathbf A$ and a synthetic population ($w_1=0.3$): both summed-score distributions equal enumeration of every response pattern within $10^{-12}$ relative. (c) Forms that load on one of two independent factors, diagonal link: distributions within $10^{-12}$ relative and equated scores within $10^{-11}$ of `irt_equate()` on one-factor fits. (d) Two two-factor 2PL forms with stand-in covariance matrices: `equated_se` equals central differences of the whole pipeline (fits → oblique link or its inverse → equating) within $10^{-4}$ relative | V51's and V63's references; NumPy enumeration, the unidimensional computation and numerical derivatives (`tests/test_equating_multidim.py`) | #206 |
| V104 | EM from moments instead of expected counts for item models linear in $\boldsymbol\theta$ (DESIGN §4.2, #283). The two forms are the same function, so the reference is the expected-count path (`tests/test_moment_em.py`). At fixed perturbed parameters: moments against the contracted table, node counts and log-likelihood ($10^{-12}$ relative) and one M-step ($10^{-10}$) for 2PL + GPCM, Rasch + PCM, a mix with GRM, slope priors, one slope equal across items, an empirical histogram, a latent regression, two correlated factors on a product grid and on QMC nodes. Converged fits (`tol=1e-9`; EM on two factors, SQUAREM and Anderson on one; natural and unconstrained M-step scale): log-likelihood $10^{-12}$ relative, estimates $10^{-7}$, Oakes SEs $10^{-6}$ relative. The pattern-chunked E-step against the flat one ($10^{-12}$). The selection rule, and `fit()` repeating a run whose items end too steep with the table (then identical to the table fit). The existing mirt comparisons of one-group 2PL / Rasch / GPCM / PCM fits run on the moment path with unchanged tolerances | expected-count path; existing mirt references | §4.2 |
| V105 | Six factors on nodes shared by all patterns, `Quadrature.qmc(16_384)` (DESIGN §31 item 10, #283; `tests/test_qmc_six_factors.py`): the two cases of V78 at its tolerances. (a) Independent clusters against six unidimensional fits: estimates 2e-2 (measured 1.3e-2), SEs 2% (1.5%), log-likelihood 2.0 ($-0.60$). (b) The exploratory 2PL against mirt MH-RM: intercepts 0.050 (tolerance 0.077), communalities 0.037 (0.045), aligned oblimin loadings 0.049 (0.060) | `v78_mhrm` (V78c) | #283 |
| V106 | Independent priors on the mean and variance of a group's latent distribution (DESIGN §53; `tests/test_latent_prior.py`). No external reference implementation. (a) The IW density for $p=1$ against `scipy.stats.invwishart` ($10^{-12}$ relative), the mode of `from_mode` and the complete-data mode. (b) MAP of a two-group 2PL ($N=300+40$, items free; mean only, variance only, both) against the grid log posterior written in NumPy: log posterior $10^{-8}$, estimates $2\times10^{-4}$ from a direct maximization started elsewhere. (c) Oakes SEs equal the observed information ($10^{-6}$ relative) and a numerical Hessian of the NumPy log posterior ($10^{-3}$ relative). (d) Strong priors centered at the maximum-likelihood estimates leave them unchanged ($10^{-6}$). (e) SQUAREM, Anderson acceleration and the unconstrained scale reach the same mode ($10^{-6}$). (f) The end of a profile-likelihood interval, and the means of a two-factor model (slow). (g) Groups that share the mean or the variance (`tests/test_shared_latent.py`), with priors on the shared or on the other parameters: log posterior $10^{-8}$, estimates $5\times10^{-4}$ from a direct maximization, SEs $10^{-3}$ relative | none (independent NumPy / SciPy implementation) | §53 |
| V107 | Simultaneous Haebara linking with free common item parameters, squared and power losses (DESIGN §47.10; `link_multiple(method="joint_haebara")`, `tests/test_joint_linking.py`). Four 2PL forms, 24 items in two to four forms, three drifted; $p\in\{2,1,0.5\}$, $\varepsilon\in\{10^{-3},10^{-4}\}$, with and without weights: the criterion at sirt's solution to $10^{-12}$ relative, the constants to $10^{-8}$ and the item parameters to $10^{-7}$. Invariance of the links to the base form ($10^{-8}$); the Jacobian against central differences ($10^{-6}$). Through `link_multiple(item_weights=)` with sirt's scaled weights: the constants to $10^{-8}$ (`tests/test_item_weights.py`). | `sirt::linking.haebara(dist=, pow=, eps=)`, its solution polished with Newton steps on sirt's own gradient (`validation/r/v107_joint_haebara_reference.R`) | §47 |
| V108 | Figures of the diagnostics (DESIGN §21 items 7–12). (a) `latent_density()` (`tests/test_latent_density.py`): normal and mixture against `scipy.stats.norm` ($10^{-12}$); normal, Davidian and mixture, two groups, integrate to 1 with the mean and variance of `FitResult.latent` ($10^{-8}$, `scipy.integrate.quad`); $h f(\theta_q)$ of an empirical histogram equal to `latent_weights` ($10^{-12}$). The Davidian density on the grid of V19, divided by its sum, against mirt's prior weights at mirt's estimates ($10^{-12}$; `tests/test_mirt_m5_davidian.py`). (b) `expected_score_difference()`: closed forms (`tests/test_dif_effects.py`), $\sum_kk(P_{fjk}-P_{rjk})$ from mirt's `probtrace()` of the two-group case of V48 ($10^{-10}$; `tests/test_mirt_v48_plots.py`), and its signed and absolute means over `latent_density()` on the grid of V49 against mirt's `DRF()`, items and test ($10^{-12}$; `tests/test_mirt_m5_dif_screen.py`). (c) The figures: drawn data equal to the tables, default items and panels, errors (`tests/test_plotting.py`, `tests/test_plot_local_dependence.py` and the files above); no image comparison. | mirt `Prior` of V19 (`dentype = "Davidian-k"`), `probtrace()` of V48, `DRF()` of V49, SciPy | §21 |
| V109 | Log marginal likelihood of each respondent and the criteria of one fit (DESIGN §54; `tests/test_person_loglik.py`, `tests/test_mirt_v54_compare_fits.py`). (a) `FitResult.person_loglik()` against a quadrature written in NumPy from the result tables ($10^{-10}$ absolute per respondent): a 2PL with missing responses, two groups, an empirical histogram, a latent regression and a fit with sampling weights; its sum (weighted where weights apply) against `loglik` ($10^{-9}$), also for GRM items, two factors and a MAP fit; a row that is all missing gives 0. (b) For a 1-D 2PL with fixed parameters, the kernel on 5 to 129 equispaced points against the exact integrals on $[-6,6]$ (`scipy.integrate.quad`): the error decreases with every refinement and is below $10^{-8}$ from 65 points on. (c) The kernel on a grid passed as an argument equals the problem compiled on that grid ($10^{-13}$) and maps over parameter vectors with `jax.vmap`. (d) `loglik`, `aic`, `sabic`, `hq`, `bic` and `n_params` of each fit of V54, and the sum of `person_loglik()`, against mirt ($10^{-7}$ absolute) | NumPy / SciPy for (a)–(c); `anova(mod1, mod2, ...)` (the V54 references) for (d) | #400 |
| V110 | WAIC and PSIS-LOO of the experimental Gibbs samplers from the marginal likelihood (DESIGN §54.5, §54.7; `tests/test_experimental_gibbs_loglik.py`, `tests/test_experimental_criteria.py`). (a) `GibbsResult.person_loglik()` against a quadrature written in NumPy from the arrays of the result ($10^{-10}$ absolute per element): results built by hand for the logistic and probit 2PL and 3PL, the Rasch model and the probit graded model (items of 2 to 4 categories), with missing responses, 2 and 3 groups, two correlated or orthogonal factors and factors with groups, on the default grid, a Gauss–Hermite rule and another equispaced grid; and runs of each of the six samplers and of their options (groups, confirmatory factors, factors with groups, a hierarchical item prior, an exploratory model). (b) One draw equal to the MML estimates gives `FitResult.person_loglik()` ($10^{-9}$), also with two groups. (c) An exploratory model run with the same key and `rotation="none"`, `"oblimin"` and `"varimax"`: the matrices agree to $10^{-6}$ on 61 points per dimension (to about $10^{-4}$ on the default 31, the error of the product grid, which is not invariant to a rotation). (d) The default 1-D grid against 401 points on $[-9,9]$: $10^{-7}$; a 21-point Gauss–Hermite rule is off by more than $10^{-3}$ for steep items, 61 points by less than $10^{-5}$. (e) `waic()` against the formulas written out; `psis_loo()` against ArviZ's `loo` on the same array with the same relative efficiency (elpd, $p$, SE to $10^{-8}$, every $\hat k$ to $10^{-6}$, also with heavy tails; the efficiency is chosen so that the tail length $3\sqrt{S/r_\text{eff}}$ is an integer, because ArviZ 1.x rounds it down and this implementation, as R `loo`, up). (f) Rough check of #400 on a simulated logistic 2PL ($N=500$, 10 items, 4 chains × 300 draws): at the posterior mean the sum over persons is within 1 of the MML `loglik` and never above it, over the draws it is lower by $k/2$ on average (±3); lppd is within 3 of `loglik`; the elpd of WAIC and of PSIS-LOO agree within 1 and are within $0.4k$ of $-\mathrm{AIC}/2$; $p_\text{WAIC}$ and $p_\text{LOO}$ are within 40% of $k=20$; at least 95% of the persons have $\hat k<0.7$; `az.loo` on `to_inference_data(data)` agrees; a draw-wise restriction of every slope to 1 lowers both elpd by more than 5 | NumPy / SciPy for (a), (c), (d); BA-EM for (b), (f); ArviZ (`arviz-stats`) for (e), (f). No R reference: ArviZ is an independent implementation of the same estimators and already a development dependency | #400 |
| V111 | Marginal DIC, differences of elpd, model weights and the threshold of the Pareto $\hat k$ of the experimental Gibbs samplers (DESIGN §54.9.10; `tests/test_experimental_criteria.py`). (a) `pareto_k_threshold()` and `PsisLooResult.pareto_k_threshold` against $\min(1-1/\log_{10}S,0.7)$ and against `good_k` of ArviZ's `loo` ($10^{-12}$; 1,200 and 120 draws); `n_high_pareto_k` against a direct count. (b) `dic()` against $\bar D$, $p_V=2\operatorname{Var}_s(\ell_s)$, $p_D=\bar D-D(\bar{\boldsymbol\eta})$ and both DIC, $D(\bar{\boldsymbol\eta})+2p$, computed draw by draw in the test ($10^{-9}$); without the plug-in vector both DIC are `None`, and `dic_v` differs from $\bar D+p_V$ (the form of R2jags) by $p_V-p_D$; a negative $p_D$ is returned as it is with a `FlexpyirtWarning` at the caller's line. (c) `GibbsResult.person_loglik_at_mean()` against a quadrature written in NumPy at the means of the draws ($10^{-10}$; logistic 2PL, and Rasch with the latent SD averaged on the SD scale); an exploratory result is refused. (d) `compare_elpd()` against ArviZ's `compare` on three models with 150 persons and 4 × 300 draws: `elpd`, `elpd_se`, `p`, the differences of elpd and their standard errors to $10^{-8}$ (the standard error after the factor $\sqrt{N/(N-1)}$: ArviZ 1.x divides the variance of the differences by $N$, this package, as R `loo`, by $N-1$); the stacking weights to $10^{-4}$ (measured $3\times10^{-6}$; both are numerical maximizations) with a log score at least ArviZ's; the Karush–Kuhn–Tucker conditions of stacking on four models ($10^{-5}$), one of them with weight 0; the differences of `WaicResult` against the formulas ($10^{-10}$; ArviZ 1.x has no WAIC). (e) Pseudo-BMA+: with the 1,000 Dirichlet vectors that ArviZ draws (`scipy.stats.dirichlet`, seed 124) the weights equal ArviZ's to $10^{-10}$; with the package's own draws (`seed=3`) they are within 4 Monte Carlo standard errors of the difference of two means of 1,000 replications (measured difference 0.011, standard errors below 0.03); the same seed reproduces the weights. (f) On the simulated logistic 2PL of V110 (f) ($k=20$; slow tier): $p_D$ and $p_V$ within 20% of $k$ (measured 19.37 and 18.88), `dic_d` and `dic_v` within $0.25k$ of the AIC of the MML fit (6057.45 and 6056.47 against 6058.57), and a draw-wise restriction of every slope to 1 raises both DIC by more than 10 and is ranked second by `compare_elpd` (difference below $-5$ and beyond 2 standard errors, both kinds of weight below one half). (g) The marginal DIC against the R package bleval on the same draws (accepted as a reference on 2026-12-30; `validation/r/v111_bleval_dic_reference.R`, `tests/reference/bleval/v111_dic.json`): a logistic 2PL (slope and intercept) and a Rasch model with a free latent SD, 200 persons and 10 items each, fitted in Stan; 4 × 25 thinned draws of the structural parameters are given to both packages (in Python as a `GibbsResult` built by hand), so no sampler of this package is involved. bleval's `log_marglik()` integrates with an adaptive Gauss–Hermite rule (run with 9, 41 and 81 nodes) and takes the plug-in point as the means of the columns; `calc_IC()` gives $p_D$ (`p_dic_version = 1`) or $p_V$ (2) and $\mathrm{DIC}=D(\bar{\boldsymbol\eta})+2p$. (i) `dic()` on bleval's matrix and plug-in vector: $p_D$, `dic_d`, $D(\bar{\boldsymbol\eta})$, $p_V$ and `dic_v` to $10^{-9}$; with $p_V$ bleval's DIC is $D(\bar{\boldsymbol\eta})+2p_V$, which is `dic_v` since 2026-12-31 (before, `dic_v` was $\bar D+p_V$, smaller by $p_V-p_D$: 6.20 and 0.75; the test checks that this form is off by that amount). (ii) `person_loglik()` and `person_loglik_at_mean()` on Stan's draws against bleval's 81 nodes, per person and draw: $10^{-10}$ on 401 equispaced points on $[-10,10]$ (measured $8\times10^{-12}$; bleval's 41 nodes differ from its 81 by $2.6\times10^{-8}$, its 9 by $1.1\times10^{-3}$); on the default grid $10^{-7}$ for the 2PL (measured $5.5\times10^{-8}$) and $5\times10^{-4}$ for the Rasch model (measured $1.6\times10^{-4}$: the grid is not scaled by the latent SD, whose draws reach 1.39, and 121 points on $[-6,6]$ do not reduce the error). (iii) End to end, `dic()` on this package's matrix against `calc_IC`, within the bounds that follow from the measured differences $e_s$ of the sums of the draws and $\hat e$ of the plug-in sum ($2(e_s+\hat e)$ for $p_D$, $4e_s+2\hat e$ for `dic_d`, $2(2\,\mathrm{sd}(\ell_s)e+e^2)$ for $p_V$, $2\hat e$ plus twice the bound of $p_V$ for `dic_v`); measured for $p_D$, `dic_d`, $p_V$, `dic_v`: at most $7\times10^{-12}$ on the 401 points, and on the default grid $5\times10^{-8}$, $2\times10^{-7}$, $2\times10^{-7}$, $4\times10^{-7}$ (2PL) and $2\times10^{-5}$, $3\times10^{-5}$, $2\times10^{-5}$, $4\times10^{-5}$ (Rasch); bleval's $p_D$ with 9 nodes within its own distance from 81 nodes. Not covered by (g): the probit link, the 3PL, the graded model, groups, several factors, missing responses | Formulas computed directly and NumPy / SciPy for (b), (c); ArviZ (`arviz-stats` 1.x; the comparison with `compare` is skipped under ArviZ 0.x) for (a), (d), (e); BA-EM for (f); R bleval 0.0.0.9000 (GitHub only, commit `665df8d`) `log_marglik()` and `calc_IC()` on draws from rstan 2.39.1 (Stan 2.39.0), R 4.6.2, for (g) | #400 |

## mirt settings and known differences (found in M1)
- **MH-RM standard errors (V74, found 2026-12-02)**: on the V74c confirmatory GRM, the SEs of
  mirt's `method = "MHRM", SE.type = "MHRM"` range from 0.85 to 1.69 times mirt's own EM Oakes SEs
  over three seeds (median 1.03), while flexpyirt's Louis SEs at its MH-RM estimates are within 4%.
  mirt runs the Robbins–Monro recursion of the information at the fixed estimate with the gain
  $(0.1/t)^{0.75}$, which weights the first few hundred draws heavily and stops after at least 400
  cycles; flexpyirt averages 1000 cycles uniformly and sums per-person covariances (DESIGN
  §42.4). V74 therefore checks flexpyirt's SEs against Oakes SEs, not against mirt's MH-RM SEs. Tracked in #368.
- **Exploratory models (V75, found 2026-12-01)**: (1) `mirt(data, D)` anchors its echelon identification on the *last* items (item $J$ has $a_{Jm}=0$ for $m\ge2$, item $J-1$ has $a_{J-1,m}=0$ for $m\ge3$, ...; checked with `mod2values()`), so flexpyirt's `with_exploratory_factors()` uses the same default. (2) `fscores(fit, rotate = "none", response.pattern = )` stops with "attempt to select less than one element in get1index" on mirt 1.48.5 (`2b342bb`; fixed in `ced91ea`); `fscores(fit, rotate = "none", full.scores = FALSE)` works and gives the unrotated EAPs. (3) `summary(rotate = )` calls GPArotation at its defaults (`normalize = FALSE`, `eps = 1e-5`), also for varimax (`GPArotation::Varimax`), while mirt's `promax` runs `stats::varimax` (Kaiser-normalized) first; each rotated column is reflected so that its largest absolute loading is positive. (4) Exploratory EM is slow along the nearly flat rotation directions: the three-factor case of V75 needs 2,345 SQUAREM cycles (`accelerate = "squarem"`) to reach `TOL = 1e-8`, the GRM case 8,209 (flexpyirt's tests use `BAEM(squarem=True, max_iter=50_000)`). (5) For GPCM items with $K>2$ categories, `summary()` multiplies the slopes by $\sqrt{(K-1)\,1.702}$ before standardizing (`Lambdas()`; flexpyirt does the same) and reflects each such row by the sign of its first slope (flexpyirt does not: display only); Up to mirt 1.48.6, `coef(fit, rotate = )` returned rotated GPCM slopes still multiplied by that factor and sign, which are not the model's slopes (flexpyirt's `rotate()` keeps the likelihood), and `fscores()` of an exploratory GPCM model, even with `rotate = "none"`, scored the model rebuilt from those loadings, not the fitted one: flexpyirt's EAPs on that rebuilt model reproduced mirt's within $8\times10^{-4}$, while those of the fitted model differed by up to 1.7 (2026-12-02). Reported upstream and fixed in philchalmers/mirt `ced91ea` (mirt 1.48.7): `rotateLambdas()` divides the factor and the sign out again, so V75 compares the rotated slopes and the GPCM EAPs directly. (6) `fscores()` scores three-factor models on 31 points per dimension by default, not on the 15 of the fit; V75 scores flexpyirt on the same 31 points. (7) mirt's promax runs `stats::varimax` with `eps = 1e-5`, which limits its accuracy to about $10^{-3}$ in the loadings (V76a, with a tight varimax, agrees within $10^{-6}$).
- **Exploratory 3PL / 4PL / nominal (V88, found 2026-12-02)**: (1) Without priors, mirt's exploratory 4PL ($J=12$, $N=20000$, `accelerate = "squarem"`, `TOL = 1e-8`) ran over two CPU hours without converging; with Beta priors on $g$ and $u$ (set as `expbeta` in `pars`) it stops after 55 cycles at a log posterior 0.018 below flexpyirt's maximum (evaluated at mirt's estimates, which reproduce mirt's log-likelihood), cannot invert the information (no SEs), and with `optimizer = "NR"`, `accelerate = "none"` warns that the log-likelihood may still be increasing. V88 therefore compares the 4PL on the log posterior and rotation-invariant quantities. (2) When mirt has no SEs, `coef(printSE = TRUE)` reports `g` and `u` on the natural scale instead of `logit(g)` / `logit(u)`. (3) `Lambdas()` rescales nominal items by `nominal_rescale_d` = $\max_k\mathrm{ak}_k/(K-1)$ as well as $\sqrt{(K-1)\,1.702}$ and the sign of $a_1$; Up to mirt 1.48.6 `coef(rotate = )` and `fscores()` then used the rebuilt slopes, as for GPCM (item (5) above; fixed by the same commit `ced91ea`), so V88 compares only `summary()` loadings for nominal items (its reference is still from 1.48.5).
- **`lagrange()` (V66, found 2026-11-30)**: (1) the information matrix is computed by `mirt(dat, model, sv = sv2, ...)` without the item type or the constraints, so for a Rasch fit it is the information of a 2PL with a fixed latent variance ($[\mathbf I^{-1}]_{11}$ 0.0289 instead of 0.0366 on LSAT7); (2) only the released parameters' gradient enters, $g_r^\top[\mathbf I^{-1}]_{rr}g_r$, which misses the nonzero score of the parameter that stays shared when an equality across groups is split; (3) `const` is set to `"none"` on `sv`, a copy that is not used. V66 compares with the statistic rebuilt from mirt's pieces (DESIGN §38.7). (1) is fixed in 1.49; (2) remains and is tracked in #367.
- **Latent-regression standard errors (V62, found 2026-11-30; also V85 with two factors)**: for `mirt(..., covdata =, formula =)`, mirt's `SE.type = "Oakes"` and `"complete"` understate the SEs of the coefficients and the items (2PL case: $\beta$ SEs 0.0262 / 0.0378 against 0.0371 / 0.0681 from the inverse Hessian of mirt's own log-likelihood), and up to mirt 1.48.5 `"Richardson"` / `"forward"` differed by up to 4% (0.0357 / 0.0677; 17% for the Rasch case). The log-likelihood itself agrees with flexpyirt to $4\times10^{-12}$ at perturbed parameters, so the difference is in mirt's SE computation. V62 checks the SEs through the log-likelihood instead (DESIGN §34.9). Since philchalmers/mirt `6aa02d9` (1.48.6) the Richardson SEs of the coefficients equal flexpyirt's ($3.4\times10^{-8}$ relative) and V62 compares them; since 1.49 the Oakes SEs do too when the residual variance is fixed.
- **Latent-regression S-X2 and EAPsum (V87, found 2026-12-02)**: for `mirt(..., covdata =, formula =)`, `itemfit()` S_X2 and `fscores(method = "EAPsum")` pass only the group parameters (the residual $N(0,1)$) to `mirt:::EAPsum()`, so they ignore the covariates: every respondent with the same summed score gets the same EAPsum, and the S-X2 expectations are those of $N(0,1)$, not of the fitted population. flexpyirt uses each person's prior (DESIGN §34.14), and V87 compares it with an R recomputation. `marginal_rxx()` likewise uses $N(0,1)$; flexpyirt's `reliability()` refuses latent-regression fits. Tracked in #369.
- **`PLCI.mirt()` on 3PL items (V65, found 2026-11-30)**: with `search_bound = TRUE` it stops with "got.LL$vals: $ operator is invalid for atomic vectors" on the guessing parameter, and with `FALSE` it returns [0, 1], not converged. On the slope of an item whose guessing parameter is at its bound it stops early (deviance 0.59 instead of 3.84 at its end point; since 1.49 also on the lower end of that item's intercept), and it can fail to converge on a flat profile (returns `inf2val = 30`). flexpyirt checks its 3PL end points through the likelihood instead (DESIGN §37.7). Tracked in #360.
- **M-step optimizer**: references are generated with `optimizer = "NR"`. mirt's default M-step
  optimizers (`nlminb` for Rasch, BFGS for 2PL) shrink their iteration cap as the log-likelihood
  change gets small; the M-step then barely moves and the `TOL` test passes before EM has converged
  (the LSAT7 Rasch variance was off by about 2e-5, regardless of `TOL`).
- **Latent M-step**: mirt updates the variance (and mean) with closed-form moments. That does not
  maximize the discretized marginal likelihood (the log-likelihood mirt itself reports), so the
  Rasch variance differs slightly from flexpyirt's exact M-step (DESIGN §4.4): a variance difference
  of 7.9e-5 in a simulation with N=2000, where flexpyirt's log-likelihood is 5.6e-7 higher. A
  closed-form update reproduces mirt's value to 1e-10. This is within tolerance (1e-4), so the
  comparison is run as usual, plus a check that "flexpyirt's log-likelihood ≥ mirt's".
- **How latent-distribution parameters are compared (Decision)**: flexpyirt has only the exact
  M-step (DESIGN §4.4). The difference from mirt comes from the grid cut-off, so where the cut-off is
  not negligible (e.g. V4's focal group: a mean away from 0 or a variance above 2), **both mirt and
  flexpyirt use a wider grid (e.g. `theta_lim = c(-8, 8)` with proportionally more points)** so the
  cut-off difference is well below tolerance. The default grid (61 points on $[-6,6]$) is used only
  where the cut-off difference is below 1e-5. In every case, check that "flexpyirt's
  log-likelihood ≥ mirt's".
- **Passing `theta_lim` (found in M2)**: for `mirt()` / `multipleGroup()` it goes inside
  `technical = list(theta_lim = ...)`. As a top-level argument it is silently ignored and the default
  $[-6,6]$ is used (`fscores()` does take it at the top level). The reference JSON records the grid
  actually used in `meta.grid_check`.
- **Comparing log-likelihoods**: the log-likelihood mirt reports comes from the last iteration's
  E-step and need not equal the value at the final estimates. The "flexpyirt ≥ mirt" check compares
  with the log-likelihood flexpyirt evaluates with every parameter fixed at mirt's estimates (from
  M2 on).
- **M2 results**: V3 (GRM), V4 (two groups, 5 anchor items, focal group free, 81 points on
  $[-8,8]$), V5 (FIPC, same grid) and V9 (15% MCAR) all agree with mirt to ~1e-8 in parameters,
  log-likelihood and SEs. This also confirms that with the same grid on both sides, the difference
  between the exact M-step and mirt's closed-form update (from the cut-off) is negligible.
  Tests: `tests/test_mirt_m2.py`. Reference generator: `validation/r/m2_reference.R`.
- **3PL / 4PL asymptote scale and SE conversion (V11, found in M3)**: mirt optimizes $g$ and $u$
  on the logit scale, and `coef(m, printSE = TRUE)` reports `logit(g)` / `logit(u)` with
  logit-scale SEs (even with `rawug`). flexpyirt works on the natural scale (DESIGN §15.2), so
  `validation/r/m3_reference.R` converts mirt's estimates with `plogis()` and its SEs with the
  delta method, $SE_g = g(1-g)\,SE_{\mathrm{logit}(g)}$ (and likewise for $u$), while keeping the
  raw logit-scale values under `raw_logit`. At an interior ML solution the observed information
  transforms identically with the Jacobian.
- **Empirical histogram (V6, M3)**: mirt's `dentype = "EH"` re-estimates the histogram every
  cycle without standardizing it, so with all items free the scale is unidentified and EM drifts
  (a free 2PL calibration did not converge in 50,000 cycles and its histogram variance drifted to
  1.5). flexpyirt standardizes the reference group instead (DESIGN §15.34), which mirt does not
  offer, so V6 uses FIPC, where fixed items set the scale and neither program standardizes:
  V6a ($J=20$, items 1–10 fixed, $N=3000$, standardized $\chi^2_4$ trait) and V6b (two groups of
  3000, the same bank fixed in both, items 11–20 equal across groups, focal trait
  $0.5-1.2\,\chi^2_4$), 61 points on $[-6,6]$. On a fine grid the EH likelihood is nearly flat in
  many histogram directions and its maximum is spiky, so EM creeps (mirt needed 69,683 and 62,632
  cycles at `TOL = 1e-9`), and mirt's stopping rule ignored the histogram up to 1.48.5 (since 1.49 it
  must settle too, and V6 uses `TOL = 5e-7`). Final weights are
  therefore not compared node by node. At mirt's solution: our log-likelihood equals mirt's to
  1.5e-15; one flexpyirt EM step moves items by 1e-9 (mirt's `TOL`) and the histogram by
  4e-7 (mirt reports it one E-step behind); Hessian and Oakes SEs (histogram held fixed) match
  mirt's Richardson SEs to 1.1e-7. A full flexpyirt fit (SQUAREM, `tol = 1e-6`) converges in
  7,162 / 2,837 iterations, ends above mirt's log-likelihood (by 1.6e-3 / 7.3e-4), with items
  within 5e-5 of mirt's. mirt 1.46.1's Oakes SEs for EH are 0.1–1.3% below its own Richardson
  SEs (cause not confirmed), and its Richardson SEs fail for the two-group EH model, so V6b checks
  Oakes == Hessian (4e-16). Tests: `tests/test_mirt_v6_eh.py`. Reference generator:
  `validation/r/m3_eh_reference.R`.
- **V11 simulation design and mirt `NR` starting-value trap (M3)**: unregularized ML for 3PL/4PL
  easily produces finite-sample boundary solutions ($g\to 0$ or $u\to 1$, with a singular
  information matrix) when items are too easy/hard or slopes are too low for the asymptote tails to
  be observed in $N(0,1)$. In addition, on 4PL data, mirt's default starting slope (`a = 0.851`)
  causes `optimizer = "NR"` on the logit scale to overshoot `logit(g) ≈ -15` on early iterations
  and stay trapped at a strictly lower log-likelihood (because the logit-scale gradient
  $g(1-g)\,\partial Q/\partial g$ vanishes near 0). To validate an interior, converged global ML
  solution without loosening tolerances, V11a uses $J=15, N=5000$ with
  $a\sim\mathrm{lognormal}(0.4,0.2)$, $d\sim U(-1.5,0.5)$, $g\sim U(0.12,0.25)$; V11b uses
  $J=12, N=20000$ (at most $2^{12}=4096$ patterns) with $a\sim\mathrm{lognormal}(0.6,0.15)$,
  $d\sim U(-0.5,0.5)$, $g\sim U(0.10,0.22)$, $u\sim U(0.78,0.90)$, starting mirt at $a=2.0$ while
  flexpyirt runs from its own default starting values. Both cases converge cleanly with no
  `HeywoodWarning`: parameters agree to ~1e-8 (3PL: 5.4e-9, 4PL: 7.2e-8), log-likelihood to
  ~1e-15, Oakes SEs to ~1e-7 (3PL: 1.1e-8, 4PL: 1.9e-7), Hessian vs mirt Richardson SEs to
  ~6e-4 (3PL: 6.8e-5, 4PL: 5.6e-4, reflecting Richardson's finite-difference error while flexpyirt's
  Oakes and Hessian agree to ~1e-11), and EAP to ~1e-15.
  Tests: `tests/test_mirt_m3.py`. Reference generator: `validation/r/m3_reference.R`.
- **GPCM and PCM parameterization mapping and results (V8, M3)**: mirt's `itemtype = "gpcm"` (and
  `itemtype = "Rasch"` on polytomous data, which is the PCM with `a1 = 1` fixed and `COV_11` free)
  reports columns `a1`, `ak0..ak{K-1}` (fixed at `0..K-1`), `d0` (fixed at `0`), and `d1..d{K-1}`
  (free). `validation/r/m3_gpcm_reference.R` verifies those fixed constants and maps `a1` → `a` and
  `d1..d{K-1}` → `d1..d{K-1}`, omitting `ak*` and `d0`. Three cases are checked: V8a (`Science`
  recoded `0..3`, GPCM, 61 points on $[-6,6]$), V8b (simulated GPCM, $J=10, K=4, N=3000$, including
  an item with reversed step order, 61 points on $[-6,6]$), and V8c (simulated PCM with generating
  latent variance $1.5$, mirt `itemtype = "Rasch"`, 81 points on $[-8,8]$ so grid truncation is
  negligible as in V4/V5). All three agree with mirt well inside tolerance: item parameters to
  ~1.4e-8 (latent variance in V8c to 6.1e-10), log-likelihood to ~3.7e-15, Oakes SEs to ~1.3e-8,
  Hessian vs mirt Richardson SEs to ~1.1e-6 (flexpyirt Oakes vs Hessian to ~1.1e-11), and EAP to
  ~8.0e-15.
  Tests: `tests/test_mirt_m3_gpcm.py`. Reference generator: `validation/r/m3_gpcm_reference.R`.
- **SQUAREM agreement (M3)**: every mirt agreement suite (`tests/test_mirt_m1.py`,
  `tests/test_mirt_m2.py`, `tests/test_mirt_m3.py`, `tests/test_mirt_m3_gpcm.py`,
  `tests/test_mirt_m3_priors.py`) is parametrized over `BAEM(squarem=False)` and
  `BAEM(squarem=True)` against the same unaccelerated references. All 16 cases converge to the same
  fixed point within the documented tolerances (max item difference $\le 2.8\times 10^{-8}$ across
  2PL/GRM/GPCM/PCM/3PL/4PL/FIPC/2-group/missing/MAP, and $7.9\times 10^{-5}$ on V2's simulated
  Rasch latent variance from the exact vs. closed-form grid cut-off, matching plain EM) with
  monotone log-likelihoods (log posteriors under MAP) and 1.3×–5.0× fewer EM map evaluations (e.g.
  `v2_lsat7_rasch`: 121 → 24, `v4_twogroup_2pl`: 302 → 113, `v8_science_gpcm`: 251 → 96,
  `v11_4pl`: 531 → 272, `v7_2pl_map`: 80 → 35, `v7_3pl_map`: 64 → 37). Unit, Hypothesis
  monotonicity, safeguard, and reduction tests: `tests/test_m3_squarem.py`.
- **Priors and MAP verification against R mirt 1.46 (V7, M3)**: inspecting `mirt:::LL.Priors`,
  `mirt:::DerivativePriors`, `mirt:::BL.LL`, and running numerical stationarity/Hessian checks in R
  established both the exact objective and three implementation defects in mirt 1.46:
  1. **Objective (`mirt:::LL.Priors`) — matches DESIGN §4.7 exactly**: `norm(mu, sd)` evaluates
     `dnorm(x, mu, sd, log = TRUE)`, `lnorm(mu, sd)` evaluates `dlnorm(x, mu, sd, log = TRUE)`, and
     `expbeta(a, b)` evaluates `dbeta(plogis(logit_g), a, b, log = TRUE)` on the **natural scale
     with no logit Jacobian**. Fixing all parameters at an exact MAP estimate in mirt confirms
     `mirt@Fit$logLik` and `mirt@Fit$logPrior` agree with flexpyirt to $\le 10^{-14}$.
  2. **`expbeta` derivative bug in mirt 1.46**: `mirt:::DerivativePriors` (and C++ `computeDPars`)
     evaluates natural-scale Beta derivatives $(a-1)/g - (b-1)/(1-g)$ and
     $-(a-1)/g^2 - (b-1)/(1-g)^2$ and adds them directly to the **logit-scale** gradient and
     Hessian without the chain-rule factor $g(1-g)$. Consequently, `optimizer = "NR"` fails to
     converge with `expbeta`, gradient-based optimizers (`BFGS`, `L-BFGS-B`, `nlminb`) stop at a
     non-stationary point with strictly lower `logLik + logPrior` (deficit `4.89` and `max |Δg| = 0.095`
     in V7c), and mirt's `SE.type = "Oakes"` underestimates `g_se` by ~10×.
  3. **`lnorm` Hessian sign bug in mirt 1.46**: the `lnorm` gradient is exact (so `NR` finds the
     exact MAP estimate to ~1e-8), but `DerivativePriors` / `computeDPars` has a minus sign on the
     third term of the second derivative (`-(log(a)-mu)/(a^2*s^2)` instead of `+(log(a)-mu)/(a^2*s^2)`),
     making mirt's `Oakes` SEs differ from the true posterior Hessian SEs by ~5% (confirmed to
     `8.3e-10` against the sign-flipped formula). For `norm` priors, both gradient and Hessian in
     mirt are exact and `Oakes` SEs agree with the true posterior Hessian SEs to `9.6e-10`.
  4. **`SE.type = "Richardson"` omits priors**: `mirt:::BL.LL` computes only the marginal
     log-likelihood without calling `LL.Priors`, so mirt's Richardson SEs equal the
     **likelihood-only** information $-\nabla^2\ell(\hat\eta_{\text{MAP}})$ (confirmed to ~1e-8).

  Points 2–4 are fixed in mirt 1.49, and V7a and V7b compare flexpyirt's SEs with mirt's Oakes and
  Richardson SEs.

  Three V7 cases ($J=15, N=1000$, 61 points on $[-6,6]$) are validated in
  `tests/test_mirt_m3_priors.py` (generated by `validation/r/m3_priors_reference.R`):
  - **V7a (`v7_2pl_map`)**: 2PL with $a\sim\mathrm{NormalPrior}(1.2, 0.5)$, $d\sim\mathrm{NormalPrior}(0, 2)$,
    compared directly against mirt (`NR`, `SE.type = "Oakes"`): `loglik` rel `3.0e-13`,
    `log_posterior` rel `5.1e-15`, parameters `8.0e-9`, Oakes SE vs mirt Oakes `3.4e-9`, Oakes vs
    Hessian `1.2e-12`, EAP `6.4e-15` (and mirt Richardson matches flexpyirt's likelihood-only
    Hessian at $\hat\eta_{\text{MAP}}$).
  - **V7b (`v7_2pl_lnorm_map`)**: 2PL with $a\sim\mathrm{LogNormalPrior}(0.2, 0.3)$, $d\sim\mathrm{NormalPrior}(0, 2)$,
    compared directly against mirt (`NR`) for `loglik` (`4.0e-13`), `log_posterior` (`1.4e-14`),
    parameters (`2.6e-9`), and EAP (`7.1e-15`), and against the exact R posterior Hessian for Oakes
    and Hessian SEs (`1.8e-9`; Oakes vs Hessian `2.3e-12`).
  - **V7c (`v7_3pl_map`)**: 3PL with $a\sim\mathrm{LogNormalPrior}(0.2, 0.3)$, $d\sim\mathrm{NormalPrior}(0, 2)$,
    $g\sim\mathrm{Beta}(5, 17)$ (`expbeta` in mirt), maximizing mirt's exact `logLik + logPrior`
    objective in R (`max |grad| = 5.1e-13`, cross-checked against `mirt(..., pars = sv_fixed)` to
    `8.9e-15` with EAP from mirt `fscores`): `loglik` rel `2.5e-13`, `log_posterior` rel `8.1e-16`,
    parameters `2.9e-9`, Oakes and Hessian SEs `5.7e-9` (Oakes vs Hessian `5.7e-12`), EAP `6.0e-15`.
  Unit tests (scipy `log_pdf`, autodiff guards, fixed ignores prior, shared `free_id` counted once,
  edited table priors, AIC/BIC warning): `tests/test_m3_priors.py`.
- **Display IRT parameterization and delta-method SEs (V12, M4)**: `coef(m, IRTpars = TRUE, printSE = TRUE)`
  in mirt 1.46.1 transforms slope–intercept parameters to $b = -d/a$ (2PL/Rasch), $b_k = -d_k/a$
  (GRM / `graded`), and step difficulties $b_k = -(d_k - d_{k-1})/a$ with $d_0 = 0$ (GPCM / PCM),
  matching flexpyirt's `FitResult.items` definitions identically. However, inspecting
  `mirt:::mirt2traditional` for `cls == "gpcm"` uncovered an off-by-one indexing bug in mirt 1.46.1
  affecting **only `b1_se` of GPCM**:
  - `delta_index[[nfact + 1L]]` is overwritten with `c(which.a, ncat + nfact + 2L)` (indices of
    `a1` and `d1` in `opar`, which includes `d0`), while inside `fns` the returned vector `ret`
    omits `d0` so `b1` sits at position `ncat + nfact + 1L` and `b2` at `ncat + nfact + 2L`.
  - Consequently `ret[index[2]]` selects `b2 = -(d2 - d1)/a` instead of `b1 = -d1/a` and
    differentiates it with respect to `(a, d1)` only (holding `d2` fixed), giving gradient
    $((d_2 - d_1)/a^2,\, 1/a)$ instead of $(d_1/a^2,\, -1/a)$ (confirmed in R to `< 1e-9` against
    mirt's raw `b1_se`, which is off by up to 268% on `Science`).
  - Point estimates `b1..b{K-1}` and delta-method SEs `b2_se..b{K-1}_se` in mirt's `gpcm` output
    are exact (verified against `vcov(m)` to `< 1e-9`). For PCM (`a = 1` fixed), the `a` component
    is zero and $|\partial b_2/\partial d_1| = 1 = |\partial b_1/\partial d_1|$, so the bug cancels
    and mirt's `b1_se..b3_se` are all exact.

  Six cases are validated in `tests/test_mirt_m4_irtpars.py` (with both plain EM and SQUAREM;
  reference generator `validation/r/m4_irtpars_reference.R` → `tests/reference/v12_irtpars.json`,
  `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`, `SE.type = "Oakes"`):
  - **V12a (`lsat7_2pl`, 2PL, 61 pts $[-6,6]$)**: `loglik` rel `3.4e-16`, `max |Δb| = 1.4e-8`,
    `b_se` rel `1.5e-8`.
  - **V12b (`lsat7_rasch`, Rasch, 61 pts $[-6,6]$)**: `loglik` rel `3.1e-15`, `max |Δb| = 1.1e-7`,
    `b_se` (`= d_se`) rel `6.9e-8`.
  - **V12c (`science_grm`, GRM 0..3, 61 pts $[-6,6]$)**: `loglik` rel `3.7e-15`,
    `max |Δbk| = 2.7e-8`, `bk_se` rel `1.1e-8`.
  - **V12d (`science_gpcm`, GPCM 0..3, 61 pts $[-6,6]$)**: `loglik` rel `3.1e-15`,
    `max |Δbk| = 1.5e-9`, `b2_se` / `b3_se` vs mirt `IRTpars` rel `9.7e-10`, `b1_se` vs exact delta
    method from `vcov(m)` in R rel `9.3e-10`.
  - **V12e (`science_pcm`, PCM 0..3, 81 pts $[-8,8]$)**: `loglik` rel `8.4e-16`,
    `max |Δbk| = 2.3e-9`, `bk_se` (all three directly vs mirt `IRTpars`) rel `3.4e-10`.
  - **V12f (`mg_2pl`, 2-group 2PL, 4 anchors, focal free, 81 pts $[-8,8]$)**: `loglik` rel
    `1.1e-15`, `max |Δb| = 7.3e-9`, `b_se` rel `1.5e-8`.
  Unit tests (analytic checks, fixed parameters, `se=None`, non-PD `vcov`, partial equality,
  mixed models, `summary()`, `_repr_html_()`): `tests/test_m4_result.py`.
- **Comparing EAP**: so that differences in the estimates do not propagate into EAP, every
  parameter is fixed at mirt's estimates (`free=False` in the ParameterTable) and only the scoring
  is compared. Tolerance 1e-5.
- **Ability scoring: MAP, ML, WLE (V13, M4)**: inspected `mirt:::fscores.internal`, `mirt:::MAP`,
  `mirt:::ML`, `mirt:::WLE`, `mirt:::MAP.mirt`, and `mirt:::WLE.mirt` in mirt 1.46.1:
  - **Bounds**: `theta_lim` sets the EAP quadrature grid (and the EAP starting values for
    MAP/ML/WLE); MAP, ML, and WLE optimize over `[-max_theta, max_theta]` with default
    `max_theta = 20`.
  - **Objectives and SEs (default `expected.info = FALSE`)**: MAP maximizes
    $\log L(\theta\mid y) + \log\phi(\theta;\mu_g,\sigma_g^2)$ with the continuous normal latent
    prior, ML maximizes $\log L(\theta\mid y)$, and WLE maximizes
    $\log L(\theta\mid y) + \tfrac{1}{2}\log I(\theta)$ (where $I(\theta)$ is the observed-item
    Fisher test information, matching Warm's equation $\partial\log L/\partial\theta + I'(\theta)/(2I(\theta)) = 0$
    and Firth's Jeffreys prior). For all three, mirt's default SE is the inverse square root of the
    `nlm()` Hessian of the negative objective at the optimum (observed curvature; passing
    `expected.info = TRUE` without `response.pattern` switches to $I(\hat\theta)^{-1/2}$, which
    differs on short tests and extreme patterns; note mirt 1.46.1 does not forward `expected.info`
    through `response.pattern`).
  - **Extreme patterns and mirt 1.46.1 quirks**: for ML, all-lowest / all-highest observed
    categories return `-Inf` / `+Inf` with SE `NA`, and all-missing returns `NA` / `NA`. Two
    edge-case behaviours were seen in mirt 1.46.1: (a) on diverging 3PL low-score tails where
    $\log L(\theta)$ has its supremum at $-\infty$, when `nlm`'s finite-difference Hessian turns
    $\le 0$ (`SE = NA`), `mirt:::ML` skips its `SEest > 30` check and returns a finite
    `F1 ≈ -17` with `SE = NA` instead of `-Inf` (31 of 3,790 patterns in `v11_3pl`; confirmed in
    `mirt:::ML`, whose NaN-SE branch skips the `SEest > 30` → `±Inf` conversion); (b) with missing
    data, some all-extreme patterns that are missing the last item run into `max_theta = 20`
    (`F1 ≈ 20`, `SE = NA`) instead of `±Inf` (observed; the cause was attributed to how
    `fscores.internal` counts missing values, but the code could not be located in mirt's R source,
    so treat the explanation as unconfirmed). Neither case is used in the V13 comparisons. flexpyirt
    detects all of these cleanly and returns `±inf` with SE `NaN`. Separately, on bimodal 3PL
    patterns where a strictly concave interior local mode $\hat\theta$ (with $\mathrm{SE} \le 30$)
    has strictly smaller log-likelihood than the lower-asymptote plateau
    $\lim_{\theta\to-\infty}\log L(\theta)$, `mirt:::ML`'s local `nlm()` search starting from EAP
    stops at the interior local mode and returns finite `(F1, SE_F1)`, whereas flexpyirt compares
    $f(\hat\theta)$ against $f(\pm 20)$ and intentionally returns the true global supremum
    `(-inf, NaN)` (the actual maximum likelihood). Across all 3,790 unique patterns of `v11_3pl`,
    this occurs on **25 patterns** (none appeared in the seeded V13d subsample; pattern index 1285
    is verified directly in `tests/test_mirt_m4_scoring.py`). For all-missing rows, mirt strips
    them to `NA` for all methods, whereas flexpyirt's Bayesian methods (EAP, MAP, PV) return the
    prior and likelihood-only methods (ML, WLE) return `(NaN, NaN)`.

  Six cases are validated in `tests/test_mirt_m4_scoring.py` with all parameters fixed at mirt's
  estimates (reference generator `validation/r/m4_scoring_reference.R` →
  `tests/reference/v13_fscores.json`, `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`;
  tolerances `1e-4` abs for $\theta$, `1e-3` rel for SE, exact agreement on `-inf`/`+inf`/`NaN`;
  remaining ~`1e-6`–`2e-4` differences reflect `nlm`'s finite-difference gradient/Hessian):
  - **V13a (`lsat7_2pl`, 2PL, 32 patterns, 61 pts $[-6,6]$)**: `loglik` rel `5.1e-16`;
    MAP $\theta$ `2.2e-6` / SE rel `1.8e-5`; ML $\theta$ `1.5e-6` / SE rel `4.1e-5` (2 `±inf`);
    WLE $\theta$ `2.1e-6` / SE rel `5.1e-5`.
  - **V13b (`science_grm`, GRM 0..3, 90 patterns, 61 pts $[-6,6]$)**: `loglik` rel `3.7e-15`;
    MAP $\theta$ `3.0e-6` / SE rel `3.6e-5`; ML $\theta$ `2.5e-6` / SE rel `8.7e-5` (2 `±inf`);
    WLE $\theta$ `2.8e-6` / SE rel `1.5e-4`.
  - **V13c (`science_gpcm`, GPCM 0..3, 90 patterns, 61 pts $[-6,6]$)**: `loglik` rel `2.8e-15`;
    MAP $\theta$ `2.2e-6` / SE rel `4.1e-5`; ML $\theta$ `2.0e-6` / SE rel `8.8e-5` (2 `±inf`);
    WLE $\theta$ `2.5e-6` / SE rel `1.2e-4`.
  - **V13d (`v11_3pl`, 3PL, 112 patterns, 61 pts $[-6,6]$)**: `loglik` rel `1.5e-15`;
    MAP $\theta$ `3.8e-6` / SE rel `7.4e-5`; ML $\theta$ `5.8e-6` / SE rel `2.1e-4` (20 `±inf`,
    including diverging low-score patterns); WLE $\theta$ `3.2e-6` / SE rel `1.9e-4`.
  - **V13e (`twogroup_2pl`, 2-group 2PL, 104 patterns across ref/focal, 81 pts $[-8,8]$)**:
    `loglik` rel `1.9e-15`; MAP $\theta$ `2.9e-6` / SE rel `5.1e-5`; ML $\theta$ `2.6e-6` / SE rel
    `8.7e-5` (4 `±inf`); WLE $\theta$ `3.3e-6` / SE rel `1.6e-4`.
  - **V13f (`missing_2pl`, 2PL with 15% MCAR missing, 88 patterns, 61 pts $[-6,6]$)**:
    `loglik` rel `7.4e-16`; MAP $\theta$ `2.0e-6` / SE rel `4.6e-5`; ML $\theta$ `1.4e-6` / SE rel
    `1.1e-4` (8 `±inf`); WLE $\theta$ `2.0e-6` / SE rel `1.5e-4`.
  Plausible values (`method="PV"`; for $D > 1$ see `tests/test_mirt_m4_mirt.py`, DESIGN §15.42) are
  validated statistically in `tests/test_m4_scoring.py`
  (reproducibility given `key`, independence across respondents sharing a pattern, and sample
  mean/SD matching EAP and posterior SD within Monte-Carlo error), alongside unit tests for
  flat-prior MAP $\approx$ ML, WLE Warm-equation stationarity across all seven item models, extreme
  patterns, multiple groups, missing data, and input validation.
- **Multiple-group 2D MIRT (V21, M4)**: two simulated cases (2 × 1,500 respondents; simple
  structure with anchors q01–q03 / q07–q09, and a cross-loading q07 with anchors q01–q03 /
  q08–q10), focal means and variances free, correlations free in both groups, 81 points per
  dimension on $[-9, 9]$ (`validation/r/m4_mirt_multigroup_reference.R` →
  `tests/reference/v21_mirt_multigroup.json`, `NR`, `TOL = 1e-10`). Every estimate
  and SE agrees within 2e-8 and the log-likelihoods within 4e-9 (measured; tolerances `1e-4`, SE
  `1e-3` relative), and the score at mirt's estimates is below 1e-7. Up to #307 the grid was
  $[-6, 6]$, and one factor's focal mean and variance, with its slopes, were left out of the
  comparison: flexpyirt's solution was 3.2e-5 higher and the score at mirt's estimates 0.035 / 0.018,
  read as mirt stopping short on a ridge (issue #20, item 13). The cause was the cut-off at $\pm6$
  of a density with variance 1.6: mirt updates the latent moments in closed form, which does not
  maximize the likelihood of the truncated density. More points on the same range could not help.
  Oakes equals the direct Hessian, EM and SQUAREM
  are monotone, scoring and JSON round-trip work. Tests: `tests/test_mirt_m4_multigroup.py`.
- **S-X2 item fit (V15, M5)**: six cases reuse existing references (V3 GRM and V8 GPCM on
  Science, V8 PCM with a free latent variance, V11 3PL, V5 FIPC 2PL with eight fixed items, and
  V3 again with `mincell = 3`). mirt evaluates `itemfit(m, fit_stats = "S_X2")` at its reference
  estimates with every parameter's `est` flag kept (so free parameters count against the df) and
  `TOL = NaN`, on the same grid as the fit (mirt 1.48, `validation/r/m5_itemfit_reference.R` →
  `tests/reference/v15_sx2.json`). flexpyirt refits the data: degrees of freedom are identical in
  every case, S-X2 agrees to `2.2e-8` (relative) and p-values to `1.3e-8`, the level at which the
  estimates themselves agree. Unit tests check the Lord–Wingersky recursion against brute-force
  enumeration and that expected rows are conditional probabilities. Tests:
  `tests/test_mirt_m5_itemfit.py`. Multiple groups (DESIGN §15.45): mirt's per-group `itemfit()`
  on V4's two-group 2PL at its estimates (rebuilt with every parameter fixed, then each `est`
  flag restored, because `multipleGroup(TOL = NaN)` still takes one EM step), and on Science (GRM)
  split into two groups by row parity with all items invariant and the focal mean/variance free
  (`validation/r/m5_itemfit_multigroup_reference.R` → `tests/reference/v15_sx2_multigroup.json`).
  mirt stops ~2e-4 short in Science's item parameters (flexpyirt's log-likelihood is higher), so
  flexpyirt is evaluated at mirt's estimates there. Degrees of freedom are identical and S-X2
  agrees within `1e-6` (relative) in both groups of both cases. Tests:
  `tests/test_mirt_m5_itemfit_multigroup.py`.
- **$M_2$ / $M_2^*$ and S-X2 for confirmatory multidimensional models (V39, M6; DESIGN §16.19)**:
  the four V14 models (2D 2PL simple structure, 2D 2PL with the cross-loading `q07`, 2D GRM
  $K=4$, 3D 2PL; one free correlation in 2D, three in 3D) are rebuilt in mirt 1.48 at the V14
  estimates with every `est` flag kept and `TOL = NaN`, and `M2()` and
  `itemfit(fit_stats = "S_X2")` are evaluated on the product grid of the fit ($31^2$ and $15^3$
  nodes on $[-6,6]$, passed explicitly because neither function reads the grid of the fit)
  (`validation/r/m6_fit_multidim_reference.R` → `tests/reference/v39_fit_multidim.json`). This is
  a new ID rather than an extension of V15 / V18 because the cases, the R script and the
  reference file are separate. Tests: `tests/test_mirt_m6_fit_multidim.py` (slow tier, except the
  S-X2 comparison of the 2D simple-structure case and the rejected model structures, which run in
  the fast tier) and the unit tests
  `tests/test_m6_fit_multidim.py` (expected S-X2 tables, $\pi_2$ and $\Xi_2$ on a product grid
  against enumeration of every response pattern; the correlation column of $\Delta_2$ against a
  central difference).
  - **S-X2**: degrees of freedom identical for every item in all four models (and for the GRM
    with `mincell = 3`); at mirt's estimates S-X2 agrees to `2.7e-14` (relative) and p-values to
    `1.2e-14`; refitted from default starting values, S-X2 to `1.2e-7` and p-values to `5.0e-8`
    (the level at which the estimates agree, largest in the 3D case). mirt's `collapseCells`
    port is used unchanged; no difference in collapsing or in the quadrature was found.
  - **$M_2$, mirt's convention up to 1.48.5** (since 1.49 `M2()` includes those columns, and V39 compares the
    default with it directly): mirt's `M2()` sets the `GroupPars` `est` flags to `FALSE` when
    it builds $\Delta_2$, so the free correlations have no column there although $df$ subtracts
    them (as for `rasch_free_var` in V18). With `_latent_in_delta=False`, flexpyirt reproduces
    mirt's raw $M_2$ to `7.4e-13` (relative) at mirt's estimates and `1.9e-8` refitted; $df$ is
    identical, SRMSR agrees to `1.5e-14` / `3.4e-8`, and TLI / CFI (three dichotomous cases) to
    `4.5e-9`. The R script also recomputes mirt's value from its own pieces (`dP`,
    `buildXi2els`) and asserts agreement to `1e-10`.
  - **$M_2$, flexpyirt's default** (every free parameter in $\Delta_2$): compared with an exact R
    computation that adds one analytic column per free correlation (checked in R against a
    central difference of the normalized prior): `2.5e-13` at mirt's estimates, `5.3e-9`
    refitted. The default is smaller than mirt's raw value by `4.7e-5` (2D simple), `2.8e-7` (2D
    cross-loading), `2.5e-4` (2D GRM) and `6.9e-4` (3D), relative.
  - **A numerical note**: for the GRM, $\Delta_2$ under item-score margins is ill-conditioned;
    central-difference item derivatives (step $10^{-6}$, error $\sim10^{-10}$) shift $M_2$ by
    `4e-6` relative, so the R reference uses mirt's analytic `dP` for the item columns (correct
    for 2PL and graded items) and flexpyirt uses autodiff.
  - **Not validated**: S-X2 for multiple-group multidimensional models (the V21 configurations;
    it raises `SpecificationError`, as do both statistics for bifactor and two-tier models;
    $M_2$ for multiple groups is V42), 3PL / GPCM / nominal items
    in a multidimensional model (the item kernels are those validated in V18 / V15 and the unit
    tests cover a mixed 2PL + GRM model, but there is no mirt comparison), and grids other than
    mirt's defaults.
- **$M_2^*$ for multiple groups, missing data and MAP fits (V42, M6, #76; DESIGN §16.23)**: six
  simulated cases fitted by mirt (`multipleGroup()` / `mirt()`, `TOL = 1e-10`, $[-8,8]$
  with 81 points, 41 per dimension for two factors; `validation/r/m6_m2_groups_missing_map_reference.R`
  → `tests/reference/v42_m2_groups_missing_map.json`): `twogroup_2pl` (2PL, $J=6$, 700 / 300,
  items 1–3 equal across groups, focal mean and variance free), `twogroup_2pl_missing` (the same
  with 15% MCAR), `twogroup_grm` (GRM $K=3$, $J=5$, 500 / 500, all items equal),
  `twogroup_2d` (two-factor 2PL, $J=8$, 600 / 400, all items equal, focal means, variances and
  correlation free), `missing_2pl` (2PL, $J=7$, $N=800$, 20% MCAR) and `map_2pl` (2PL, $J=6$,
  $N=250$, `lnorm(0, 0.5)` on $a$ and `norm(0, 2)` on $d$). mirt's `M2()` is the raw reference.
  The R script also computes `exact`, the formulas of DESIGN §16.23 written independently in R
  (central-difference $\Delta$ over every free parameter with the group rows scaled by
  $\sqrt{N_g/N}$, mirt's `buildXi2els` per group rescaled by $N_gN_{ab}/(N_aN_b)$, the
  multiple-group independence model), and the same code with mirt's conventions, which must
  reproduce mirt's raw $M_2$ (asserted in R). Tests: `tests/test_mirt_m6_m2_groups.py` (slow tier)
  and unit tests in `tests/test_m5_m2.py`.
  - **At mirt's estimates**, flexpyirt's default agrees with `exact` to `5.5e-10` (relative) in
    every dichotomous case and `3.8e-7` for the GRM (the central-difference error of the R
    reference, as in V39), with identical $df$, TLI / CFI to `1.1e-10`, and SRMSR per group equal
    to mirt's to `7.8e-15`. With `_mirt_convention=True` and `_latent_in_delta=False` flexpyirt
    reproduces mirt's raw $M_2$ to `1.8e-14`, and its TLI / CFI to `9.4e-8` (mirt fits the null
    model by EM).
  - **Refitted** by flexpyirt, the log-likelihood (log-posterior for MAP) agrees with mirt's to
    `6.1e-10` and $M_2$ with `exact` to `3.0e-5` (the estimates agree to about `1e-5`).
  - **mirt versus the exact statistic** (up to 1.48.5; since 1.49 mirt equals `exact` to 4e-8 in every case,
    which the R script asserts, and the tests compare the default with mirt directly): mirt is `0.45%` and `0.37%` larger for `twogroup_2pl`
    and `twogroup_2d` (group rows unscaled, latent columns dropped), `2.6%` for `twogroup_grm`
    (latent columns), `5.8%` and `18.3%` for `missing_2pl` and `twogroup_2pl_missing` (the
    `N.ratio` weighting), and identical for `map_2pl` (mirt ignores the prior, as flexpyirt does).
  - **Calibration by simulation** (not a mirt comparison; scratch scripts, summarized here and in
    the slow unit test `test_m2_with_mcar_missing_follows_chi2_at_true_parameters`): 2PL, $J=6$,
    $N=600$, 1000 replications at the true parameters ($df=21$): with 30% MCAR on every item the
    exact statistic has mean `20.86 ± 0.21`, variance `42.9` (42) and 5.3% rejections at .05
    (KS $p=0.84$), mirt's weighting mean `19.12` (KS $p=10^{-12}$); with uneven MCAR rates
    (0, 0, 10, 40, 60, 70%) `20.86 ± 0.21`, 5.6% (KS $p=0.12$) against mirt's `19.90` with
    variance `59.6` (KS $p=10^{-14}$). With estimated parameters ($df=9$, 400 replications unless noted):
    complete data `9.22 ± 0.22` (6.0% rejections, KS $p=0.63$); 30% MCAR `9.04 ± 0.20`, 4.8%
    (KS $p=0.61$), mirt's weighting `8.94`; uneven rates `9.19 ± 0.22`, 6.0% (KS $p=0.64$) against
    mirt's `7.17`, 1.5% (KS $p=5\times10^{-17}$); uneven rates with $N=2000$ (300 replications)
    `8.92 ± 0.24`, 4.7% (KS $p=0.82$) against mirt's `6.81` with no rejection (KS $p=4\times10^{-14}$).
    Two groups of 900 / 150 with all items equal and the focal mean and variance free (400
    replications, $df=28$): mean `28.17`, 5.5% rejections (KS $p=0.29$); mirt's convention
    `26.72` (KS $p=0.004$).
  - **Not validated**: multiple-group `DavidianCurve` models (raise), polytomous null models (TLI /
    CFI stay `NaN`, §16.3), and MAR mechanisms that are not MCAR (the statistic has no reference
    distribution there; documented).
- **Confirmatory 2–3 dimensional MIRT (V14, M4)**: four simulated cases are validated in
  `tests/test_mirt_m4_mirt.py` (with both plain EM and SQUAREM; reference generator
  `validation/r/m4_mirt_reference.R` → `tests/reference/v14_mirt2d.json`, `accelerate = "none"`,
  `TOL = 1e-10`, `SE.type = "Oakes"`, mirt's default product grids on $[-6, 6]$: $31^2 = 961$ nodes
  for 2D and $15^3 = 3{,}375$ nodes for 3D). The three 2D cases use `optimizer = "NR"`; the 3D case
  uses `optimizer = "BFGS"` with `control = list(reltol = 1e-13, maxit = 500L)` because mirt's
  `NR` falls back to slow numerical Hessians on 3D `GroupPars` with 3,375 nodes. In all four cases
  `flexpyirt.loglik >= fixed_at_mirt.loglik` holds, EM and SQUAREM are strictly monotone (with
  2.2×–2.8× fewer EM map evaluations under SQUAREM), and Oakes agrees with direct Hessian to
  $\le 1.2\times 10^{-14}$:
  - **V14a (`mirt2d_2pl_simple`, 2D 2PL, $J=12, N=2000$, `F1=1-6`, `F2=7-12`, $\rho=0.5$, $31^2$ pts)**:
    `loglik` rel `2.1e-15`, item params `3.3e-9`, `cor_12` `1.0e-8`, item Oakes SE rel `3.7e-9`,
    `cor_12_se` rel `1.1e-8`, Oakes vs Hessian `7.5e-15`, EAP $\theta$ `7.3e-15` / SD `8.0e-15`.
  - **V14b (`mirt2d_2pl_cross`, 2D 2PL with cross-loading `q07`, $J=12, N=2500$, $\rho=0.45$, $31^2$ pts)**:
    `loglik` rel `1.8e-15`, item params `4.0e-9`, `cor_12` `7.3e-9`, item Oakes SE rel `4.9e-9`,
    `cor_12_se` rel `2.9e-9`, Oakes vs Hessian `5.6e-15`, EAP $\theta$ `6.9e-15` / SD `7.0e-15`.
  - **V14c (`mirt2d_grm`, 2D GRM $K=4$, $J=10, N=2000$, `F1=1-5`, `F2=6-10`, $\rho=0.55$, $31^2$ pts)**:
    `loglik` rel `1.7e-15`, item params `2.0e-9`, `cor_12` `4.6e-9`, item Oakes SE rel `2.2e-9`,
    `cor_12_se` rel `3.0e-9`, Oakes vs Hessian `4.4e-15`, EAP $\theta$ `8.0e-15` / SD `1.2e-14`.
  - **V14d (`mirt3d_2pl`, 3D 2PL, $J=9, N=2000$, `F1=1-3`, `F2=4-6`, `F3=7-9`, $\rho=(0.45, 0.25, 0.50)$, $15^3$ pts)**:
    `loglik` rel `4.7e-15`, item params `1.9e-8`, correlations `4.9e-8`, item Oakes SE rel
    `9.0e-7`, correlation Oakes SE rel `7.3e-5` (mirt's 3D finite-difference Oakes step; flexpyirt
    Oakes vs Hessian `1.2e-14`), EAP $\theta$ `1.1e-14` / SD `1.1e-14`.
  - **MAP (all four cases)**: with every parameter fixed at mirt's V14 estimates,
    `fscores(method = "MAP")` on the EAP patterns plus 20 copies with 3 responses set to missing
    (220 patterns per case; mirt 1.48, `validation/r/m4_mirt_map_reference.R` →
    `tests/reference/v14_mirt_map.json`): $\theta$ within `4.3e-6` and SEs within `3.8e-5`
    (relative) of mirt, at the level of mirt's `nlm` tolerance (tolerances `1e-4` / `1e-3`).
  - **ML and WLE (all four cases)**: same setup as MAP plus the all-lowest, all-highest and a
    one-factor-extreme pattern (223 patterns per case; `validation/r/m4_mirt_mlwle_reference.R` →
    `tests/reference/v14_mirt_mlwle.json`). WLE agrees on all 892 rows ($\theta$ `5.0e-6`, SE
    `1.7e-4` relative). ML agrees on the 644 rows that are interior in both programs ($\theta$
    `6.5e-6`, SE `1.2e-4`); on the 242 rows where mirt returns `±Inf` on some dimension,
    flexpyirt returns the same signed infinity, and on 22 rows where mirt stops a diverging
    dimension near ±20 with SE 0, flexpyirt returns the signed infinity (DESIGN §15.41).
  Unit tests (kernels, MVN weights & PD guard, product grid shapes, 2D Rasch/mixed/priors/fix,
  Oakes == Hessian == reference Oakes, identification & specification errors):
  `tests/test_m4_mirt.py`.
- Tests: `tests/test_mirt_m1.py` (V1, V2, V10). Reference generator: `validation/r/m1_reference.R`.
- **Equality constraints across items (V16, M5)**: mirt's `CONSTRAIN` with `optimizer = "NR"`,
  `TOL = 1e-10`. V16a: LSAT7 2PL with one common slope ($N(0,1)$, 61 points on $[-6,6]$). V16b:
  simulated $N=2500$, items 1–6 2PL and 7–10 graded with 3 categories, with a slope shared by
  2PL and graded items (1, 2, 7), an intercept shared by items 3 and 4, a slope shared by 8–10 and
  `d1` shared by 9 and 10. V16c: two groups of 1500, anchors q01–q05 equal across groups, the
  slopes of q06–q10 one common slope within each group, focal mean and variance free (81 points on
  $[-8,8]$). All agree with mirt (plain EM and SQUAREM): parameters to $2.1\times10^{-8}$,
  log-likelihood to $4\times10^{-11}$, Oakes SEs to $1.3\times10^{-8}$ (relative), Hessian vs
  mirt Richardson SEs to $2.9\times10^{-8}$, flexpyirt Oakes vs Hessian to $5\times10^{-15}$, and
  the number of free parameters equals mirt's `nest`. Tests: `tests/test_mirt_m5_equal_items.py`.
  Reference generator: `validation/r/m5_equal_items_reference.R`.
- **DIF likelihood-ratio tests (V17, M5)**: mirt's `DIF()` (`optimizer = "NR"`, `TOL = 1e-10`, 81
  points on $[-8,8]$ for the baseline and every refit) on the V4 data: `scheme = "add"` from the
  anchored model (q01–q05 equal, focal mean and variance free) for `a1`+`d` and for `d` on
  q06–q15, and `scheme = "drop"` for `a1`+`d` on all items from the fully invariant model. mirt
  reports information criteria as the model with the item free minus the constrained one (in both
  schemes) and adjusts p-values with Holm by default (`p.adjust = "holm"`); its `p` is
  `1 - pchisq(...)`, which is exactly 0 for very large $X^2$ (ours uses the survival function).
  Agreement (plain EM and SQUAREM): $X^2$ and the AIC/SABIC/HQ/BIC differences to $2.2\times10^{-11}$,
  `p` and `adj_p` to $3\times10^{-11}$. Tests: `tests/test_mirt_m5_dif.py`. Reference generator:
  `validation/r/m5_dif_reference.R`.
- **M2 / M2* limited-information goodness of fit (V18, M5)**: six cases on 61 points over $[-6,6]$
  (`validation/r/m5_m2_reference.R` → `tests/reference/v18_m2.json`, mirt 1.46.1): `lsat7_2pl` (V1),
  `sim_2pl` (V1), `threepl` (V11 3PL), `rasch_free_var` (V2 Rasch with free latent variance),
  `grm_sim` (GRM $K=3, J=10, N=2000$), and `gpcm_sim` (GPCM $K=4, J=8, N=2000$). Comparing against
  mirt 1.46.1's `M2()` uncovered four discrepancies in mirt 1.46.1 (all verified in R):
  1. **Free latent parameters omitted from $\Delta_2$**: mirt forces `GroupPars` entries to
     `est = FALSE` inside `M2()` while still subtracting them from `df`. flexpyirt includes all
     free parameters (item and latent) in $\Delta_2$ by default (Maydeu-Olivares & Joe, 2005,
     2006); internal `_m2.m2_statistic(..., _latent_in_delta=False)` reproduces mirt's
     `rasch_free_var` value (`M2` rel `9.7e-16`, `SRMSR` `4.9e-17`, `TLI` `1.6e-9` at mirt's
     estimates), while the default (`True`) matches R's exact-with-latent reference (`M2` rel
     `1.0e-12` at mirt's estimates, `9.5e-6` on refit due to the documented $7.9\times10^{-5}$
     latent variance difference on $[-6,6]$) and differs from mirt's `M2` by `0.035`.
  2. **`dP("dich")` bug for 3PL/4PL**: `mirt:::dP` for `dich` uses the 2PL derivative
     $P_0 P_1$ for `(a1, d)` instead of $(u-g)\sigma(1-\sigma)$ and places raw category
     probabilities $(P_0, P_1)$ in columns 3–4 (`cbind(Theta * PQ, PQ, P)`) instead of
     $((1-\sigma)g(1-g),\, \sigma u(1-u))$, shifting `threepl`'s `M2` by 4.8% (`64.82` vs exact
     `68.11`).
  3. **`dP("gpcm")` slope-derivative bug**: `mirt:::dP` for `gpcm` omits division by
     `den = rowSums(num)` in the `a1` derivative (`rowSums(Theta[, i] * aknum[[i]])`), shifting
     `gpcm_sim`'s `M2` by 10.8% (`5.27` vs exact `5.90`).
  4. **Polytomous null model rank deficiency**: for $K_j > 2$, item $j$'s $K_j - 1$ intercept
     columns in the null $\Delta_2$ are strictly collinear ($\operatorname{rank}=J < \sum(K_j-1)$);
     mirt slices `qr.Q(qr(delta), complete = TRUE)` after `ncol(delta)` without checking rank,
     making its polytomous null $M_2^*$ depend on item ordering (up to mirt 1.48.5, as points 1–3;
     V18 now compares the default with mirt's raw `M2()` directly). flexpyirt returns `NaN` for
     `tli` and `cfi` when any item is polytomous (DESIGN §16.3).

  Agreement (both plain EM and SQUAREM, exact `df` in every case):
  - **Direct vs mirt (`lsat7_2pl`, `sim_2pl`, `grm_sim`)**: `M2` rel $\le 3.8\times10^{-11}$,
    `p` $\le 7.8\times10^{-11}$, `RMSEA` $\le 4.4\times10^{-13}$, CI bounds $\le 1.4\times10^{-8}$,
    `SRMSR` $\le 1.4\times10^{-12}$; dichotomous `TLI` $\le 4.8\times10^{-10}$, `CFI` $\le 2.4\times10^{-10}$.
  - **Exact R $M_2^*$ (`threepl`, `gpcm_sim`, using central-difference derivatives of
    `expected.item()` + mirt's `buildXi2els`)**: `M2` rel $\le 1.6\times10^{-9}$, `p` $\le 7.1\times10^{-10}$,
    `RMSEA` $\le 3.7\times10^{-11}$, CI bounds $\le 6.0\times10^{-9}$, `threepl` `TLI` `1.8e-10` /
    `CFI` `0`, and `SRMSR` directly vs mirt $\le 8.5\times10^{-13}$.
  Tests: `tests/test_mirt_m5_m2.py` (mirt agreement), `tests/test_m5_m2.py` (unit tests).
- **Davidian-curve latent distributions (V19, M5)**: inspecting `mirt` 1.46.1 (`Theta_DC_den`,
  `Mstep.DC.optim`, `EM.group`, `LoadGroupPars`, `updatePrior`) and `dcurver` 0.9.3 established
  four key differences from exact discretized MMLE (DESIGN §16.4; the first is fixed in mirt 1.49, whose
  built-in fit now reaches the exact MMLE):
  1. Built-in `mirt(..., dentype = "Davidian-k")` applies Woods' linear-interpolation
     `standardizeQuadrature` to expected counts at every EM cycle before running `nlminb` on
     unnormalized `dcurver::ddc`, which breaks EM monotonicity (mirt disables its monotonicity
     check for `"Davidian"`) and ends with a strictly lower marginal log-likelihood (by `21.47`
     points on V19a's 2PL $k=3$, and by `139.32` points on V19b's GRM $k=2$). On V19a mirt's end
     point is not stationary even for its own discretized likelihood ($\sum\log\sum_q L_q\,
     \mathrm{ddc}(\theta_q)/\sum_q\mathrm{ddc}(\theta_q)$): the score in `PHI_1..3` is
     $(-0.54, -3.40, 56.7)$, and maximizing over `PHI` alone with mirt's item parameters gains
     `4.67`. On V19b mirt stalls at the stationary point $N(0,1)$ (`PHI_1 = 1.5707963`, score
     $(3.6\times10^{-4}, 0)$, no gain from re-optimizing `PHI`): the score in `PHI_2` vanishes
     because of the sine-first chart's polar singularity at $\phi_1=\pi/2$, and the score in
     `PHI_1` vanishes because its first-order direction is a pure location/scale change, which the
     free items absorb. (The second reason applies to any chart; flexpyirt leaves
     $\boldsymbol\phi=\mathbf 0$ through its perturbed default starts, DESIGN §16.4.)
  2. Built-in `dentype = "Davidian-k"` forbids `SE = TRUE` (`"No standard error method currently
     supported for Davidian curves"`) and forbids freeing `MEAN_1` / `COV_11` (`"Estimating
     Davidian mean-variance hyper-parameters is not currently supported"`), both in
     `mirt:::EM.group`.
  3. In `fscores()`, mirt defaults to an $N(0,1)$ prior unless `use_dentype_estimate = TRUE` is
     passed (which supports `EAP` and plausible values, and rejects `MAP`).
  4. When validating the exact standardized Davidian MMLE inside `mirt` via `createGroup()`
     (calling `dcurver::ddc` normalized on the grid, `TOL = 1e-10`, `accelerate = "none"`,
     `SE.type = "Oakes"`), `createGroup`'s default `derivType = "Richardson"` uses a coarse
     second-derivative step (`mirt:::numerical_deriv` uses `delta * 1000 = 0.01`, and
     `2*delta = 0.02` on the diagonal) that corrupts `k = 3` Oakes SEs by up to 25.6%, so
     `derivType = "central"` (`delta = 1e-5`) is used; and `mirt:::BL.LL` reads `pars` instead of
     `pars2` for `dentype == "custom"` (the latent density is not perturbed), so Richardson
     Hessian SEs are computed directly on the exact R marginal log-likelihood (`h = 1e-4`).

  **What the V19 references validate.** The `exact` block is the standardized Davidian MMLE
  of DESIGN §16.4, re-coded in R: the chart, the closed-form moments $(\mu_Z,\sigma_Z^2)$ and the
  standardization $z_q=\mu_Z+\sigma_Z(\theta_q-\mu)/\sigma$ are the same definitions as
  flexpyirt's (written separately in R), while the density values come from `dcurver::ddc`, the
  E-step, EM, Oakes SEs and EAP from `mirt` (`createGroup()`), and the Hessian SEs from a
  separately written R marginal log-likelihood. It therefore validates flexpyirt's estimation
  machinery (E-step, latent M-step, convergence, Oakes/Hessian SEs, scoring) for that model, and
  the density against `dcurver`. The closed-form moments are checked independently: the R script
  integrates $z\,\mathrm{ddc}(z)$ and $z^2\,\mathrm{ddc}(z)$ with `stats::integrate` at every
  fitted and built-in solution (max abs error `1.2e-9`, stored as `moments_check`; it stops if
  the error exceeds `1e-8`), and `tests/test_m5_davidian.py` checks them by trapezoidal
  integration. The `mirt_builtin` block checks the density, `Prior`, `logLik` and EAP against
  mirt's own Davidian implementation at mirt's parameters.
  **Convergence of the reference.** mirt's EM (BFGS M-step, `TOL = 1e-10`) stops with a gradient
  of the exact marginal log-likelihood of up to `1.7e-3` (V19c; `3.8e-5` and `5.8e-5` for V19a/b,
  stored as `max_grad_r_mirt_em`). The R script therefore polishes mirt's solution by Newton
  steps on the exact R marginal log-likelihood (central-difference gradient and Hessian) until
  max|grad| < `2e-5` (one step in each case, final `1.8e-6`–`3.6e-6`, `max_grad_r`) and re-runs
  `mirt` at the polished values with `TOL = NaN` (no EM cycles) to obtain Oakes SEs, `logLik` and
  EAP there. Before this polish the V19c item and latent differences were `8.5e-6` and `7.3e-6`,
  with flexpyirt's log-likelihood `1.8e-8` above the reference, i.e. the residual was in the
  reference, not in flexpyirt.

  Three simulated cases with skewed standardized $\chi^2_4$ traits ($N = 3000$) are validated
  in `tests/test_mirt_m5_davidian.py` (plain EM and SQUAREM, `validation/r/m5_davidian_reference.R`
  → `tests/reference/v19_davidian_*.json`; maxima over plain EM and SQUAREM):
  - **V19a (`v19_davidian_2pl_k3`, 2PL, $J=20, k=3$, 61 pts $[-6,6]$)**: exact MMLE vs R
    `mirt(customGroup)` / R Hessian: `loglik` rel `2.3e-16`, item params `5.7e-8`, `phi_1..3`
    `1.3e-8`, Oakes SE vs mirt Oakes `4.6e-6` (items `6.3e-7`), Hessian SE vs R Richardson
    `2.8e-6` (latent `3.8e-7`), flexpyirt Oakes vs Hessian `9.7e-16`, EAP `6.2e-15` (SQUAREM
    reduces EM evaluations `113 → 39`). At built-in `mirt(..., dentype="Davidian-3")` parameters
    (with `mean = mu_z`, `var = var_z`), flexpyirt reproduces mirt's `Prior`, `logLik` (`1.4e-15`
    rel), and `fscores(..., use_dentype_estimate=TRUE)` (`8.2e-15`), while exact MMLE gains
    `+21.47` log-likelihood points.
  - **V19b (`v19_davidian_grm_k2`, GRM $K=4$, $J=10, k=2$, 61 pts $[-6,6]$)**: exact MMLE:
    `loglik` rel `1.9e-16`, item params `4.9e-8`, `phi_1..2` `9.1e-9`, Oakes SE vs mirt Oakes
    `3.6e-7`, Hessian SE vs R Richardson `1.9e-6`, flexpyirt Oakes vs Hessian `1.1e-15`, EAP
    `6.0e-15` (SQUAREM `111 → 33`). At built-in `mirt(..., dentype="Davidian-2")` parameters,
    `logLik` (`1.9e-16` rel) and EAP (`6.7e-15`) match identically, while exact MMLE gains
    `+139.32` log-likelihood points.
  - **V19c (`v19_davidian_fipc_k3`, FIPC 2PL, `q01–q10` fixed, $J=20, k=3$, free `mean`/`var`,
    shifted/scaled trait $0.4 + 1.2\cdot\text{skewed}$, 81 pts $[-8,8]$)**: exact MMLE: `loglik`
    rel `1.6e-15`, item params `7.5e-8`, latent params (`mean, var, phi_1..3`) `1.4e-7`, Oakes SE
    vs mirt Oakes `6.0e-6`, Hessian SE vs R Richardson `1.8e-6`, flexpyirt Oakes vs Hessian
    `2.9e-15`, EAP `5.3e-15` (SQUAREM `107 → 33`).
  The remaining `~1e-6` SE differences come from mirt's and R's finite-difference derivatives
  (`delta = 1e-5`, `h = 1e-4`); flexpyirt's SEs use exact autodiff. Tolerances are those of the
  table above (`1e-4` parameters, `1e-3` relative SEs).
  Unit tests (unit sphere, moments, zero-angle $N(0,1)$ equivalence, polynomial-root autodiff
  guard and fits with a root on a quadrature node, start-angle signs, fits with `degree` 1 and
  10, Rasch/FIPC, identification/spec errors, scoring, JSON round trip and malformed
  `DavidianCurve` JSON): `tests/test_m5_davidian.py`.
- **Differentiable IRT scale linking (V20, M5)**: `mirt` does not implement characteristic-curve
  linking, so `validation/r/m5_linking_reference.R` (→ `tests/reference/v20_linking.json`)
  calibrates two separate forms with common items in `mirt` (`optimizer = "NR"`,
  `accelerate = "none"`, `TOL = 1e-10`, $N(0, 1)$, 61 equispaced nodes on $[-6, 6]$,
  `SE.type = "Oakes"`; target $\theta\sim N(0, 1)$, source $\theta\sim N(0.5, 1.2^2)$, true
  $A = 1.2, B = 0.5$; the V20e source form is calibrated under a fixed $N(0.3, 1.5)$, so the
  symmetric reverse term uses a non-standard source grid) and computes reference $(A, B)$,
  criterion values, and Ogasawara (2001)
  delta-method SEs in base R directly from the formulas (Haebara, 1980; Stocking & Lord, 1983;
  Kim & Lee, 2006) using `mirt::probtrace()` / `mirt::expected.item()` and `optim(BFGS)` + `nlm`
  with central-FD Newton polish (`max |grad| <= 1.9e-11`). Haebara sums over all categories,
  including both categories of a dichotomous item (Kim & Lee, 2006). Six cases are checked across
  all four variants (Stocking–Lord and Haebara, non-symmetric and symmetric) in three ways:
  (i) linking on identical mirt item estimates (separating linking error from calibration error);
  (ii) delta-method SEs from mirt's own common-item estimates and Oakes covariance blocks
  (separating the SE formula from calibration and covariance differences); and (iii) end-to-end
  (fitting both forms in flexpyirt and linking). The Newton solver is also run from four far-off
  starts ($(A, B) = (0.25, -3), (4, 3), (0.5, 2.5), (3, -2)$) on every case and variant and must
  reach the reference optimum within 1e-9. No external R linking package (e.g. `plink`,
  `equateIRT`) is used: the criteria and SEs are checked against an independent implementation
  of the same published formulas, not against third-party software.
  - **V20a (`v20a_2pl`, 2PL, $J=20$/form, 10 common, $N=2000$/group)**: direct `max |Δ(A, B)| = 9.6e-13`,
    criterion rel `1.6e-13`, SE rel on mirt's covariance `2.2e-8`; end-to-end
    `max |Δ(A, B)| = 1.9e-10`, criterion rel `2.6e-9`, Ogasawara SE rel `2.2e-8`.
  - **V20b (`v20b_grm`, GRM $K=4$, $J=16$/form, 8 common, $N=2000$/group)**: direct `max |Δ(A, B)| = 9.1e-13`,
    criterion rel `1.0e-13`, SE rel on mirt's covariance `8.3e-9`; end-to-end
    `max |Δ(A, B)| = 9.5e-10`, criterion rel `2.2e-9`, Ogasawara SE rel `8.1e-9`.
  - **V20c (`v20c_gpcm`, GPCM $K=4$, $J=16$/form, 8 common, $N=2000$/group)**: direct `max |Δ(A, B)| = 2.5e-12`,
    criterion rel `9.5e-14`, SE rel on mirt's covariance `1.6e-8`; end-to-end
    `max |Δ(A, B)| = 1.4e-9`, criterion rel `7.1e-10`, Ogasawara SE rel `1.6e-8`.
  - **V20d (`v20d_3pl`, 3PL, $J=16$/form, 8 common, $N=4000$/group, interior $g$)**: direct
    `max |Δ(A, B)| = 3.6e-12`, criterion rel `1.2e-13`, SE rel on mirt's covariance `9.4e-8`;
    end-to-end `max |Δ(A, B)| = 3.0e-10`, criterion rel `5.2e-9`, Ogasawara SE rel `9.4e-8`.
  - **V20e (`v20e_2pl_srcgrid`, V20a data, source calibrated under fixed $N(0.3, 1.5)$)**: direct
    `max |Δ(A, B)| = 9.1e-13`, criterion rel `1.4e-13`, SE rel on mirt's covariance `3.4e-9`;
    end-to-end `max |Δ(A, B)| = 4.2e-10`, criterion rel `7.0e-10`, Ogasawara SE rel `3.4e-9`.
  - **V20f (`v20f_mixed`, mixed 2PL + GPCM $K=4$, $J=16$/form, 5 + 3 common, $N=2000$/group)**:
    direct `max |Δ(A, B)| = 2.0e-11`, criterion rel `6.2e-14`, SE rel on mirt's covariance
    `2.1e-8`; end-to-end `max |Δ(A, B)| = 1.3e-10`, criterion rel `3.6e-10`, Ogasawara SE rel
    `2.1e-8`.
  Validated item models for linking in V20 are therefore 2PL, 3PL, GRM, GPCM and mixed 2PL + GPCM
  (4PL and nominal: V40 below); Rasch and PCM share these kernels and are covered by
  exact-recovery unit tests only.
  Tests: `tests/test_mirt_m5_linking.py`. Unit tests (all 7 unidimensional models, ICC/threshold
  invariance, exact identity & recovery, symmetric reversibility, custom grids, EH/multiple-group,
  joint covariance when one multiple-group fit is both source and target, no SEs without
  convergence, Rasch/PCM slope $1/A$, `transform_theta`, finite-difference gradient & Ogasawara SE
  checks vs finite differences and a Monte Carlo linearization check that re-solves the linking
  for parameter draws from $N(\hat\eta, \Sigma)$ with fixed weights — not a bootstrap of the
  calibrations): `tests/test_m5_linking.py`.
- **Linking for 4PL, nominal and multidimensional models (V40, M6, #78)**: an extension of V20
  with the same method. `validation/r/m5_linking_extensions_reference.R` calibrates two forms with
  common items in `mirt` (`accelerate = "none"`, `TOL = 1e-10`, `SE.type = "Oakes"`, latent means
  0 and variances 1 in both calibrations) and computes the linking in base R, independently of
  flexpyirt: the criteria from `mirt::probtrace()` / `mirt::expected.item()` on the calibration
  grid, minimized with `optim(BFGS)` + `nlm` and a central-finite-difference Newton polish
  (`max |grad| <= 4.2e-11`, Hessian checked positive definite), and the Ogasawara (2001)
  covariances from category probabilities written out in R with nested central finite
  differences (step 1e-5). Every case is run for Stocking–Lord and Haebara, non-symmetric and
  symmetric, and checked (i) on identical mirt item estimates with mirt's Oakes covariance
  blocks — at the core level, and through `link()` on `FitResult`s fixed at mirt's estimates
  with the library's own starting values — and (ii) end-to-end (both forms calibrated in
  flexpyirt). Each reference optimum is also compared with the simulated transformation, which
  it recovers within 4 delta-method standard errors.
  **Unidimensional** (`tests/reference/v40_linking_unidim.json`, `tests/test_mirt_v40_linking.py`;
  61 nodes on $[-6, 6]$, `optimizer = "NR"`; target $\theta\sim N(0,1)$, source
  $\theta\sim N(0.5, 1.2^2)$, true $A = 1.2$, $B = 0.5$). The solver is also started from
  $(1, 0)$, $(0.4, -2)$ and $(3, 2.5)$.
  - **V40a (`v40a_4pl`, 4PL, $J=12$/form, 8 common, $N=20000$/group, interior $g$ and $u$; mirt
    started at $a = 2$ as in V11b)**: direct `max |Δ(A, B)| = 5.5e-12`, criterion rel `2.1e-14`,
    covariance rel `4.1e-7`; end-to-end `max |Δ(A, B)| = 1.2e-9`, criterion rel `6.8e-8`,
    covariance rel `4.2e-7` (item parameters agree with mirt to `2.5e-8`). The covariance blocks
    include $g$ and $u$ (natural scale).
  - **V40b (`v40b_nominal`, nominal $K=4$, $J=12$/form, 6 common, $N=3000$/group; estimated
    scoring coefficients include negative values)**: direct `max |Δ(A, B)| = 1.2e-12`, criterion
    rel `5.5e-14`, covariance rel `4.2e-7`; end-to-end `max |Δ(A, B)| = 3.3e-9`, criterion rel
    `1.3e-8`, covariance rel `4.4e-7`. Stocking–Lord scores categories $0..K-1$ as
    `expected.item()` does.
  - **V40c (`v40c_mixed`, 2PL + nominal $K=3$, $J=15$/form, 6 + 3 common, $N=3000$/group)**:
    direct `max |Δ(A, B)| = 1.9e-12`, criterion rel `2.6e-14`, covariance rel `1.6e-7`;
    end-to-end `max |Δ(A, B)| = 2.2e-10`, criterion rel `5.7e-10`, covariance rel `1.6e-7`.
  **Multidimensional** (`tests/reference/v40_linking_multidim.json`,
  `tests/test_mirt_v40_linking_multidim.py`; DESIGN §19). Confirmatory models with free factor
  correlations; the target population is standard and the source population has factor means
  $\boldsymbol\mu$ and standard deviations $\boldsymbol\sigma$, so the true transformation is
  $\mathbf A = \operatorname{diag}(\boldsymbol\sigma)$, $\boldsymbol\beta = \boldsymbol\mu$. Each
  case is solved for the three families of $\mathbf A$ (12 variants per case). The R reference
  parameterizes the rotation in closed form (cosine/sine for two factors, Rodrigues' formula for
  three), independently of flexpyirt's matrix exponential. The core check starts from the
  identity transformation. Differences are the largest over the 4 criteria; covariance
  differences are relative to the largest element of the $(D^2+D)$-square reference matrix.
  The simulated transformation is recovered within 4 standard errors by the diagonal and
  oblique families (the orthogonal family, with one common dilation, does not contain it).

  | Case | Family | Direct `max \|Δ(A, β)\|` | Direct covariance | End-to-end `max \|Δ(A, β)\|` | End-to-end covariance |
  |---|---|---|---|---|---|
  | V40d (`v40d_2pl_2d`): 2PL, 2 factors, $J=16$/form, 10 common (2 cross-loading), $N=3000$/group, 31 nodes per dimension, $\boldsymbol\mu=(0.4,-0.3)$, $\boldsymbol\sigma=(1.2,0.8)$ | diagonal | `1.4e-11` | `2.9e-7` | `4.0e-10` | `2.9e-7` |
  | | orthogonal | `3.2e-11` | `8.2e-7` | `4.1e-10` | `8.2e-7` |
  | | oblique | `3.2e-11` | `4.8e-7` | `3.6e-10` | `4.8e-7` |
  | V40e (`v40e_grm_2d`): GRM $K=3$, 2 factors, $J=12$/form, 8 common (2 cross-loading), $N=3000$/group, 31 nodes per dimension, $\boldsymbol\mu=(-0.3,0.5)$, $\boldsymbol\sigma=(0.85,1.25)$ | diagonal | `4.3e-12` | `1.7e-7` | `3.8e-10` | `1.7e-7` |
  | | orthogonal | `1.5e-11` | `8.6e-7` | `4.1e-10` | `8.6e-7` |
  | | oblique | `2.9e-11` | `1.2e-7` | `4.1e-10` | `1.2e-7` |
  | V40f (`v40f_2pl_3d`): 2PL, 3 factors, $J=15$/form, 12 common (3 cross-loading), $N=3000$/group, 15 nodes per dimension, mirt `optimizer = "BFGS"` (`reltol = 1e-13`), $\boldsymbol\mu=(0.3,-0.2,0.4)$, $\boldsymbol\sigma=(1.2,0.9,1.1)$ | diagonal | `2.8e-11` | `6.1e-7` | `1.5e-8` | `6.2e-7` |
  | | orthogonal | `2.2e-10` | `1.6e-6` | `7.0e-9` | `1.5e-6` |
  | | oblique | `1.5e-10` | `1.4e-6` | `2.3e-8` | `1.3e-6` |

  Criterion values agree to `7.9e-14` (direct) and `1.3e-7` (end-to-end) in relative terms;
  `link()` on the fixed mirt estimates gives the same constants as the core check (at most
  `2.2e-10` from R) in 3–6 Newton iterations from its least-squares start. Item parameters of the
  flexpyirt calibrations agree with mirt to `5.1e-10` (two factors) and `1.3e-7` (three factors,
  where mirt uses BFGS).
  **Not validated**: multidimensional 3PL/4PL, GPCM and nominal common items (their
  transformation and the solver are covered by exact-recovery unit tests only); multiple-group
  multidimensional fits as `source` or `target`; reflections ($\det\mathbf A < 0$), which are
  not searched; bifactor and two-tier models, which are rejected. No external R linking package
  is used. Unit tests (curve invariance for every kernel and family, the three families'
  closed forms, the one-factor criterion equal to §16.5's, finite-difference gradients, exact
  recovery of known transformations for two and three factors, the delta-method Jacobian
  against re-solving the linking, `transform_theta`, errors): `tests/test_m6_linking_multidim.py`.
- **Common-item screening (V50, #105)**: no R package implements the robust z, the displacement
  or the expected-score RMSD together with characteristic-curve linking and purification, so
  `validation/r/v50_screening_reference.R` (→ `tests/reference/v50_screening.json`, mirt 1.48,
  equateIRT 2.5.2) recomputes the rules of DESIGN §22 in base R: each form is calibrated with
  `mirt` (`optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`, 61 nodes on $[-6, 6]$, latent
  $N(0, 1)$); the linking on each anchor set is the V20 base-R Stocking–Lord / Haebara (asserted
  `max |grad| < 1e-9`); locations, `log_ratio_a`, robust z (`median()`,
  `quantile(type = 7)`, `IQR()`), displacement and the RMSD of `expected.item()` curves on the
  target grid follow the formulas, and the purification loop is written out with the same removal
  rule. `tests/test_r_v50_screening.py` runs `screen_common_items()` on `FitResult`s fixed at
  mirt's estimates and compares the removal order, $(A, B)$ and the criterion at every step, the
  final item table, the flags and the `ScreeningWarning`. Source populations $N(0.4, 1.2^2)$ on
  the target scale; drift planted in the source form.
  - **V50a (`v50a_2pl`, 2PL, 12 common + 8 unique items per form, $N=2000$/form; drift: `c01`
    $b + 0.8$, `c02` $a \times 1.8$, `c03` $b - 0.6$)**: seven variants (robust z with
    `removal="largest"` and `"all"`, displacement, RMSD, displacement with symmetric Haebara,
    robust z with `max_iter=1`, RMSD 0.02 with `min_items=11`). Removal orders agree exactly
    (robust z removes `c02, c01, c03, c10`; displacement and RMSD `c01, c03`); over all steps
    `max |Δ(A, B)| = 2.3e-11`, per-item quantities `5.0e-12`, robust z `2.7e-10`.
    `equateIRT::dif.test` (Lord's Wald test after Stocking–Lord linking, with purification,
    $\alpha = 0.05$) flags `c01, c02, c03, c12`: the three planted drifts, which robust z also
    removes first.
  - **V50b (`v50b_mixed`, 2PL + GRM $K=4$ + GPCM $K=4$, 6 + 3 + 3 common, $N=2500$/form; drift:
    `d01` $b + 0.7$, `g01` thresholds $+0.6$, `p02` $a \times 0.5$)**: four variants (robust z,
    displacement, RMSD, RMSD with Haebara and `removal="all"`). Removal orders agree exactly
    (robust z `p02, d01, g01`; RMSD `g01, p02, d01`; displacement `d01, g01`);
    `max |Δ(A, B)| = 1.0e-11`, per-item quantities `4.8e-12`, robust z `3.4e-10`.
  Tolerances: $(A, B)$ `1e-9`, criterion rel `1e-7`, per-item quantities `1e-9`, robust z
  `1e-8`. **Checked only independently** (unit tests in `tests/test_screening.py`): the
  location of 4PL and nominal items ($b^* = A\,b + B$ for every kernel), the RMSD against a direct
  evaluation of the moved source curve, exact recovery of $(A, B)$ on drift-free items, the removal of
  planted drifts among slightly perturbed items, the NaN robust z of Rasch slope ratios, the `items=`
  subset and `stack_screening_tables()`. The thresholds are conventions (DESIGN §22); V50 checks
  that the rules are computed as specified, not that the thresholds are good.
- **Classification accuracy and consistency (V52, #107)**: DESIGN §18.4 in
  `tests/test_r_classification.py` (slow tier; generator `validation/r/classification_reference.R`
  → `tests/reference/v52_classification.json`, mirt 1.48, cacIRT 1.4, 61 points on $[-6, 6]$).
  Each case's parameters go into a flexpyirt `FitResult` with every parameter fixed; mirt's EAP
  scores are stored for the P approach. Cases: `threepl` (3PL, $J=20$, $N=3000$, generating
  parameters fixed in mirt because a 3PL fit of this size did not converge), `grm` (GRM $K=4$,
  $J=10$, $N=2000$, mirt estimates) and `twogroup` (2PL $J=15$, $N=1500$ per group, all items
  invariant, focal mean and variance free). Runs: Lee with summed-score cuts 12, (8, 14),
  (7.5, 13.2) and with $\theta$ cuts (−0.5, 0.8) converted by $\tau$; Rudner with $\theta$ cuts
  0.3, (−0.5, 0.8) and with summed-score cuts (8, 14) converted by $\tau^{-1}$ (`uniroot` in R);
  each with the D approach (fitted nodes and weights) and the P approach (mirt's EAP scores). Two
  references per run:
  - **cacIRT** (Lathrop, 2015): `class.Lee()` for the 3PL, `Lee.poly.D()` / `Lee.poly.P()` for
    the GRM, and `Rud.D()` / `Rud.P()` with the SE $1/\sqrt{I(\theta)}$ from mirt's
    `testinfo()`: "Simultaneous" (overall) and "Marginal" (per cut) accuracy and consistency and
    the conditional values. `class.Rud()` is not used: cacIRT's `iif()` writes the 3PL
    information with $(1-c^2)$ where Birnbaum's formula has $(1-c)^2$, so its SE is wrong
    whenever $c>0$ (it is right for the 2PL). Largest differences: exact functions `1.2e-15`
    (D) and `2.4e-15` (P); `Lee.poly.D()` `3.9e-12`, because cacIRT clips the category
    probabilities to $[10^{-4}, 1-10^{-4}]$ before its recursion. cacIRT's `class.Lee()` puts a
    true score equal to a cut below it in the D approach (`cut(right = TRUE)`) and above it in
    the P approach; flexpyirt puts it above in both (no case hits a tie).
  - **Recomputation in R** from mirt's `probtrace()`, `expected.test()` and `testinfo()` with a
    Lord–Wingersky recursion written in the script: the tables $A$ and $B$, kappa, the per-cut
    false positive / negative rates and the per-category indices (none of which cacIRT has), and
    the conditional values. The script asserts that it reproduces cacIRT's exact functions to
    $10^{-12}$. Largest differences: D `2.0e-14`, P `4.4e-15`; flexpyirt's EAP scores against
    mirt's `7.8e-15`. Tolerances $10^{-12}$ (D, P, EAP) and $10^{-10}$ against `Lee.poly.D()`.
  - **Without R** (`tests/test_classification.py`): brute-force enumeration of all 72 response
    patterns of a mixed 2PL + 3PL + GRM $K=3$ + GPCM $K=3$ test with the item probabilities
    written out in NumPy (tables, conditional values, kappa; `1e-14`), Rudner against
    `scipy.stats.norm` with `test_information()`, identities between the indices (tables sum to
    1, equal observed margins, accuracy + false positive + false negative = 1 per cut), the
    scale conversions against `expected_score()`, multiple groups and the errors (fast tier).
    Slow tier: a Monte Carlo simulation of two parallel administrations ($N=200\,000$,
    $\theta\sim N(0,1)$) agrees with the D approach on a 2401-node grid within 4.5 Monte Carlo
    SEs for accuracy, consistency and the accuracy table, for Lee and Rudner.
  - **Discretization**: on the default 61-node grid the D approach's accuracy differs from the
    continuous-latent value (2401 nodes) by up to `7.6e-3` (Lee, 5-item mixed test) and `2.5e-3`
    (Rudner); consistency and kappa by `1e-9`. This is the jump of the conditional accuracy
    where the true category changes (DESIGN §18.4), not an error of the implementation; cacIRT
    gives the same value on the same grid.
  - **Not validated**: `sirt::class.accuracy.rasch` (Rasch, cuts on $\theta$) was not used,
    since cacIRT covers the same indices; latent distributions other than `Normal` (the code
    path is the same weights; not compared with R).
- **Bifactor models (V32, M7)**: two simulated cases in `tests/test_mirt_m7_bifactor.py` (plain
  EM and SQUAREM; generator `validation/r/m7_bifactor_reference.R` → `tests/reference/v32_bifactor.json`,
  mirt 1.46.1 `bfactor()`, `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`,
  `SE.type = "Oakes"`, 31 points per dimension on $[-6, 6]$, i.e. one $31^2$ grid per specific
  factor). mirt's `fscores()` has no bifactor path and integrates over the full four-dimensional
  product grid, which equals the factorized posterior on the same one-dimensional grid; EAPs are
  therefore compared at 15 points per dimension ($15^4$ nodes in mirt) with every parameter fixed at
  mirt's estimates. In both cases the reduced log-likelihood at mirt's estimates equals mirt's to
  $10^{-15}$ (relative), EM and SQUAREM are monotone, and Oakes agrees with the Hessian to
  $3\times10^{-16}$ (covariance entries):
  - **V32a (`bifactor_2pl`, 2PL, $J=15, N=2000$, `s1 = q01-q04`, `s2 = q05-q08`, `s3 = q09-q12`,
    `q13-q15` general only)**: `loglik` rel `2.2e-16`, item parameters `1.9e-7` (EM, 498 iterations;
    SQUAREM `5.3e-9`, 80 iterations), Oakes SE rel `3.5e-7` (SQUAREM `8.9e-9`), EAP $\theta$ `4.9e-14` /
    SD `8.7e-15`.
  - **V32b (`bifactor_grm`, GRM $K=4$, $J=12, N=2000$, three testlets of four items)**: `loglik` rel
    `8.9e-16`, item parameters `1.9e-8` (EM, 188 iterations; SQUAREM `2.5e-9`, 29 iterations), Oakes
    SE rel `2.5e-8` (SQUAREM `3.7e-9`), EAP $\theta$ `4.9e-14` / SD `7.9e-15`.
  - The unit tests (`tests/test_m7_bifactor.py`) check the reduced likelihood, expected counts and
    EAP against brute-force integration over the full $(1+S)$-dimensional product grid (to
    $10^{-12}$ or better, with missing data, a GRM item, 3PL items and general-only items), and a
    one-specific-factor bifactor model against the validated 2D path
    (`with_factors(..., correlated=False)`; log-likelihood to $10^{-12}$).
- **Two-tier models (V33, M7)**: two simulated cases in `tests/test_mirt_m7_two_tier.py` (plain
  EM and SQUAREM; generator `validation/r/m7_two_tier_reference.R` → `tests/reference/v33_two_tier.json`,
  mirt 1.48 `bfactor(data, model, model2 = )`, `accelerate = "none"`, `TOL = 1e-10`,
  `SE.type = "Oakes"`, 15 points per dimension on $[-6, 6]$, i.e. one $15^3$ grid per specific
  factor). As in the 3D case of V14, the M-step optimizer is `BFGS` with
  `control = list(reltol = 1e-13, maxit = 500L)`, because mirt's `NR` uses numerical Hessians for
  `GroupPars` and is very slow on 3,375 nodes. The primary correlation is mirt's `COV_21` (both
  variances are fixed at 1). mirt's `fscores()` integrates over the full product grid, which equals
  the factorized posterior on the same one-dimensional grid; EAPs are compared with every parameter
  fixed at mirt's estimates. In both cases the reduced log-likelihood at mirt's estimates equals
  mirt's to $2.1\times10^{-15}$ (relative), `flexpyirt.loglik >= fixed_at_mirt.loglik` holds, EM
  and SQUAREM are monotone, and Oakes agrees with the Hessian to $6.2\times10^{-17}$ (covariance
  entries):
  - **V33a (`two_tier_2pl`, 2PL, $J=16, N=2000$, `F1 = q01-q08`, `F2 = q09-q16`, $\rho=0.5$,
    `s1 = q01-q04`, `s2 = q09-q12`, `s3 = q05, q06, q13, q14`; four items primary only)**: `loglik`
    rel `2.1e-15`, item parameters `3.0e-7` (EM, 192 iterations; SQUAREM `3.1e-7`, 33 iterations),
    `cor_12` `2.2e-8` (SQUAREM `1.3e-8`), item Oakes SE rel `4.4e-7` (SQUAREM `4.6e-7`), `cor_12_se`
    rel `7.3e-6`, EAP $\theta$ `6.9e-15` / SD `4.0e-15` ($9^5$ nodes in mirt).
  - **V33b (`two_tier_grm`, GRM $K=4$, $J=12, N=2000$, `F1 = g01-g06`, `F2 = g06-g12` with `g06`
    cross-loading, $\rho=0.4$, `s1 = g01-g04`, `s2 = g07-g10`)**: `loglik` rel `1.1e-15`, item
    parameters `7.8e-9` (EM, 192 iterations; SQUAREM `1.6e-8`, 30 iterations), `cor_12` `6.3e-9`
    (SQUAREM `3.9e-9`), item Oakes SE rel `1.0e-7` (SQUAREM `1.1e-7`), `cor_12_se` rel `1.6e-6`, EAP
    $\theta$ `7.1e-15` / SD `3.4e-15` ($15^4$ nodes in mirt).
  - The unit tests (`tests/test_m7_two_tier.py`) check the reduced likelihood, expected counts and
    EAP against brute-force integration over the full $(P+S)$-dimensional product grid (to
    $10^{-12}$ or better, with missing data, a GRM item, a cross-loading item and items without a
    specific factor), a one-primary-factor two-tier model against the bifactor path, and a
    one-specific-factor model against the validated 3D path (`with_factors()` with the specific
    factor's correlations fixed at 0; log-likelihood to $10^{-12}$).
- **Summed-score distribution kernel (V36, M7)**: `summed_score_distribution()` (DESIGN §18.1) in
  `tests/test_r_m7_sumscore.py` (fast tier; generator `validation/r/m7_sumscore_reference.R` →
  `tests/reference/v36_sumscore.json`, poibin 1.6, mirt 1.48).
  - **Dichotomous items (Poisson-binomial)**: five probability vectors (`uniform_10`: $J=10$,
    $p\sim U(0.05, 0.95)$; `twopl_50`: 2PL at $\theta=0.4$; `extreme_200`: 2PL at $\theta=-3$;
    `rare_300`: $p\sim U(0.001, 0.02)$; `equal_40`: $p=0.3$). Largest absolute differences:
    `"recursion"` vs poibin's recursive formula (cdf) `2.9e-15` and vs its DFT-CF pmf `5.8e-16`;
    `"fft"` vs the DFT-CF pmf `6.1e-16`; `"normal"` vs `method = "NA"` `1.2e-15`;
    `"refined_normal"` vs `"RNA"` `1.3e-15`; `"poisson"` vs `dpois` `8.5e-16` (tolerance
    $10^{-13}$ absolute; `"poisson"` $10^{-11}$ relative). poibin's own exact values come from a
    cdf or from DFT-CF, so they check absolute accuracy only; relative accuracy in the tails is
    checked by enumeration and the binomial special case in the unit tests.
  - **Polytomous items**: mirt's summed-score table for a GRM ($K=4$, $J=10$, $N=1500$) and for
    five 2PL plus five GRM items. The reference stores mirt's category probabilities on the 61
    nodes (`probtrace`) and the weights, so only the kernel is under test:
    $N\sum_qw_qL(s\mid\theta_q)$ equals mirt's `expected` column to `3.1e-15` (relative), and the
    EAP and posterior SD of $\theta$ given the summed score built from the kernel equal mirt's to
    `5.3e-15` / `3.1e-15`.
  - **S-$X^2$ (V15)**: `_itemfit.lord_wingersky` now calls the kernel; the V15 agreement tests
    pass with unchanged references and tolerances.
  - **Unit tests** (`tests/test_m7_sumscore.py`): enumeration of all response patterns for mixed
    $K\in\{2,3,4\}$ (relative $10^{-13}$, both exact methods at $5\times10^{-16}$ absolute), the
    binomial special case, the log-space recursion at $P=10^{-4000}$ (2000 items), `jit` / `vmap`
    / `grad` for every method, and the gradient identity
    $\partial P(S=s)/\partial p_j=P_{-j}(s-1)-P_{-j}(s)$.
  - **Accuracy and speed of the two exact methods** (61 nodes, jitted, this validation machine's
    CPU, milliseconds per call): $J=50, K=2$: recursion 0.10, log-space recursion 2.7, FFT 0.51;
    $J=200, K=2$: 1.0 / 49 / 6.8; $J=1000, K=2$: 57 / 1200 / 174; $J=100, K=5$: 2.9 / 178 / 9.7.
    The FFT's largest absolute error against the recursion is $3\times10^{-16}$–$1.1\times10^{-15}$
    in every case, while the smallest probabilities are $10^{-31}$–$10^{-308}$: the FFT has no
    correct digits there. In this implementation the recursion is both the more accurate and the
    faster exact method (the characteristic function itself costs $O(JS_{\max})$), so it stays
    the default and the FFT is offered for comparison.
- **Information, expected score, reliability and summed-score EAP (V37, M7)**: DESIGN §18.2 in
  `tests/test_mirt_m7_information.py` (slow tier, about 30 s; generator
  `validation/r/m7_information_reference.R` → `tests/reference/v37_information.json`, mirt 1.48,
  61 points on $[-6, 6]$). mirt fits every model (`TOL = 1e-8`, converged); its estimates go into
  a flexpyirt `FitResult` with every parameter fixed (`table=`, `free = False`), so only the
  statistics are compared. Cases: `twopl` ($J=12$, $N=2000$), `twopl_missing` ($N=800$, 8% MCAR),
  `threepl` ($J=12$, $N=5000$), `grm` and `gpcm` ($K=4$, $J=8$, $N=2000$), `nominal` ($K=4$,
  $J=6$, $N=3000$), `mixed` (4 2PL, 3 3PL, 3 GRM $K=4$, 2 GPCM $K=3$, 2 nominal $K=3$; $N=5000$)
  and `twogroup` (6 2PL + 4 GRM $K=4$, all items invariant, $N=1500$ per group; focal
  $\hat\mu=0.480$, $\hat\sigma^2=1.590$). Largest differences over all cases:
  - **`iteminfo()` / `testinfo()`** on $\theta\in\{-6,-4,-3.5,\dots,4,6\}$: item information
    `1.4e-14` absolute (relative `4.5e-9`, at nominal items where the information is about
    $10^{-6}$; mirt evaluates $\sum_k[(P'_k)^2/P_k-P''_k]$, which cancels there); test
    information `8.3e-13` relative. Tolerance $10^{-9}$ relative plus $10^{-12}$ absolute.
  - **`expected.item()` / `expected.test()`**: `7.5e-15` absolute / `2.1e-14` relative (same
    tolerance).
  - **Marginal reliability**: against `marginal_rxx()` recomputed with
    `integrate(rel.tol = 1e-12)` `1.4e-15`; against `marginal_rxx()` itself (R's default
    tolerance, about $1.2\times10^{-4}$ relative) `4.5e-11` (tolerances $10^{-10}$ and $10^{-8}$
    absolute). For the two-group model the reference is `marginal_rxx()` of the standardized
    equivalent single-group model ($a^*=a\sigma$, $d^*=d+a\mu$, $N(0,1)$): `1.0e-15` (tight) and
    `1.4e-11` (default) over both groups; the direct `integrate()` of
    $\sigma^2I/(\sigma^2I+1)\,\phi(\theta;\mu,\sigma^2)$ with mirt's `testinfo()` agrees to
    `1.0e-15` as well. mirt's own formula applied to the focal group
    (`marginal_rxx(extract.group(mg, "focal"))`) gives 0.7288 where the invariant definition
    gives 0.8337; this is the documented difference of definition (DESIGN §18.2), not an
    accuracy difference, and the test asserts that the two differ.
  - **`empirical_rxx()`** of `fscores(method = "EAP", full.scores.SE = TRUE)`, including the case
    with missing responses and each group of the two-group model: `4.4e-16` (tolerance
    $10^{-9}$).
  - **`fscores(method = "EAPsum", full.scores = FALSE)`**: EAP `6.2e-15`, posterior SD `9.4e-16`
    (tolerance $10^{-9}$ absolute); `probability` $\times N$ against `expected` `7.8e-15`
    relative (tolerance $10^{-9}$).
  - **`fscores(method = "EAPsum", full.scores = TRUE)`** for every unique response pattern: EAP
    `6.2e-15`, SD `9.4e-16`. In `twopl_missing`, 453 of the 660 unique patterns are incomplete:
    mirt returns `NA` for exactly those and flexpyirt NaN (mirt refuses the
    `full.scores = FALSE` table for data with missing responses, so that case has no table
    reference).
  - **Not validated, raises `SpecificationError`**: reliability, the summed-score table and
    EAPsum for multidimensional models (their information and expected scores are V43);
    reliability, the summed-score table and EAPsum with `EmpiricalHistogram`, `DavidianCurve`
    or `NormalMixture`. The pooled `empirical_rxx()` of a `multipleGroup` fit (stored as
    `empirical_rxx_pooled`) has no flexpyirt counterpart; flexpyirt reports it per group.
  - **Unit tests** (`tests/test_m7_information.py`, fast tier): closed forms for 2PL
    ($a^2PQ$) and 3PL (Birnbaum) at $10^{-12}$, central finite differences of the category
    probabilities for 2PL / 3PL / 4PL / GRM / GPCM / nominal at $10^{-8}$, expected scores from
    the category probabilities, the summed-score table against enumeration of all 288 response
    patterns of a six-item mixed test at $10^{-12}$, the law of total expectation, invariance of
    the marginal reliability under a linear change of the latent scale ($10^{-13}$),
    reliability bounds and closeness of the marginal and empirical values on simulated data,
    and the error paths.
- **Multidimensional information matrix, directional information and expected score (V43,
  M7)**: DESIGN §18.3 in `tests/test_mirt_m7_information_multidim.py` (slow tier, about 40 s;
  generator `validation/r/m7_information_multidim_reference.R` →
  `tests/reference/v43_information_multidim.json`, mirt 1.46.1). Nothing is estimated: each case
  sets chosen item parameters with `pars = "values"` and builds the mirt object with
  `TOL = NaN` (`mirt()` for the confirmatory models, `bfactor()` / `bfactor(model2 = )` for the
  bifactor and two-tier models), and flexpyirt gets the same values with every parameter fixed.
  Cases: `cfa2_mixed` (10 items: 2PL, 3PL, 4PL with $u<1$, GRM $K=3,4$, GPCM $K=3,4$, nominal
  $K=3$; four items load on both factors), `cfa3` (9 items, 2PL, 3PL, GRM, GPCM; two
  cross-loadings), `bifactor` (12 items, 2PL + GRM $K=3$, general and three specific factors)
  and `two_tier` (8 items, 2PL + GRM $K=3$, two correlated primary factors with one
  cross-loading and two specific factors). Each has 15 points: 12 uniform on $[-3,3]^D$, all
  $-5$, alternating $\pm5$, and the origin; and 4–5 directions given as angles with
  $\sum_m\cos^2\alpha_m=1$, including the axes, the diagonal and directions with a negative
  cosine. The generator also asserts that mirt's `testinfo(degrees = )` equals
  $\mathbf u^\top(\sum_j\mathbf I_j)\mathbf u$ of its own `multidim_matrix = TRUE` matrices
  ($10^{-10}$). Largest differences over all cases:
  - **Item information matrices** (`iteminfo(multidim_matrix = TRUE)`): `1.1e-15` absolute,
    `1.0e-12` relative (at entries of size about $10^{-4}$ at the extreme points); the test
    matrix (their sum) `1.8e-15` absolute.
  - **Directional item and test information** (`iteminfo` / `testinfo(degrees = )`, with
    `direction = cos(degrees)`): item `1.0e-12` relative, test `5.8e-14` relative.
  - **Composite SE** $\sqrt{\mathbf u^\top\mathbf I^{-1}\mathbf u}$ against the inverse of the
    sum of mirt's matrices (`solve()` in R; mirt's `plot(type = "SE")` shows $1/\sqrt{I_{\mathbf u}}$ instead, DESIGN §18.3): `2.8e-14` relative.
  - **`expected.item()` / `expected.test()`**: `4.8e-14` absolute / `4.7e-15` relative.
  Tolerance for all: $10^{-10}$ relative plus $10^{-13}$ absolute (for entries that are 0 because
  a slope is fixed at 0).
  - **Unit tests** (`tests/test_m7_information_multidim.py`; the simple-structure and
    multiple-group tests are in the slow tier): a two-factor simple-structure model equals the two
    unidimensional sub-tests along the axes (item and test information, composite SE, expected
    scores; $10^{-12}$) and its matrices are block diagonal; matrices are exactly symmetric, PSD and
    of rank 1 for the built-in families; the 2PL closed form $P(1-P)\mathbf a\mathbf a^\top$
    ($10^{-12}$); directional information $=\mathbf u^\top\mathbf I\mathbf u$, invariance under
    scaling and sign of the direction, the composite SE against a direct inverse and the bound
    $\mathrm{SE}_{\mathbf u}\ge I_{\mathbf u}^{-1/2}$; infinite SE for a numerically singular matrix;
    in a bifactor model each item's matrix is 0 outside the general and own specific factors; a
    multiple-group model uses each group's parameters; unidimensional `information_matrix` is
    the scalar information; the `theta` layouts (array, DataFrame by factor name, one point) and
    the error paths.
- **The numbers behind the plots (V48, #103)**: DESIGN §21 in `tests/test_mirt_v48_plots.py`
  (slow tier, about 20 s; generator `validation/r/v48_plots_reference.R` →
  `tests/reference/v48_plots.json`, mirt 1.48, TAM 4.3-25, 61 points on $[-6, 6]$). mirt fits
  every model (`TOL = 1e-8`, converged) and its estimates go into a `FitResult` with every
  parameter fixed, as in V37. The data are stored row by row (unique patterns plus each row's
  pattern) because the bins depend on the order of the respondents. Cases: `twopl` ($J=10$,
  $N=1003$, so the remainder 3 puts one extra respondent in the first bin and two in the last),
  `twopl_missing` ($N=1200$, 10% MCAR, bins per item over the respondents who answered it),
  `grm` ($K=4$, $J=6$, $N=1500$), `mixed` (3 2PL, 3 3PL, 2 GPCM $K=4$, 2 nominal $K=3$;
  $N=3000$), `twogroup` (5 2PL + 3 GRM $K=4$, all items invariant, $N=805$ per group, focal mean
  and variance free) and `gpcm_tam` (TAM's own GPCM fit). Largest differences over all cases:
  - **EAP scores** (the input of the bins) against `fscores(method = "EAP")`: `7.1e-15`
    (tolerance $10^{-9}$).
  - **`empirical_item_curve()`** against `itemfit(fit_stats = "X2", return.tables = TRUE,
    group.bins = 10, mincell.X2 = 0, Theta = eap)`, item by item (mirt returns one item's tables
    per call; `mincell.X2 = 0` turns its cell collapsing off; a `multipleGroup` fit is refused,
    so each group's `extract.group()` is called with that group's rows of `Theta`, which is what
    mirt's own per-group `itemfit()` does): the bin sizes equal mirt's row sums exactly;
    observed proportions are identical (`0`); expected probabilities `4.6e-15` (tolerance
    $10^{-9}$); bin means against mirt's labels, which are rounded to 4 decimals, `5.0e-5`
    (the rounding; tolerance $5\times10^{-5}$). The expected tables are $N\,P(\bar\theta_b)$, so
    they also check the bin means to full precision.
  - **`item_probabilities()`** against `probtrace()` on $\theta\in\{-6,-4,-3.5,\dots,4,6\}$:
    `2.9e-15` (tolerance $10^{-12}$).
  - **`wright_map_table()` item locations** against `uniroot(tol = 1e-13)` of
    $\sum_{c\ge k}$`probtrace()`$-1/2$ on $[-20, 20]$: `2.1e-14`; against
    `coef(IRTpars = TRUE)` $b$ (2PL) and $b_k$ (GRM): `1.1e-14` (tolerance $10^{-9}$). For the
    3PL items the threshold is below $b$, as it must be. Against TAM's `tam.threshold()` at TAM's
    own GPCM estimates (slopes and intercepts read from `B` and `AXsi`): `8.4e-5`, TAM's bisection
    stops when the interval is below $10^{-4}$ (tolerance $10^{-4}$).
  - **Not validated**: mirt's $X^2$ / $G^2$ statistics and cell collapsing, and the
    Clopper–Pearson interval of `empirical.plot` (not computed); the figures themselves.
  - **Unit and smoke tests** (`tests/test_plotting.py`, fast tier): mirt's bin-size rule, a
    brute-force recomputation of the bins with missing responses, closed-form thresholds (2PL
    $-d/a$, GRM $-d_k/a$, a 3PL item with and without a crossing), two groups with DIF, the
    error paths; every plot function on the Agg back end with the plotted data equal to the
    DataFrames; `MissingDependencyError` when matplotlib cannot be imported. CI also runs
    `scripts/check_plotting_without_matplotlib.py` in an environment without matplotlib.
- **DIF screening, Wald DIF tests and effect sizes (V49, #104)**: DESIGN §16.22 in
  `tests/test_mirt_m5_dif_screen.py` (slow tier, about 7 min; generator
  `validation/r/m5_dif_screen_reference.R` → `tests/reference/v49_dif_screen.json`, mirt 1.48;
  `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`, 81 points on $[-8,8]$ for every fit and
  refit; set `V49_CACHE=<file.rds>` to keep the long `DIF()` runs between runs of the generator).
  Data: two groups of 1200 (8 2PL items and 4 graded items $K=3$; DIF in q02's slope, q04's and
  q07's intercepts and q09's intercepts; focal $N(0.4, 1.3)$) and three groups of 800 (8 2PL items,
  intercept DIF in q03 for g3).
  - **`"all_others"`** against `DIF(<fully invariant>, scheme = "drop", p.adjust = "BH")` for all
    parameters and for intercepts only (two and three groups): $X^2$ to $1.5\times10^{-11}$, `df`
    exact, flagged sets equal.
  - **Sequential strategies** against `DIF(scheme = "drop_sequential" / "add_sequential",
    seq_stat = 0.05, p.adjust = "BH")` with `max_run` 2, 3 and `Inf` (our `max_iter` = `max_run` − 1):
    flagged sets equal after every number of rounds, the flagged items' final tests (mirt's output)
    $X^2$ to $1.5\times10^{-11}$, and the final model's log-likelihood
    (`return_seq_model = TRUE`) to $1.5\times10^{-15}$ relative. In these data the flags are the
    same from round 1 on (both strategies converge in two rounds); the iteration itself is unit-tested
    (`tests/test_m5_dif_screen.py`). mirt's sequential loop indexes item names by position within
    `items2test`, so the generator tests a prefix `1:k` (the anchors are the last items).
  - **Wald** against `DIF(Wald = TRUE)` on the anchored model with Oakes SEs (`SE.type = "Oakes"`),
    both fitted independently: $W$ to $2.7\times10^{-7}$ relative, `p` / `adj_p` (Holm) to
    $1.2\times10^{-7}$ relative.
  - **Effect sizes** at mirt's estimates of the partially invariant model (q02, q04, q07, q09 free)
    and the invariant model, put into fixed `FitResult`s on 201 points on $[-6,6]$ (DRF's
    `quadpts`, `theta_lim` and `RMSD_DIF()`'s grid): signed / unsigned differences (focal and
    reference densities) and DTF against `mirt:::calc_DRFs(best_fitting = TRUE)` to
    $1.1\times10^{-15}$; EAP scores to $6.7\times10^{-15}$; ESSD and ETSSD against `empirical_ES()`
    (with `Theta.focal` the EAPs on the same grid) to $2.2\times10^{-15}$; RMSD of both groups and
    both models against `RMSD_DIF(probfun = FALSE)` to $9.7\times10^{-16}$. Tolerances: $X^2$
    $10^{-8}$, $p$ $10^{-3}$ relative (mirt's `p` is `1 - pchisq()`, imprecise for tiny $p$),
    log-likelihood $10^{-8}$ relative, $W$ $10^{-5}$ relative, effect sizes $10^{-12}$.
  - **mirt differences**: `DRF(den.type = "focal" / "reference")` stops in mirt 1.48
    (`add_std.DRF()` refers to an undefined `VAR`), so the generator calls `calc_DRFs()`, which
    computes `DRF()`'s point estimates. mirt's `DRF()` default density (`best_fitting = FALSE`) is
    the posterior counts of the data, not reproduced (DESIGN §16.22). For the sequential schemes
    mirt reports only the flagged items; `DIFScreenResult.table` has every tested item.
- **Robust standard errors (V35, M7)**: `fit(se="crossprod" | "sandwich")` (DESIGN §17.5) against
  mirt 1.48 `SE.type = "crossprod"` / `"sandwich"`. The generator stores mirt's parameter table
  (`mod2values`) and the full `vcov` matrices, each row labelled by the first `parnum` of its
  parameter, so the tests rebuild mirt's solution and compare whole matrices.
  **Cases** (`validation/r/m7_robust_se_reference.R`, `tests/reference/v35_*.json`): a 2PL fitted
  to 3PL data with a skewed trait and 5% MCAR ($J=12$, $N=2000$; the model is wrong on purpose,
  and the sandwich differs from the Oakes covariance by up to 0.49 in the scaled measure below);
  4 3PL + 3 GRM(4) + 3 GPCM(3) + 2 nominal(3) items ($N=5000$); a 2PL MAP fit with
  $a\sim N(1.2, 0.5)$, $d\sim N(0, 2)$ and $N=300$; two groups with six anchors and a free focal
  mean and variance (81 points on $[-8,8]$); FIPC with five fixed items, a free latent mean and
  variance and equal slopes on four items; two correlated factors with a cross-loading ($31^2$
  nodes); three correlated factors ($15^3$ nodes); EH under FIPC.
  **At mirt's solution** (flexpyirt's problem compiled with mirt's estimates; the measure is
  $\max_{ij}\lvert v_{ij}-v^{\text{mirt}}_{ij}\rvert/\sqrt{v^{\text{mirt}}_{ii}v^{\text{mirt}}_{jj}}$
  over the whole matrix): the log-likelihood agrees to $\le3.6\times10^{-15}$ (relative), which
  confirms the parameter mapping; the cross-product covariance to $\le1.3\times10^{-11}$
  (2PL $8.9\times10^{-15}$, mixed $4.9\times10^{-13}$, MAP $2.6\times10^{-15}$, two groups
  $1.3\times10^{-11}$, FIPC $9.9\times10^{-15}$, two factors $6.2\times10^{-15}$, three factors
  $2.0\times10^{-14}$); the sandwich to $\le2.7\times10^{-8}$ in the six cases with NR M-steps in mirt
  ($2.3\times10^{-10}$, $1.4\times10^{-9}$, $1.1\times10^{-10}$, $2.7\times10^{-8}$,
  $1.1\times10^{-8}$, $1.6\times10^{-9}$) and to $1.4\times10^{-5}$ for three factors, where
  the remainder is mirt's Oakes Hessian (finite differences). Tolerances $10^{-9}$ and $10^{-6}$
  ($10^{-4}$ for the three-factor sandwich; see below).
  **End to end** (`fit()` from flexpyirt's own starting values, `BAEM(tol=1e-9)`): free parameters
  within $4.1\times10^{-8}$ of mirt's and standard errors within $4.6\times10^{-8}$ (relative)
  for both types in the six cases with NR M-steps in mirt; three factors: $5.0\times10^{-7}$ and
  $6.6\times10^{-6}$. Tolerances $10^{-6}$ and $10^{-5}$. mirt fits the three-factor case with
  BFGS (as in V14; NR is very slow on the $15^3$ grid) and stops with a score of
  $5.6\times10^{-6}$ at its estimates, against $\le2.9\times10^{-7}$ with NR, so that case is
  checked with tolerances 100 times wider ($10^{-4}$ for the sandwich at mirt's solution and
  for the parameters, $10^{-3}$ for the standard errors).
  **Lower asymptotes.** mirt's `vcov` is for $\operatorname{logit}g$; the tests transform mirt's
  matrix with the Jacobian $g(1-g)$.
  **Priors.** mirt adds $-\nabla^2\log\pi$ to the cross-product (`SE.simple`:
  `Igrad + Iprior`), as flexpyirt does. Only normal priors are compared: mirt's Hessians of
  `lnorm` and `expbeta` priors are wrong (V7), and those priors are covered by the unit tests
  (the difference between the matrices with and without priors is the autodiff Hessian of the
  log prior).
  **Empirical histogram.** mirt's cross-product holds the histogram fixed, like flexpyirt's, and
  is compared directly at mirt's item estimates and histogram: $6.2\times10^{-15}$. mirt's `"sandwich"` uses
  its Oakes Hessian, which for EH is not the Hessian with the histogram held fixed (V6): its
  matrix differs from flexpyirt's by 0.049 (standard errors by up to 2.4%). The sandwich is therefore compared with
  $V_R V_C^{-1} V_R$ assembled from mirt's Richardson covariance $V_R$ (the fixed-histogram
  Hessian, the definition of DESIGN §15.35) and mirt's cross-product covariance $V_C$: $1.4\times10^{-8}$
  (Richardson is a finite-difference Hessian; flexpyirt's Oakes covariance against $V_R$:
  $7.1\times10^{-9}$). Tolerance $10^{-6}$. The EH reference uses `TOL = 5e-7` in mirt (as
  V6: since 1.49 the histogram must settle too), which does not matter for a comparison
  at mirt's own estimates and histogram; there is no end-to-end comparison for EH, for the
  reasons given in V6.
  **`"sandwich.Louis"`.** The same estimator with the bread computed by Louis' formula. Where no
  latent parameter is free (2PL, mixed, MAP) mirt's matrix equals its `"sandwich"` one (flexpyirt
  agrees with both to $\le8.8\times10^{-10}$). Where a latent mean, variance or correlation is
  free (two groups, FIPC, two factors) mirt's Louis bread is wrong (`SE.type = "Louis"` itself
  returns no matrix there) and `"sandwich.Louis"` is off by 1.0 to 7.0 in the scaled measure. It
  is not a distinct estimator and is not offered. Tracked in #370.
  **Not covered.** `DavidianCurve` and `NormalMixture`: mirt computes neither type for them, so
  flexpyirt raises `SpecificationError`. Bifactor and two-tier models raise `SpecificationError` as well (mirt supports them; the
  score kernel does not use the dimension reduction yet). Multiple-group multidimensional models, 4PL, PCM and
  Rasch items go through the same code but have no V35 case of their own. Sampling-weighted and
  cluster-robust versions are V57.
  Tests: `tests/test_mirt_m7_robust_se.py`. Unit tests (`tests/test_m7_robust_se.py`): the
  chunked scores against a dense forward-mode Jacobian for any chunk size (missing data, mixed
  formats with priors, two groups with shared parameters, two factors, EH), $\sum_p c_ps_p$
  against the gradient, $B=H$ within sampling error for a correct model with $N=20{,}000$
  (standard errors within 3%), the sandwich equal to the Oakes covariance when $B=H$ is forced,
  doubled rows halving the covariance, `b_se` and `link()` reading the chosen covariance, JSON
  round trip, and the rejected cases.

- **Sampling weights (V34, M7)**: mirt's `survey.weights` (mirt 1.48, `optimizer = "NR"`,
  `TOL = 1e-10`, `SE.type = "Oakes"`); the reference files store the raw rows with one weight per
  row, so the weighted pattern compression is part of what is compared. V34a: simulated 2PL
  ($J=10$, $N=1000$), log-normal weights related to the sum score, not normalized
  ($\sum w=1541.7$), five rows with weight 0. V34b: Science GRM ($N=392$), uniform weights
  normalized to sum to $N$. V34c: two groups of 800, anchors q01–q05, focal mean and variance
  free, 5% MCAR missing, gamma weights with different totals in the two groups (81 points on
  $[-8,8]$). V34d: FIPC (q01–q05 fixed, latent mean and variance free, 81 points), log-normal
  weights normalized to $N$. V34e: bifactor 2PL (`bfactor()`, $J=9$, three specific factors of
  three items, $N=1000$, 21 points per dimension on $[-6,6]$), log-normal weights not normalized
  ($\sum w=1467.6$): log-likelihood $4.7\times10^{-16}$ (relative), parameters
  $9.5\times10^{-7}$, Oakes and Hessian SEs $2.2\times10^{-6}$ (relative), AIC and BIC
  $3.8\times10^{-11}$. Measured differences of V34a–d (plain EM / SQUAREM, at most): log-likelihood
  $1.8\times10^{-15}$ (relative), parameters $7.6\times10^{-8}$, Oakes SEs $1.1\times10^{-7}$
  (relative), flexpyirt Hessian SEs vs mirt Oakes $1.1\times10^{-7}$ (relative), AIC and BIC
  $5.1\times10^{-11}$; all within the common tolerances. mirt's BIC uses the sum of the weights as
  $N$ (so does flexpyirt, DESIGN §17.4); V34a, whose weights do not sum to the number of rows,
  checks this. Every reference fit differs from the unweighted fit of the same data
  (log-likelihoods differ by more than $10^{-3}$ and parameters by more than $10^{-3}$), so
  ignoring the weights would fail the tests. **Not validated against R**: integer weights against
  row replication (2PL with missing data; two-group GRM with plain EM and SQUAREM; FIPC with an
  empirical histogram; MAP; a bifactor and a two-tier model), zero-weight rows against dropped rows, and rescaled weights are
  checked as identities in `tests/test_m7_weights.py`. The Oakes / Hessian SEs agree with mirt's
  but are not valid variance estimates under sampling weights (DESIGN §17.4); item fit, M2,
  local dependence, JSI, DIF and model-based parallel analysis raise an error for a weighted fit.
  Tests: `tests/test_mirt_m7_weights.py`. Reference generator:
  `validation/r/m7_weights_reference.R`.
- **Model comparison and simulation of responses (V54, #109; DESIGN §24)**:
  - **`compare_fits()` against `anova()`**: every model is fitted by mirt (`optimizer = "NR"`,
    `accelerate = "none"`, `TOL = 1e-10`) and by flexpyirt (`BAEM(tol=1e-9)`) on the same grid,
    and the whole table is compared: Rasch / 2PL / 3PL on the V11a data (61 points on
    $[-6, 6]$), PCM / GPCM on the V8b data, and the fully invariant two-group 2PL (focal mean and
    variance free) against the model with anchors q01–q05 only and against the model with only
    the last item free across groups (V4 data, 81 points on $[-8, 8]$; $p=0.188$, so the
    $p$-value is checked away from 0). `n_params` equals mirt's `nest` exactly; log-likelihoods
    and the four criteria agree to $5\times10^{-11}$, $X^2$ to $1.4\times10^{-11}$ and $p$ to
    $7\times10^{-13}$ (tolerances $10^{-7}$, $10^{-7}$, $10^{-9}$, absolute). mirt prints
    $p=0$ where $p<10^{-16}$ (`1 - pchisq()`); flexpyirt reports the upper tail.
  - **`simulate_responses()`, deterministic part**: random streams cannot match R's
    (`simdata()` uses R's generator), so the reference fixes the item parameters, $\theta$ and
    the uniform numbers. For 9 items (Rasch, 2PL ×2, 3PL, 4PL, graded $K=3,4$, GPCM $K=4$,
    nominal $K=4$ with free scoring coefficients) at 400 values of $\theta$ (including
    $\pm6$, $\pm3$, 0) and for a two-factor model (2PL, graded $K=3$, 3PL; one cross-loading
    item) at 300 points, flexpyirt's category probabilities equal `probtrace()` to $10^{-12}$
    and the responses obtained in R by $x=\#\{k<K-1: u>F_k\}$ are reproduced exactly.
  - **`simulate_responses()`, distributional part** (Monte Carlo, $|z|<4.5$): category
    proportions and the summed-score distribution of 60 000 simulated respondents (mixed
    Rasch, 2PL, 3PL, 4PL, GRM, GPCM and nominal items, $N(0.3, 1.4)$) and of two groups
    (30 000 and 40 000) agree with the model-implied marginals (81-point Gauss–Hermite
    quadrature of the same kernels and of the Lord–Wingersky recursion, V36); the latent draws
    have the specified covariance (two factors; bifactor with two specific factors, where items
    sharing a specific factor are more correlated); `NormalMixture` and fitted `DavidianCurve`
    draws pass a Kolmogorov–Smirnov test (0.1% level) against the exact CDF; fitted
    `EmpiricalHistogram` draws are grid nodes with frequencies matching the fitted weights.
  - **Recovery**: `fit()` on 20 000 simulated respondents (the mixed-format test) returns every
    item parameter within 4.5 SEs of the generating value, and a two-group fit on 8 000 per
    group recovers the focal mean and variance (0.5, 1.3) within 4.5 SEs. A `FitResult` and a
    `Model` with the fit's estimates produce identical data from the same key, and data are
    reproducible from `key`.
  Tests: `tests/test_mirt_v54_compare_fits.py`, `tests/test_v54_simulate.py`. Reference generator:
  `validation/r/v54_compare_simulate_reference.R`.

- **IRT equating and raw-to-scale tables (V51, #106)**: DESIGN §23 in `tests/test_r_equating.py`
  (generator `validation/r/v51_irt_equating_reference.R` → `tests/reference/v51_irt_equating.json`;
  mirt 1.48, equateIRT 2.5.2, SNSequate 1.3.5, equate 2.0.9). No parameters are estimated: the
  item parameters are chosen in R and stored, the latent distributions are $N(0,1)$ on 61
  equispaced points on $[-6,6]$, and the link is $\theta_Y=A\theta_X+B$ ($A=1.15$, $B=-0.25$
  dichotomous; $A=0.9$, $B=0.3$ polytomous). The fast tier builds the forms from the stored
  parameters and checks the kernels and the conversion rules; the slow tier repeats every
  comparison end to end through `irt_equate()`, `score_distribution()` and `scale_table()` on
  fits fixed at those values. Largest differences:
  - **Dichotomous true score** (20 + 20 items; 12 and 9 3PL items, $\sum c=2.317$ and $1.477$):
    against equateIRT's own Newton solution for the scores inside the range of the curve
    (`score_compute`, whose $|\Delta\theta|<10^{-6}$ stop leaves about $10^{-12}$): equated
    scores `2.4e-12`, $\theta$ `1.2e-12` (tolerance $10^{-9}$). Against SNSequate for every
    score: the Kolen & Brennan interpolation below $\sum c$ and the maximum score `2.4e-15`
    (tolerance $10^{-11}$); inside, `1.2e-4`, the default `uniroot()` tolerance SNSequate uses
    (tolerance $10^{-3}$, a cross-check only).
  - **Dichotomous observed score**: equateIRT's OSE with the same nodes and weights for both
    populations, $w_1=1$, $0$, $0.5$: `5.7e-14` (tolerance $10^{-11}$).
  - **Polytomous and mixed true score** (new: 4 GRM $K=4$ + 6 2PL, maximum 18; old: 3 GPCM
    $K=3$ + 2 GRM $K=4$ + 5 3PL + 3 2PL, maximum 20, $\sum c=0.795$): no R package equates
    polytomous forms by IRT; the reference solves `expected.test()` of the new form with
    `uniroot(tol = 1e-13)` and evaluates `expected.test()` of the old form at $A\theta+B$:
    $\theta$ `5.5e-13`, equated scores `9.3e-13` (tolerance $10^{-9}$).
  - **Model-implied distributions**: the R Lord–Wingersky recursion on `probtrace()` equals
    mirt's `fscores(method = "EAPsum", full.scores = FALSE)` `expected` / $N$ to $10^{-12}$ in R;
    flexpyirt's distributions equal both to `5.6e-15` relative, in every population (tolerance
    $10^{-11}$ relative).
  - **Polytomous observed score**: `equate::equate(type = "equipercentile")` on the two
    synthetic distributions: `4.5e-9`. equate rounds percentile ranks and the cumulative
    distribution to 10 decimals (`equate:::equip`), about $10^{-10}/g(y)$ in the score
    (tolerance $10^{-8}$). On the same distributions flexpyequate's equipercentile equating
    agrees to `2.5e-14`, and the unit tests compare the two on random distributions with zero
    probabilities to $10^{-12}$.
  - **Raw-to-scale table** of the old polytomous form (slope 10, intercept 50, bounds 25 and
    75, rounded to integers): true score ($\theta$ by `uniroot()` on `expected.test()`, SE
    $1/\sqrt{\texttt{testinfo}}$): $\theta$ `2.3e-12`, SE `1.2e-12` relative; EAPsum (mirt
    `fscores`): $\theta$ `5.6e-15`, SE `1.6e-15` relative; the rounded scale scores are equal.
  - **Not covered by R**: the 4PL upper-asymptote interpolation, multiple-group forms and
    populations, and links are unit-tested (`tests/test_equating.py`) against `expected_score()`,
    `item_information()`, `summed_score_table()` and the formulas of DESIGN §23. EH, Davidian and
    mixture populations come from the same fitted grid as `link()` (`_fitted_grid`) and have no
    equating test of their own.
- **Person fit and residual item fit (V53, #108)**: DESIGN §25. The cases reuse V37's data and
  mirt estimates (every parameter fixed, 61 points on $[-6, 6]$); per case and estimator (EAP,
  MAP, ML, WLE) the R script computes mirt's `fscores()`, `personfit(m, Theta = )` on the full
  data (stored for the first 300 unique patterns) and `itemfit(m, fit_stats = "infit", Theta = )`
  (EAP, MAP and WLE; ML's infinite estimates are replaced by mirt). **At mirt's $\theta$** (the
  kernel evaluated at the stored estimates): $l_z$, infit, outfit and their $z$ values agree to
  $8.3\times10^{-9}$ (relative) over all eight cases and four estimators, and $l_z^*$ agrees with
  the R recomputation of DESIGN §25 item 3 (`probtrace()` with central differences, `iteminfo()`)
  to $2.8\times10^{-8}$ for $|\hat\theta|\le10$; beyond that (mirt's ML on 3PL flat tails and on
  its missing-data extremes, V13) the central differences lose precision, and flexpyirt agrees
  with an analytic NumPy evaluation instead. **End to end** (flexpyirt's own estimates, which
  differ from mirt's by up to $5.6\times10^{-15}$ (EAP), $2.9\times10^{-6}$ (MAP),
  $1.2\times10^{-5}$ (ML) and $2.6\times10^{-6}$ (WLE)): person statistics within
  $2.0\times10^{-5}$, item statistics within $3.1\times10^{-5}$. **Rasch**: $l_z$, infit and outfit
  agree with `sirt::personfit.stat()` to $3.7\times10^{-13}$ (relative) at mirt's WLE estimates
  (mirt and sirt agree to $1.8\times10^{-15}$). **Known differences from mirt** (DESIGN §25
  item 5): person `z_outfit` uses $n^2$ (answered items) where mirt's `personfit()` uses $J^2$,
  and mirt's `itemfit()` recycles the per-item respondent count over rows in the item
  `z.outfit`; both matter only with missing responses, so the references recompute these $z$
  values from mirt's own residual moments (`attr(m, "inoutfitreturn")`), and on complete data
  the tests also compare with mirt's values directly. **$l_z^*$ has no R package reference**
  (`PerFit` could not be installed here, and its `lzstar()` covers dichotomous items only); in
  addition to the R recomputation, `tests/test_person_fit.py` checks it against Snijders' (2001)
  closed form for 2PL items (ML, MAP, WLE; $10^{-10}$) and simulates its null distribution (2PL,
  $J=20$, $N=3000$, true parameters): $l_z^*$ has mean within sampling error of 0 and SD in
  $[0.93, 1.07]$ for ML and WLE, while $l_z$ has SD below 0.93. Whether this suffices to list
  $l_z^*$ as validated is the owner's decision (#108). Tests:
  `tests/test_mirt_v53_person_fit.py`, `tests/test_person_fit.py`. Reference generator:
  `validation/r/person_fit_reference.R`.

- **Many groups (V55, #79; DESIGN §26)**: `tests/test_mirt_v55_many_groups.py` (reference
  `validation/r/v55_many_groups_reference.R`, mirt `optimizer = "NR"`, `accelerate = "none"`,
  `TOL = 1e-10`, 81 points on $[-8, 8]$; mirt needed 2596 EM cycles and 20 minutes). With ten
  groups flexpyirt takes the group-blocked E-step (checked). At `BAEM(tol=1e-9, squarem=True)`
  (329 iterations): log-likelihood $1.5\times10^{-11}$ apart, all 318 item and latent
  estimates within $5.6\times10^{-8}$, Oakes SEs within $5.7\times10^{-8}$ relative, EAP and its
  SD within $4.5\times10^{-8}$ (tolerances $10^{-6}$ relative, $10^{-4}$, $10^{-3}$ relative,
  $10^{-5}$). The blocked path against the flat path (every pattern under every group;
  `tests/test_many_groups.py`, two and three groups, a GRM item and 5% missing): expected counts,
  log-likelihood, EAP at a fixed parameter vector within $10^{-10}$, Oakes and Hessian
  information within $10^{-9}$ (relative to the largest entry), Oakes sub-chunking of a block
  identical; fitted estimates within $10^{-6}$ and SEs within $10^{-5}$ relative (the two paths
  sum in a different order, so the EM iterates differ at rounding level).

- **Davidian curves and normal mixtures per group (V56, #75; DESIGN §27)**:
  `tests/test_mirt_v56_multigroup_shapes.py` (reference `validation/r/v56_multigroup_shapes_reference.R`;
  61 points on $[-6, 6]$). mirt's `multipleGroup()` refuses a Davidian group with a free mean and
  variance and its `dentype = "mixture-k"` is a latent-class model, so, as in V19 and V22, mirt fits
  flexpyirt's exact discretized model through `customGroup` (BFGS, `TOL = 1e-10`), and the solution
  is polished by Newton steps on an independent R marginal log-likelihood (central differences,
  Richardson Hessian; final max |grad| $\le 3\times10^{-6}$). The reference SEs are the inverse R
  Hessian; mirt's Oakes SEs at the polished point are stored as evidence (they agree with the R
  Hessian to $5\times10^{-4}$ relative). EAPs are computed in R from the polished parameters. S-X2
  comes from `itemfit()` on a single-group mirt object per group with items and density fixed at
  that group's estimates: it needs `use_dentype_estimate = TRUE`, otherwise mirt's S-X2 integrates
  over a normal prior with the group's mean and variance (found while building V56; the values then
  differ by ~3). Davidian and mixture likelihoods are multimodal in the shape (a case whose third
  group was normal had several maxima and angle SEs of 16–19 and was replaced by a skewed group),
  so the test starts each group's latent parameters at the reference rounded to two significant
  digits. Results at `BAEM(tol=1e-10, squarem=True)`: log-likelihood within $2\times10^{-11}$
  (relative $2\times10^{-15}$), every item and latent estimate within $1.1\times10^{-7}$, SEs within
  $1.3\times10^{-4}$ relative of the R Hessian (largest for the focal mixture's `rmean_2`, whose
  numerical Hessian is the least precise), EAP and its SD within $4.4\times10^{-8}$, S-X2 within
  $4\times10^{-8}$ with $df$ equal to mirt's $df$ minus the item's and the group's free latent
  parameters (mirt's fixed objects have none) — tolerances $10^{-8}$ relative, $10^{-4}$,
  $10^{-3}$ relative, $10^{-5}$, $10^{-4}$. Internal checks (`tests/test_multigroup_latent_shapes.py`):
  Oakes = Hessian SEs, a Davidian model with every `phi_*` fixed at 0 reproduces the two-group
  `Normal` model to $10^{-8}$ in log-likelihood, `link()`'s default weights and EAP of an empty
  pattern use each group's density, per-group mixture warnings, JSON round trip (schema 8), FIPC
  from the anchored point.

- **Weighted and cluster-robust sandwich (V57, #84, #85; DESIGN §17.6)**:
  `tests/test_mirt_v57_weighted_cluster_se.py` (reference
  `validation/r/v57_weighted_cluster_se_reference.R`; `optimizer = "NR"`,
  `TOL = 1e-10`, 101 points on $[-10, 10]$). mirt has no design-based weighted sandwich (its
  `SE.type = "sandwich"` with `survey.weights` has the middle matrix $\sum_iw_is_is_i^\top$; the R
  script confirms this reading to $1.3\times10^{-10}$) and no cluster-robust one, so the
  references are computed in R: the bread is mirt's weighted Oakes covariance, and the per-person
  scores are `numDeriv::jacobian` (Richardson) of each person's marginal log-likelihood on mirt's
  grid and normalized normal prior, written independently of mirt's derivative code (they agree
  with `estfun.AllModelClass` within $4.8\times10^{-9}$; the weighted score sums to
  $\le10^{-4}$). Scores of parameters constrained equal across groups are summed. Stored:
  `weighted` $H^{-1}(\sum_iw_i^2s_is_i^\top)H^{-1}$, `cluster` with
  $\frac{G}{G-1}\sum_cu_cu_c^\top$, the unweighted cluster middle matrix, `singleton` (one person
  per cluster, $\frac{N}{N-1}\sum_iw_i^2s_is_i^\top$), mirt's Oakes, crossprod and sandwich. Cases:
  (a) `school_2pl`, 2PL $J=10$, 40 schools × 25 with a school effect (SD 0.6) in $\theta$,
  weights = school factor × individual factor, 3% MCAR; (b) `twogroup`, 2PL $J=8$, ref/focal
  assigned at random within 30 schools of 40, anchors q01–q05, focal mean and variance free, focal
  weights 1.5 times larger. Checks at mirt's estimates (flexpyirt's problem compiled with mirt's
  values; `fit()`'s own `_sandwich_meat`): the middle matrices recovered from the references
  ($M=V_{\mathrm{oakes}}^{-1}VV_{\mathrm{oakes}}^{-1}$, which isolates the scores from mirt's
  finite-difference bread) within $10^{-7}$ relative to $\sqrt{m_{ii}m_{jj}}$ (observed
  $\le1.2\times10^{-9}$); `se="crossprod"` with weights against mirt's within $10^{-9}$ (observed
  $4.4\times10^{-10}$); flexpyirt's Oakes bread × weighted cross-product × bread against mirt's
  weighted sandwich within $10^{-6}$ (observed $1.4\times10^{-9}$). End to end
  (`fit(..., weights=, cluster=, se="sandwich")`, `BAEM(tol=1e-10)`): log-likelihood $10^{-9}$
  relative, estimates within $10^{-6}$ (observed $7\times10^{-8}$) and SEs within $10^{-5}$
  relative (observed $1.7\times10^{-7}$). Cluster / weighted SE ratios range from 0.74 to 2.13.
  Unit tests (`tests/test_weighted_cluster_se.py`): the squared-weight and cluster kernels against
  dense forward-mode person scores (two groups, clusters spanning groups, several chunks);
  singleton clusters $=\frac{N}{N-1}\times$ the weighted sandwich to $10^{-10}$; unit weights give
  the unweighted sandwich (also clustered); invariance to rescaling the weights; zero-weight rows
  dropped with their clusters; relabelling the clusters; prior curvature added to the cluster
  meat; `crossprod` with weights $=(\sum_iw_is_is_i^\top)^{-1}$; warnings, errors, summary and JSON
  (schema 9, `n_clusters`).

- **`float32` warmup (V59, #156; DESIGN §29)**: the warmup only changes the starting values of the
  `float64` EM, which stops at the same `tol`, so the checks are that (1) the mirt comparisons
  still pass and (2) the fit agrees with a pure `float64` fit to about `tol`.
  1. *mirt.* `tests/test_mirt_m3.py` (V11: 3PL/4PL log-likelihood, $a,d,g,u$, Oakes and Hessian
     SEs) and `tests/test_mirt_m4_mirt.py` (V14: 2–3 factor log-likelihood, item parameters,
     latent correlations) repeat their comparisons with the warmup at `tol=1e-9` and the same
     tolerances as without it; all 20 pass.
  2. *Against pure `float64`* (`tests/test_mixed_precision.py`, plain EM and SQUAREM, Oakes SEs):
     2PL $J=12$, GRM $K=4$ $J=8$, two groups with six anchors and a free focal mean and variance
     (the group-blocked E-step), and a 2PL with `LogNormalPrior` slopes (MAP), at `tol=1e-7`:
     estimates within $10^{-5}$, log-likelihood and log posterior within $10^{-8}$ relative, Oakes
     SEs within $10^{-4}$ relative. `EmpiricalHistogram` at `tol=1e-4` (its plain EM does not
     reach $10^{-5}$ in 2000 iterations, with or without warmup): estimates within $10^{-3}$ with
     plain EM. With SQUAREM the EH optimum is so flat that pure EM and pure SQUAREM stop 0.19
     apart at the same `tol`; the warmup moves SQUAREM's stopping point by 0.018, and the test
     requires no more than the EM-vs-SQUAREM gap. Further unit tests: the `float64` stage stops
     below `tol` with a monotone log posterior and fewer `float64` iterations than without
     warmup; a warmup with a non-finite log-likelihood is discarded with a warning and the fit
     then equals the pure `float64` fit bit for bit; `cast_floats` keeps integer leaves and the
     pytree structure; JSON (schema 10, `warmup_dtype`, `n_warmup_iter`). The default
     (`warmup_dtype=None`) runs no `float32` code, so every other test checks it unchanged.

## Validation beyond agreement
- **Multidimensional chains and inverse links (#206, DESIGN §35.15)**: no R implementation of
  chains or inverses of multidimensional links $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+
  \boldsymbol\beta$ with delta-method standard errors is known (equateIRT's `chainec()` is
  unidimensional), so no reference case. `link_chain()` and `inverse()` use one formula for every
  $D$ on $\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$; for $D=1$ it equals the
  unidimensional formulas and their derivatives to $4\times10^{-16}$ relative, and V63 and V70
  run through it. For $D=2,3$ its `jax.jacobian` derivatives equal central differences. For three
  two-factor 2PL forms (`tests/test_link_multidim_chain.py`, stand-in covariance matrices),
  `link()`'s covariance (diagonal, orthogonal, oblique), a chain's (oblique then diagonal) and an
  inverse's (orthogonal) equal the covariance from central differences of the whole pipeline
  (fits → links → chain or inverse) within $10^{-4}$ relative; a link chained with its inverse is
  the identity with zero covariance.
- **Quasi-Monte Carlo quadrature (V60, #164, DESIGN §31)**: the reference is mirt's ordinary EM
  on a 13^4 product grid, not mirt's `QMCEM`. On the V60 data, `QMCEM` of mirt 1.48.5 (`2b342bb`, at
  its default 10,000 points and at 20,000) drifted to slopes about 1.6 times too large and factor
  correlations of 0.91–0.97 (simulated 0.3–0.5), and its own log-likelihood decreased over the
  last cycles (mirt warned "Log-likelihood was decreasing near the ML solution"), ending at
  −24571.6 against −24319.8 for EM; with `SE = TRUE`, its Oakes information matrix could not be
  inverted. The latent density was counted twice on the QMC nodes; philchalmers/mirt `5e02e1d`
  fixed it (#169), and on mirt 1.48.7 `QMCEM` ends at −24319.71 with correlations within
  $1.9\times10^{-3}$ of EM's, so V60 also compares flexpyirt with it (same tolerances). mirt's EM
  on 9^4 and 13^4 grids and flexpyirt agree with each other and with the truth.
  The tolerances cover the quadrature error of both fits (flexpyirt QMC and mirt's
  grid), not the 1e-4 of product-grid cases. `tests/test_quadrature_qmc.py` also checks exact
  identities (Halton radical inverses; equal weights when the proposal equals the latent normal;
  general-$D$ MVN log weights against `scipy.stats.multivariate_normal`), a 3-factor 2PL against
  Gauss–Hermite $21^3$ and a 4-factor 2PL with independent factors against separate
  unidimensional fits.
- **Normal-mixture latent distributions (V22, M5)**: flexpyirt's `NormalMixture` (DESIGN §16.7)
  uses mirt's class parameterization for the shape and standardizes the mixture analytically, so
  on the grid $\theta_q$ it is exactly mirt's `multipleGroup(dat, 1, itemtype = ..., dentype =
  "mixture-k", invariance = c(<all items>, "free_means", "free_var"))` (one set of items, class 1
  fixed at $N(0,1)$, `MEAN_1`, `COV_11`, `PI` free for classes $2..k$) on the image grid
  $z_q=M+\sqrt V\theta_q$, with $a=a^{\text{mirt}}\sqrt V$ and $d_k=d_k^{\text{mirt}}+s_k a^{\text{mirt}}M$
  ($s_k=1$ for 2PL/GRM, $k$ for GPCM). `validation/r/m5_mixture_reference.R`
  (→ `tests/reference/v22_mixture_*.json`) therefore records, per case:
  1. `exact`: flexpyirt's discretized likelihood re-coded independently in R (2PL, GRM and GPCM
     category probabilities, per-component normalized weights, standardization), maximized by
     Newton steps (central-difference gradient, Richardson Hessian) from mirt's solution on
     $[-6,6]$ until max|grad| < 2e-5 (final 1.8e-6–3.6e-6), with Richardson-Hessian SEs and EAPs.
  2. `mirt`: built-in mirt refitted on the image grid at the exact maximum (asymmetric
     `theta_lim`, e.g. `c(-7.76, 9.50)` for V22a; `optimizer = "NR"`, `TOL = 1e-10`), its
     estimates and `fscores()` EAPs mapped to flexpyirt's scale. R's own mirt-scale likelihood
     reproduces mirt's `logLik` to 1e-12 (mirt's estimates are stationary for it, max|grad| <=
     3.6e-6) and mirt's `fscores()` EAP to 1e-8.
  Findings on mirt 1.46.1 (the Oakes SEs are fixed in 1.49, where V22 compares them too):
  - `dentype = "mixture-k"` estimates class-specific item parameters by default (a mixture IRT
    model); the common-items model needs `invariance = <all items>` (which emits a harmless
    recycling warning from `ESTIMATION`). `multipleGroup`'s third positional argument is
    `group`, so `itemtype` must be named.
  - **mirt's mixture Oakes SEs are not the observed-information SEs.** On mirt's own scale and
    grid, the R Richardson Hessian of mirt's discretized likelihood gives latent SEs (`MEAN_1`,
    `COV_11`, `PI`) of (0.159, 0.139, 0.135) on V22a, while `SE.type = "Oakes"` gives
    (0.0315, 0.0048, 0.0401), ratios 0.014–0.34 over the three cases; `SE.type = "complete"`
    gives (0.0262, 0.0042, 0.0380), and 1/sqrt(N pi_1 pi_2) = 0.0380 is the complete-data SE of
    `PI` with known classes. Item SEs are also too small (V22a q01 `a1`: 0.0539 vs 0.0898). Other
    observed-information SE types are refused for mixtures. The SE reference is therefore the R
    Richardson Hessian; mirt's Oakes, complete and R-Hessian SEs on mirt's scale are stored as
    evidence (`mirt.se_*_mirt_scale`), and a test checks that flexpyirt's latent SEs equal the R
    Hessian ones on mirt's scale (the raw shape coordinates are shared) and so do mirt's Oakes SEs
    since 1.49 (up to 1.48.5 they were below 0.6 times them).
  - `fscores(method = "MAP")` is refused for mixtures (flexpyirt rejects MAP too); EAP columns are
    named `Class_1`, `SE_F1`.
  - mirt's class-augmented EM is slow: 3,092–4,555 (61 points, V22a/b) and 24,961 (121 points, V22c) EM cycles at `TOL = 1e-10` from the generating
    values. In mirt's parameterization flexpyirt's (node-level) EM also stalled at inferior points
    from 2 of 4 starting shapes on V22a and 3 of 4 on V22b (0.73–53.2 log-likelihood points
    lower); standardized, every start reached the maximum in 168–661 plain EM iterations (27–93
    with SQUAREM; DESIGN §16.7).
  - **Grid resolution (V22c)**: with narrow components (standardized $\sigma_c\approx0.26$) and
    20 three-category items, posteriors are about as narrow as the 0.2 spacing of 61 points on
    $[-6,6]$: the 61-point maximum is 5.7e-3 log-likelihood points from the 121- and 241-point
    ones (which agree to 1e-9), and mirt's fixed grid and flexpyirt's moving standardized grid
    gave maxima 2.6e-4 points and up to 6e-3 in the parameters apart. V22c therefore uses 121
    points on $[-6,6]$ (mirt with `accelerate = "squarem"`, the same fixed point; it still needed
    24,961 EM cycles).
  Results (maxima over plain EM and SQUAREM; flexpyirt fitted from its default starting shape,
  `BAEM(tol=1e-9)`; standardized components compared sorted by mean, since component labels are
  arbitrary; SE checks fit from a start with mirt's labelling, a gauge choice with the same
  likelihood):
  - **V22a (`v22_mixture_2pl_k2`, 2PL, $J=20$, $N=3000$, $0.65N(0,1)+0.35N(2.5,0.5^2)$, 61 pts)**:
    `loglik` rel `4.5e-16` (exact and mirt), item params `3.5e-8` / `4.3e-8`, standardized
    components `5.4e-8` / `5.5e-8`, raw shape vs mirt's `MEAN_1, COV_11, PI` `1.2e-8`; item SEs vs
    R Hessian `1.0e-5` rel (latent `3.9e-6`), Oakes vs Hessian `3.6e-14`; EAP at the exact
    parameters `4.7e-15`, vs mirt `4.5e-9` (SE `3.1e-9`). Plain EM 734 iterations, SQUAREM 54.
  - **V22b (`v22_mixture_grm_k2`, GRM $K=4$, $J=12$, $N=2500$, $0.8N(0,1)+0.2N(-2.2,0.4^2)$, 61
    pts)**: `loglik` rel `8.8e-16`, item params `3.3e-8` / `1.7e-9`, components `9.7e-9` / `7.8e-9`,
    raw shape vs mirt `9.3e-9`; item SEs vs R Hessian `1.1e-5` rel (latent `3.2e-5`), Oakes vs
    Hessian `5.0e-15`; EAP `4.9e-15`, vs mirt `2.6e-9`. Plain EM 227, SQUAREM 34. (flexpyirt's
    default start converges to the relabelled solution whose raw component 1 is the small
    component: same likelihood and standardized components.)
  - **V22c (`v22_mixture_gpcm_k3`, GPCM $K=3$, $J=20$, $N=4000$, $0.5N(0,1)+0.3N(2.3,0.45^2)+
    0.2N(-2.3,0.5^2)$, 121 pts)**: `loglik` rel `2.7e-16`, item params `2.6e-8 / 2.6e-8`, components
    `9.6e-8 / 9.4e-8`, raw shape vs mirt `2.9e-7`; item SEs vs R Hessian `3.2e-5` rel (latent
    `1.9e-4`), Oakes vs Hessian `1.8e-13`; EAP `4.9e-15`, vs mirt `1.9e-8 (SE 1.4e-8)`. Plain EM
    416, SQUAREM 55.
  Tolerances are those of the table above. Unit tests (spec validation, raw starting shape, exact
  standardization, grid weights on equispaced and Gauss–Hermite grids, NaN guards, monotone EM
  and SQUAREM, Oakes == Hessian, relabelled starts, delta-method components, Rasch/FIPC
  identification, nested Normal fit, degenerate-solution warnings, three components, scoring,
  rejected methods, link weights, JSON): `tests/test_m5_mixture.py`; mirt agreement:
  `tests/test_mirt_m5_mixture.py`.
- **Nominal response model (V23, M5)**: mirt's `itemtype = "nominal"` (`optimizer = "NR"`,
  `TOL = 1e-10`, 61 points on $[-6,6]$; 31 per dimension for V23f). V23a: `Science` recoded to
  `0..3`. V23b: simulated $J=10, K=4, N=3000$ with swapped interior scoring coefficients (`q09`:
  $\mathrm{ak}_1=2.2 > \mathrm{ak}_2=0.7$) and a negative one (`q10`: $\mathrm{ak}_1=-0.4$). V23c:
  five nominal items ($K=4$) and five 2PL items, $N=2500$. V23e: simulated $J=8, K=4, N=3000$ with
  six non-monotone items, including $\mathrm{ak}_k<0$ and $\mathrm{ak}_k>K-1$. V23f: two-factor
  confirmatory nominal model ($J=8$, four items per factor, $K=4$, $N=3000$, correlation free).
  **Starting values**: mirt's default nominal starting values (`ak1 = ... = 0.5`, `d = 0`) make
  undamped NR stop at a saddle on `Science` (log-likelihood $-1631.79$ with Comfort's `a1`
  $\approx 0$, versus $-1608.452$), so the script starts mirt's NR at the GPCM point
  ($\mathrm{ak}_k=k$, $d_k=\log(p_k/p_0)$). It also fits five alternative mirt starts per
  unidimensional case (default-start NR and BFGS, three `GenRandomPars` NR starts) and stores them
  in `alt_starts`; when one of them is higher, NR is restarted from it (`meta.reference_start`).
  This happens on V23e, where the GPCM-point NR stops at a local maximum ($-29561.14$) and the
  default-start BFGS reaches $-26107.48$. No stored start exceeds any reference, and flexpyirt,
  always fitting from its own default starting values, reaches every reference (including V23e).
  **Agreement** (plain EM and SQUAREM; maxima over V23a–c, e): log-likelihood to
  $3.6\times10^{-11}$ absolute ($1.6\times10^{-15}$ relative), parameters to $7.1\times10^{-8}$,
  Oakes SEs to $3.8\times10^{-8}$ (relative), Hessian vs mirt Richardson SEs to
  $5.6\times10^{-7}$, flexpyirt Oakes vs Hessian to $1.7\times10^{-13}$, EAP to $8\times10^{-15}$,
  MAP / ML / WLE on 40–44 patterns per case to $3.7\times10^{-6}$ in $\theta$ and
  $1.9\times10^{-4}$ (relative) in SE, and S-X2 (`itemfit(fit_stats = "S_X2")`) to
  $5.8\times10^{-9}$ (relative) with identical degrees of freedom (Science: $8.235, 10.223, 6.246,
  12.483$ on 6, 9, 6, 9 df). V23f: log-likelihood to $4.0\times10^{-11}$, parameters to
  $7.0\times10^{-9}$, Oakes SEs to $2.5\times10^{-9}$, correlation to $5.4\times10^{-12}$ (SE
  $9.3\times10^{-11}$ relative), EAP within $10^{-5}$. **Known ML difference**: mirt's
  `fscores(method = "ML")` returns $-\infty$ / $+\infty$ for every all-category-0 /
  all-top-category pattern regardless of the scoring coefficients, and leaves one true $+\infty$
  V23e pattern (not all-top-category) at its `max_theta = 20` bound ($19.99989$, SE NA).
  flexpyirt classifies extreme patterns by the category slopes $a\,\mathrm{ak}_c$; the tests
  check that classification against an independent R scan of the pattern log-likelihood
  (`fscores.ml_scan`: 0.01 grid on $[-20,20]$ refined with `optimize()`) and compare the interior
  ML estimates (one in V23b and V23c, two in V23e) with it. Multidimensional nominal models are
  validated for two factors (V23f); three factors are unit-tested only. Unit tests (probabilities,
  gradients, reduction to GPCM / 2PL, starting values, identification, `fix_from`, JSON, S-X2,
  scoring, priors, equality constraints, multiple groups and DIF, EH, 2D, the degenerate-item
  `HeywoodWarning`): `tests/test_m5_nominal.py`. Tests: `tests/test_mirt_m5_nominal.py`.
  Reference generator: `validation/r/m5_nominal_reference.R`.
- **Polychoric correlations (V24, M5)**: not a mirt comparison. lavaan's `lavCor` on ordered
  variables (two-step ML by `nlminb` with analytic gradient and Hessian, $|\rho|\le0.999$, default
  `zero.add = c(0.5, 0)`) is the tight reference; a lavaan warning about non-convergence stops the
  script. psych's `polychoric` uses `optimize()` at its default tolerance and `mnormt::sadmvn`, so
  it is checked to 1e-3 only, on complete data and excluding pairs with a corrected zero cell
  (psych with `global = TRUE` applies no correction); with unequal category counts psych takes
  per-pair thresholds, which differs under missing data (6e-3 on the MCAR case), so that case is
  lavaan-only. A further self-check confirms that each pair's two-step gradient vanishes at the
  estimate. The bivariate normal CDF is unit-tested against Plackett's integral.
- **Cases of flexpyctt (V25, V27–V30, V46, V47)**: the notes on these cases moved to flexpyctt's
  design document ([DESIGN.md §10](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.md)) on 2026-11-27. V24 is described in both
  places, because flexpyirt's JAX `polychoric()` is checked on a copy of its reference file.
- **Local dependence and model-based PA (V26, M5)**: mirt fits use `quadpts = 61`, `TOL = 1e-10`,
  `optimizer = "NR"`; flexpyirt refits with `BAEM(tol=1e-9)`, so the comparison includes the
  estimation agreement (log-likelihoods to $10^{-9}$ relative). ltm ships its own `Science` and
  `LSAT` data (factor-coded), so the script names mirt's data with `mirt::`. ltm's `unidimTest`
  is called with data and parameters rather than a fitted ltm object, so it simulates
  $\theta\sim N(0,1)$ as flexpyirt does with a standard normal fit; its tetrachorics come from
  polycor (`optimise()` tolerance), which bounds the observed-statistic agreement.
- **Local dependence beyond single-group unidimensional Normal models (V26, M7, issue #81)**:
  `validation/r/m7_local_dependence_reference.R` (mirt 1.48) writes
  `tests/reference/v26_local_dependence_extensions.json`; `tests/test_mirt_m7_local_dependence.py`
  puts mirt's estimates into a flexpyirt `FitResult` with every parameter fixed (`fit(...,
  table=)`; the EH weights are mirt's `Internals$Prior`), so the comparison is of the statistics
  alone (the log-likelihood at mirt's estimates agrees to $10^{-9}$ relative, observed
  $\le4\times10^{-15}$). Nine cases, 641 group-pairs. Largest observed differences: $X^2$
  $3\times10^{-12}$ and $G^2$ $8\times10^{-9}$ (relative; tolerance $10^{-7}$), $V$
  $3\times10^{-15}$ and Q3 $2\times10^{-15}$ (absolute; tolerance $10^{-8}$).

  | Case | mirt call | Grid | Pairs |
  |---|---|---|---|
  | two groups, 2PL, 4% MCAR | `multipleGroup(invariance = c(anchors, "free_means", "free_var"))` | 121 | 2 x 45 |
  | two groups, GRM (4 categories) | same | 121 | 2 x 15 |
  | two groups, two factors, 2PL | same with `mirt.model` | $61^2$ | 2 x 45 |
  | EH, 2PL, skewed trait, 3% MCAR | `mirt(dentype = "EH")`, `use_dentype_estimate = TRUE` | 61 | 66 |
  | Davidian curve of degree 2, same data | `mirt(dentype = "Davidian-2")`, same | 61 | 66 |
  | normal mixture, V22a's estimates | mixture weights put into `Internals$Prior` | 61 | 190 |
  | two factors, 2PL, cross-loading, 3% MCAR | `mirt(mirt.model(...))` | $31^2$ | 45 |
  | two factors, GRM (3 categories) | same | $31^2$ | 28 |
  | three factors, 2PL | same | $15^3$ | 36 |

  Known differences from mirt's defaults, all handled in the script: (1) for EH and Davidian
  fits `residuals()` takes a $N(0,1)$ prior unless `use_dentype_estimate = TRUE`; with it,
  `type = "Q3"` evaluates the residuals at the grid nodes (mirt 1.48), so Q3 is requested with
  `Theta = fscores(m, use_dentype_estimate = TRUE)`. (2) Q3 scores come from `fscores()`, whose
  grid is 121 / 61 / 31 points per dimension for 1 / 2 / 3 factors whatever the fit used.
  Single-group cases pass `Theta = fscores(m, quadpts = <the fit's>)`; `multipleGroup` cases,
  where `Theta` cannot be passed per group, are fitted on `fscores()`'s grid. mirt's default call
  is stored as `q3_default`: against flexpyirt on the fitted grid it differs by
  $2\times10^{-9}$ for $31^2$ against $61^2$ and by $1.3\times10^{-4}$ for $15^3$ against
  $31^3$ (consistent with the $4\times10^{-8}$ of the M5 cases: 61 against 121 points).
  (3) mirt has no `residuals()` for its mixture class, so the mixture case checks the statistics
  given the density, not a mirt mixture fit (the fit is V22). (4) A category not observed in a
  group makes mirt's `table()` smaller than $K_i\times K_j$; flexpyirt keeps the full table and
  this is unit-tested only. One end-to-end check refits the two-group 2PL with flexpyirt and
  agrees with mirt (fitted to `TOL = 1e-6`) to $4\times10^{-4}$ ($X^2$, $G^2$) and
  $5\times10^{-6}$ ($V$, Q3). mirt orders groups alphabetically, so its $N(0,1)$ reference group
  is `focal`; the test standardizes the same group. With the other group standardized the
  model is the same but its discretization is not (the grid is cut at $\pm6$ and the free group
  has SD 1.34): the log-likelihood differs by $1.9\times10^{-3}$ and $X^2$ by $3\times10^{-3}$. **Not validated, not
  implemented**: `jsi()` beyond single-group unidimensional Normal
  models (mirt: one factor only, no SE for Davidian curves, no mixtures, and for
  `multipleGroup` single-group $N(0,1)$ refits per group, which is another statistic).
  Bifactor and two-tier models are V38.
- **Local dependence for bifactor and two-tier models (V38, M7, issue #81)**:
  `validation/r/m7_local_dependence_bifactor_reference.R` (mirt 1.48) writes
  `tests/reference/v38_local_dependence_bifactor.json`;
  `tests/test_mirt_m7_local_dependence_bifactor.py` (fast tier) puts mirt's estimates into a
  flexpyirt `FitResult` with every parameter fixed, as V26 (M7), so the comparison is of the
  statistics alone (the log-likelihood at mirt's estimates agrees to $10^{-9}$ relative,
  observed $\le8\times10^{-16}$). mirt's `residuals(type = "LD")` sums over the full product
  grid `thetaComb(theta, nfact)` with the fit's `quadpts`; flexpyirt sums over the reduced grids
  (DESIGN.md §17.3), which is the same sum rearranged.

  | Case | mirt call | Points per dimension (mirt's grid) | Pairs | $X^2$ rel. | $G^2$ rel. | $V$ abs. | Q3 abs. |
  |---|---|---|---|---|---|---|---|
  | bifactor 2PL, three specific factors, two general-only items, 3% MCAR | `bfactor(data, c(1,1,1,2,2,2,3,3,3,NA,NA))` | 21 ($21^4$) | 55 | $5\times10^{-13}$ | $2\times10^{-11}$ | $2\times10^{-15}$ | $9\times10^{-16}$ |
  | bifactor GRM (3 categories), two specific factors | `bfactor(..., itemtype = "graded")` | 21 ($21^3$) | 28 | $2\times10^{-14}$ | $7\times10^{-13}$ | $3\times10^{-16}$ | $1\times10^{-15}$ |
  | two-tier 2PL, two correlated primary factors (one cross-loading item), two specific factors | `bfactor(..., model2 = mirt.model("F1 = 1-5\nF2 = 5-10\nCOV = F1*F2"))` | 15 ($15^4$) | 45 | $1\times10^{-11}$ | $2\times10^{-8}$ | $8\times10^{-15}$ | $3\times10^{-15}$ |

  Tolerances: $10^{-7}$ relative ($X^2$, $G^2$), $10^{-8}$ absolute ($V$, Q3). Q3 is requested
  with `Theta = fscores(m, quadpts = <the fit's>)`; mirt's default call scores on `fscores()`'s
  own grid and is stored as `q3_default` (it differs from flexpyirt on the fitted grid by
  $2\times10^{-6}$, $1\times10^{-8}$ and $2\times10^{-4}$ in the three cases). In the first
  case two items of a three-item specific factor were simulated with extra shared variance; the
  specific factor absorbs it and no pair is flagged, in mirt and in flexpyirt alike. Unit tests
  (`tests/test_m7_local_dependence_reduced.py`) compare the factorized tables with brute-force
  sums over the product grid ($7^4$ nodes, bifactor and two-tier with a GRM item and missing
  data; $X^2$ to $10^{-10}$ relative), Q3 with its definition at `score()`'s EAP, and check
  that a testlet left out of `specific` is flagged. **Not validated**: nothing estimated by
  flexpyirt is compared here (the fits are V32 and V33); item models other than 2PL and GRM;
  more than three specific factors; Gauss–Hermite grids (mirt's `residuals()` is equispaced).
  **Not implemented**: `jsi()` for these models (an item has a primary and a specific slope,
  and mirt's `type = "JSI"` requires one factor); multiple groups (bifactor and two-tier models
  are single-group).
- **Parameter-recovery simulations**: bias / RMSE over conditions (N, J, number of groups, number
  of anchors) × 100 replications. **Not done**: there is no `validation/recovery/` directory yet; the simulation studies that exist are in `validation/simulation/` (bootstrap type I error, MH-RM bootstrap, weighted bootstrap).
- **Unconstrained M-step scale and `LogitNormalPrior` (V45, #15)**: DESIGN §15.47–§15.48.
  1. *Interior solutions on both M-step scales.* The mirt comparisons of V3, V4, V5 and V9
     (`tests/test_mirt_m2.py`: log-likelihood, item and latent parameters; the focal variance of V4
     is stepped on $\log\sigma^2$), V11 (`tests/test_mirt_m3.py`: 3PL/4PL, $\operatorname{logit}g$,
     $\operatorname{logit}u$, plus Oakes and Hessian SEs), V7 (`tests/test_mirt_m3_priors.py`: MAP,
     the slopes with `LogNormalPrior` stepped on $\log a$) and V14 (`tests/test_mirt_m4_mirt.py`:
     2–3 factor models, correlations stepped on $2\operatorname{atanh}\rho$) are repeated with
     `BAEM(m_step_scale="unconstrained")` at the same tolerances as the natural scale; all pass.
     `tests/test_m_step_scale.py` adds unit tests of the transforms and of the Newton step (same
     interior maximum, boundary approached from inside, fixed slots untouched, rejected step
     exact), a simulated 3PL MAP fit (estimates within 1e-5 of the natural scale with
     `tol=1e-8`, log posterior to 1e-12, Oakes covariance to 1e-4 relative, with and without
     SQUAREM), a two-group fit with a free focal variance, and a boundary case (items generated
     with $g=0$): both scales end with $g<10^{-4}$ on those items, raise `HeywoodWarning`, and
     agree in log-likelihood to 1e-5.
  2. *`LogitNormalPrior`.* mirt has no prior with this density on the natural scale (its `norm`
     prior on `g` acts on the internal $\operatorname{logit}g$ without the Jacobian, like
     flexMIRT's `Guessing : Normal`), so there is no mirt reference for the default
     `mode_scale="natural"`. `tests/test_logitnormal_prior.py`
     checks instead: `log_pdf` against $\log\phi(\operatorname{logit}x;\mu,s)-\log x-\log(1-x)$
     from `scipy.stats.norm` (1e-13 relative) for four $(\mu,s)$; by `scipy.integrate.quad`, the
     density integrates to 1 (1e-10) and $\operatorname{logit}X$ has mean $\mu$ (1e-9) and variance
     $s^2$ (1e-9 relative); the Core `eval_log_prior` equals `log_pdf` and inactive slots have zero,
     finite gradients; and the MAP of a simulated 3PL ($J=8$, $N=1200$,
     `LogitNormalPrior(-1.3863, 0.6)` on $g$, `NormalPrior(0, 3)` on $d$, `tol=1e-10`) on both
     M-step scales is a stationary point of $\ell(\eta)+\sum\log\pi$ with the prior gradient
     $-1/g+1/(1-g)-(\operatorname{logit}g-\mu)/(s^2g(1-g))$ written in the test (max |gradient|
     3e-8 natural, 3e-9 unconstrained; tested at 1e-6) and a strict local maximum (negative
     definite Hessian). The likelihood gradient is that of the mirt-validated marginal
     log-likelihood. The same test maximizes flexMIRT's logit-scale objective (the kernel
     without the Jacobian) by Newton's method: every $g$ lies nearer $1/2$ than with
     `LogitNormalPrior`, up to 0.037 apart, which confirms that the two estimates differ
     (DESIGN §15.48).
  3. *`LogitNormalPrior(..., mode_scale="logit")` (logit-metric mode, DESIGN §15.48).* Here mirt
     is the reference: its `PRIOR = (..., g, norm, μ, s)` is a normal prior on its internal
     $\operatorname{logit}g$ without a Jacobian. `validation/r/m7_logit_norm_prior_reference.R`
     fits a simulated 3PL ($J=8$, $N=1200$, `norm(-1.3863, 0.6)` on $g$, `norm(0, 3)` on $d$;
     NR, `TOL = 1e-10`, Oakes SEs) and checks in R that mirt's `logPrior` equals
     $\sum\log\phi(\operatorname{logit}g)+\sum\log\phi(d)$ (1e-9) and that mirt's estimate is a
     stationary point of the logit-metric objective with the gradient written in the script
     (max |gradient| 2e-9). mirt prints $\operatorname{logit}g$ and its SE; the reference stores
     $g$ and the delta-method $\mathrm{SE}(g)=g(1-g)\,\mathrm{SE}(\operatorname{logit}g)$. On both
     M-step scales flexpyirt matches mirt's log-likelihood and log posterior (tested at 1e-9
     relative; observed 4e-10 and 5e-12 absolute), $a,d,g$ (tested at 1e-6; observed 2e-8)
     and Oakes SEs of $a,d,g$ (tested at 1e-5 relative; observed 3e-8). Independently of mirt,
     on the V45 data of item 2 the MAP on both M-step scales is a stationary point of
     $\ell+\sum\log\phi(\operatorname{logit}g;\mu,s)+\sum\log\pi(d)$ with the gradient written in the
     test (max 2e-8 natural, 2e-9 unconstrained; tested at 1e-6) and a strict local maximum; it
     equals the flexMIRT mode computed there by Newton's method on $\lambda=\operatorname{logit}g$
     (5e-9; tested at 1e-7), with the same log posterior (1e-12; tested at 1e-8); its Hessian SEs
     equal the delta-method SEs from the inverse logit-scale Hessian of that independent
     objective (7e-9 relative; tested at 1e-6); and it differs from the `"natural"` mode by up to
     0.037 in $g$. Unit tests check `log_pdf` against `scipy.stats.norm.logpdf` of
     $\operatorname{logit}x$ (1e-13), the Core code `PRIOR_LOGITNORMAL_LOGIT = 5` and its
     gradient, validation of `mode_scale`, and the JSON key (round trip; absent → `"natural"`).
- **Mixture (EMM) M-step for 3PL / 4PL (V58, #165)**: DESIGN §15.49. `tests/test_mirt_m3.py`
  fits V11 3PL and 4PL with `BAEM(asymptote_m_step="mixture", squarem=True, tol=1e-9)` and checks
  the log-likelihood (1e-6 relative), $a$, $d$, $g$, $u$ (1e-4) and Oakes SEs (1e-3 relative)
  against mirt, plus a monotone history; both pass. `tests/test_asymptote_mixture.py` checks
  that the mixture objective has the gradient of the usual $Q$ at the previous iterate (3PL, 4PL,
  $g=0$, $u=1$; 1e-10), that $Q^{\mathrm{mix}}-Q$ is maximal there, and that the closed-form
  asymptotes zero their gradient. It also checks that simulated 3PL, mixed 2PL/3PL/4PL (with a
  fixed $g$) and two-group 3PL fits with a `BetaPrior` on $g$ reach the maximum of `"joint"`
  (log posterior 5e-5, parameters 2e-3: the mixture M-step converges slowly, so at `tol=1e-8`
  it stops farther from the maximum), and the JSON round trip.
  `studies/results/2026-11-28-emm-3pl.md` has the speed and small-sample comparison.
- **EM monotonicity**: in every validation case, the log-likelihood (posterior with MAP) is
  non-decreasing across iterations.
- **Internal SE consistency**: Oakes SEs agree with SEs from the direct `jax.hessian` of the
  marginal log-likelihood at the converged point (small cases).
- **Invariance**: results do not change with item reordering, group relabelling, or with or
  without pattern compression.
- **User-defined item models (#86, DESIGN §20)**: `tests/test_custom_items.py` re-implements the
  2PL and the GRM against the public `ItemModel` / `ItemKernel` protocols only. In one mixed model
  they reproduce the built-in fit to $10^{-12}$ (log-likelihood, iteration count, estimates, Oakes
  SEs, display thresholds and SEs, EAP/MAP/ML/WLE scores, S-X2, M2, item information); a
  two-factor model agrees to $10^{-5}$ (different starting values). This checks the extension
  machinery, not a new model: an example model that is not built in (e.g. GGUM) needs its own
  mirt comparison (V44 is reserved for GGUM) before it is presented as validated.
