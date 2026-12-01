# V69a reference values (VALIDATION.md V69, DESIGN.md §34.10, #179): pooling estimates over
# plausible values by Rubin's rules, with mitools and mice. Run from the repository root:
#   Rscript validation/r/v69_pool_reference.R
# Writes tests/reference/v69_pool.json. CI does not run R; the JSON file is committed.
#
# Data: M = 5 (and M = 10) imputed outcomes of a linear regression y ~ x1 + x2 (n = 60), one
# lm() per data set; its coefficients and covariance matrices are the inputs.
#   - mitools::MIcombine(results, variances): pooled coefficients, total covariance matrix,
#     Rubin's (1987) degrees of freedom and fraction of missing information (df.complete = Inf).
#   - mice::pool.scalar(Q, U, dfcom =) per coefficient: qbar, ubar, b, t, r, fmi and df, with
#     dfcom = Inf (Rubin, 1987) and dfcom = n - 3 (Barnard & Rubin, 1999). mitools' own
#     small-sample df uses vbar / (vbar + B) where Barnard and Rubin have
#     1 - gamma = vbar / (vbar + (1 + 1/M) B), so only mice is the reference for it.
#   - A scalar case with B = 0 (all estimates equal): df = Inf, fmi = 0.
# mirt is not used, so this script is not in run_references.sh and is rerun by hand. setup.R is
# sourced so that meta records the installed mirt's commit like every reference in
# tests/reference/.
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(mitools)
  library(mice)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
set.seed(20261201)

make_case <- function(m, n = 60) {
  x1 <- rnorm(n)
  x2 <- rbinom(n, 1, 0.4)
  mu <- 0.5 + 0.8 * x1 - 0.4 * x2
  fits <- lapply(seq_len(m), function(i) {
    # Imputed outcomes: the true value plus imputation noise shared by the persons.
    y <- mu + rnorm(n, 0, 1) + rnorm(1, 0, 0.3) * x1
    lm(y ~ x1 + x2)
  })
  est <- lapply(fits, coef)
  vc <- lapply(fits, vcov)
  mi <- MIcombine(est, vc)
  per_coef <- function(dfcom) {
    lapply(seq_along(est[[1]]), function(k) {
      Q <- vapply(est, function(e) e[[k]], numeric(1))
      U <- vapply(vc, function(v) v[k, k], numeric(1))
      p <- pool.scalar(Q, U, dfcom = dfcom)
      list(qbar = p$qbar, ubar = p$ubar, b = p$b, t = p$t, df = p$df, r = p$r, fmi = p$fmi)
    })
  }
  list(
    m = m,
    n = n,
    names = names(est[[1]]),
    estimates = do.call(rbind, lapply(est, unname)),
    covariances = lapply(vc, function(v) unname(v)),
    mitools = list(
      coefficients = unname(mi$coefficients),
      variance = unname(mi$variance),
      df = unname(mi$df),
      missinfo = unname(mi$missinfo)
    ),
    mice_rubin = per_coef(Inf),
    mice_barnard_rubin = per_coef(n - 3),
    dfcom = n - 3
  )
}

zero_b <- pool.scalar(rep(1.5, 4), c(0.04, 0.05, 0.03, 0.04))
res <- list(
  meta = list(
    case = "v69_pool",
    description = paste(
      "Rubin's rules for estimates from plausible values: mitools::MIcombine and",
      "mice::pool.scalar (Rubin 1987 and Barnard-Rubin 1999 degrees of freedom)"
    ),
    r_version = R.version.string,
    mitools_version = as.character(packageVersion("mitools")),
    mice_version = as.character(packageVersion("mice")),
    mirt_version = mirt_version_string(),
    mirt_sha = mirt_commit_sha(),
    converged = TRUE,
    theta_lim = c(-6, 6)
  ),
  m5 = make_case(5),
  m10 = make_case(10),
  zero_between = list(
    Q = rep(1.5, 4), U = c(0.04, 0.05, 0.03, 0.04),
    qbar = zero_b$qbar, t = zero_b$t, df = if (is.finite(zero_b$df)) zero_b$df else "inf",
    fmi = zero_b$fmi
  )
)
path <- file.path(out_dir, "v69_pool.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
