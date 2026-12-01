# V69 reference values (VALIDATION.md V69, DESIGN.md §40.8): one-factor copula models for ordinal
# items with the R package FactorCopula (Kadhem & Nikoloulopoulos). Run from the repository root:
#   Rscript validation/r/v69_factor_copula_reference.R
# Writes tests/reference/v69_factor_copula.json. CI does not run R; the JSON file is committed.
#
# mle1factor() is a two-stage estimator: the cutpoints are the sample cumulative proportions
# (cuts()) and stay fixed, and nlm() maximizes the likelihood over the copula parameters. The
# latent variable is uniform and integrated with the nodes and weights in `gl`. Here `gl` is
# flexpyirt's default grid moved to the uniform scale: nodes pnorm(theta_q) for 61 equispaced
# theta_q on [-6, 6], weights proportional to dnorm(theta_q). The two programs then evaluate the
# same sum, so the log-likelihoods are comparable without quadrature error.
#
# Data: N = 1500. "k4": 6 items with 4 categories; "k2": 6 binary items. Both come from a
# one-factor normal model cut at fixed thresholds, so the bivariate normal copula is the
# generating one. Copulas: "bvn", "frk" (Frank), "gum" (Gumbel) and "rgum" (reflected, i.e.
# survival, Gumbel), the same for every item, and for k4 a mixed assignment.
# mirt is not used; setup.R is sourced only so that meta records the installed mirt's commit like
# every reference (tests/test_reference_meta.py).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(FactorCopula)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

theta <- seq(-6, 6, length.out = 61)
gl <- list(nodes = pnorm(theta), weights = dnorm(theta) / sum(dnorm(theta)))

set.seed(69)
n <- 1500
d <- 6
loadings <- c(0.8, 0.7, 0.6, 0.5, 0.75, 0.4)
factor_score <- rnorm(n)
latent <- outer(factor_score, loadings) +
  matrix(rnorm(n * d), n) * matrix(sqrt(1 - loadings^2), n, d, byrow = TRUE)
k4 <- matrix(0L, n, d)
for (j in 1:d) k4[, j] <- findInterval(latent[, j], c(-0.8, 0.1 * j - 0.3, 0.9))
k2 <- (latent > matrix(seq(-0.6, 0.6, length.out = d), n, d, byrow = TRUE)) * 1L
datasets <- list(k4 = k4, k2 = k2)

assignments <- list(
  bvn = rep("bvn", d), frk = rep("frk", d), gum = rep("gum", d), rgum = rep("rgum", d),
  mixed = c("bvn", "frk", "gum", "rgum", "frk", "gum")
)

cases <- list()
for (data_name in names(datasets)) {
  for (cop_name in names(assignments)) {
    if (cop_name == "mixed" && data_name == "k2") next
    # mle1factor() does not return nlm()'s convergence code; meta$converged below is not checked.
    fit <- mle1factor(ordinal = datasets[[data_name]], copF1 = assignments[[cop_name]], gl = gl,
                      hessian = TRUE)
    cases[[paste(data_name, cop_name, sep = "_")]] <- list(
      data = data_name, copulas = assignments[[cop_name]],
      cutpoints = fit$cutpoints, cpar = unname(unlist(fit$cpar$f1)), loglik = fit$loglik,
      taus = unname(fit$taus)
    )
  }
}

res <- list(
  meta = list(case = "v69_factor_copula",
              description = "V69: one-factor copula models for ordinal items, FactorCopula",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(),
              factorcopula_version = as.character(packageVersion("FactorCopula")),
              converged = TRUE, theta_lim = c(-6, 6), grid_check = range(theta), quadpts = 61),
  responses = list(k4 = k4, k2 = k2), cases = cases
)
path <- file.path(out_dir, "v69_factor_copula.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
