# V96 reference values (VALIDATION.md V96, DESIGN.md §40.8): two-factor and t_nu copula models for
# ordinal items with the R package FactorCopula (Kadhem & Nikoloulopoulos). Run from the repository
# root:
#   Rscript validation/r/v96_factor_copula_two_factors_reference.R
# Writes tests/reference/factorcopula/v96_factor_copula_two_factors.json. CI does not run R; the
# JSON file is committed.
#
# mle1factor() / mle2factor() are two-stage estimators: the cutpoints are the sample cumulative
# proportions (cuts()) and stay fixed, and nlm() maximizes the likelihood over the copula
# parameters. The latent variables are uniform and integrated with the nodes and weights in `gl`
# (the same set for both factors; V1 is the inner one). `gl` is flexpyirt's default grid moved to
# the uniform scale: nodes pnorm(theta_q) for equispaced theta_q on [-6, 6], weights proportional
# to dnorm(theta_q): 61 points for one factor and 31 for two (the default of each dimension count),
# so the two programs evaluate the same sum and no quadrature error enters the comparison.
#
# mirt is not used (the JSON is in tests/reference/factorcopula/, outside the mirt references that
# tests/test_reference_meta.py checks), so setup.R is not sourced and meta has no mirt fields.
#
# Data: "k4" (4 categories) and "k2" (binary) items from a two-factor normal model (a general factor
# and a weaker second one, all loadings positive, so that the estimates are interior to the
# parameter ranges flexpyirt uses) cut at fixed thresholds; one-factor cases use the same responses. Copulas are the same for every item of a
# case ("bvt<nu>" is the bivariate t copula with nu degrees of freedom).
suppressMessages({
  library(FactorCopula)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference", "factorcopula")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

grid <- function(n_points) {
  theta <- seq(-6, 6, length.out = n_points)
  list(nodes = pnorm(theta), weights = dnorm(theta) / sum(dnorm(theta)))
}
gl1 <- grid(61)
gl2 <- grid(31)

set.seed(96)
n <- 800
d <- 6
load1 <- c(0.75, 0.7, 0.65, 0.7, 0.6, 0.65)
load2 <- c(0.3, 0.35, 0.4, 0.3, 0.35, 0.25)
f1 <- rnorm(n)
f2 <- rnorm(n)
latent <- outer(f1, load1) + outer(f2, load2) +
  matrix(rnorm(n * d), n) * matrix(sqrt(1 - load1^2 - load2^2), n, d, byrow = TRUE)
k4 <- matrix(0L, n, d)
for (j in 1:d) k4[, j] <- findInterval(latent[, j], c(-0.8, 0.1 * j - 0.3, 0.9))
k2 <- (latent > matrix(seq(-0.6, 0.6, length.out = d), n, d, byrow = TRUE)) * 1L
datasets <- list(k4 = k4, k2 = k2)

one_factor <- list(
  bvt1 = rep("bvt1", d), bvt3 = rep("bvt3", d), bvt5 = rep("bvt5", d), bvt9 = rep("bvt9", d)
)
two_factor <- list(
  bvn = rep("bvn", d), bvt3 = rep("bvt3", d), frk = rep("frk", d), gum = rep("gum", d),
  rgum = rep("rgum", d)
)

cases <- list()
for (data_name in names(datasets)) {
  for (cop_name in names(one_factor)) {
    if (data_name == "k2" && !(cop_name %in% c("bvt3", "bvt9"))) next
    fit <- mle1factor(ordinal = datasets[[data_name]], copF1 = one_factor[[cop_name]], gl = gl1,
                      hessian = TRUE)
    cases[[paste("f1", data_name, cop_name, sep = "_")]] <- list(
      data = data_name, n_factors = 1L, copulas = one_factor[[cop_name]],
      cutpoints = fit$cutpoints, cpar1 = unname(unlist(fit$cpar$f1)), cpar2 = NULL,
      loglik = fit$loglik
    )
  }
  for (cop_name in names(two_factor)) {
    if (data_name == "k2" && !(cop_name %in% c("bvn", "bvt3", "gum"))) next
    t0 <- Sys.time()
    fit <- mle2factor(ordinal = datasets[[data_name]], copF1 = two_factor[[cop_name]],
                      copF2 = two_factor[[cop_name]], gl = gl2, hessian = FALSE)
    cat(data_name, cop_name, format(Sys.time() - t0), "loglik", fit$loglik, "\n")
    cases[[paste("f2", data_name, cop_name, sep = "_")]] <- list(
      data = data_name, n_factors = 2L, copulas = two_factor[[cop_name]],
      cutpoints = fit$cutpoints, cpar1 = unname(unlist(fit$cpar$f1)),
      cpar2 = unname(unlist(fit$cpar$f2)), loglik = fit$loglik
    )
  }
}

res <- list(
  meta = list(case = "v96_factor_copula_two_factors",
              description = "V96: two-factor and t copula models for ordinal items, FactorCopula",
              r_version = R.version.string,
              factorcopula_version = as.character(packageVersion("FactorCopula")),
              converged = TRUE, theta_lim = c(-6, 6), grid_check = c(-6, 6),
              quadpts = list(one_factor = 61, two_factor = 31)),
  responses = list(k4 = k4, k2 = k2), cases = cases
)
path <- file.path(out_dir, "v96_factor_copula_two_factors.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
