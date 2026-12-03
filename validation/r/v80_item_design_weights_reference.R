# V80 reference values (VALIDATION.md V80, DESIGN.md §39.10, #184): item designs with sampling
# weights, with TAM. Run from the repository root:
#   Rscript validation/r/v80_item_design_weights_reference.R
# Writes tests/reference/v80_item_design_weights.json. CI does not run R; the JSON file is
# committed.
#
# TAM maximizes the weighted log-likelihood sum_i w_i log P(x_i) (pweights); flexpyirt's
# fit(weights=) does the same. As in V79, every latent mean is free and the designs have no
# intercept column (TAM's covariance update is not the maximum-likelihood one when a mean is
# fixed), and the grid reaches +-8 (TAM does not renormalize the prior on the grid).
#   "rasch": Rasch LLTM, 12 items, N = 1500, weights U(0.5, 2), N(mu, s^2)
#            (tam.mml(A = , pweights = , beta.fixed = FALSE)).
#   "twopl": 2PL with free slopes and designed intercepts, 10 items, N = 1500, weights
#            U(0.5, 2), N(mu, 1) (tam.mml.2pl(A = , pweights = , irtmodel = "2PL",
#            beta.fixed = FALSE)).
# 81 nodes on [-8, 8]; conv = convD = 1e-10. mirt is not used; setup.R is sourced only so that
# meta records the installed mirt's commit like every reference (tests/test_reference_provenance).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(TAM)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
nodes <- seq(-8, 8, length.out = 81)
ctrl <- list(nodes = nodes, conv = 1e-10, convD = 1e-10, maxiter = 50000, progress = FALSE)

draw <- function(eta) {
  matrix(as.integer(runif(length(eta)) < plogis(eta)), nrow(eta), ncol(eta))
}

design_rows <- function(a, items) {
  lapply(seq_along(items), function(i) {
    list(item = items[i], param = "d", values = I(unname(a[i, 2, ])))
  })
}

set.seed(20261203)
cases <- list()

# ---- rasch: weighted Rasch LLTM ---------------------------------------------------------------
j <- 12; n <- 1500
f1 <- rep(c(0, 1, 0), 4); f2 <- rep(c(0, 0, 1), 4)
a <- array(0, dim = c(j, 2, 2))
a[, 2, ] <- cbind(f1, f2)
d <- as.vector(a[, 2, ] %*% c(-0.7, 0.6))
w <- runif(n, 0.5, 2)
theta <- rnorm(n, 0.2, 1.1)
x <- draw(outer(theta, rep(1, j)) + matrix(d, n, j, byrow = TRUE))
colnames(x) <- sprintf("r%02d", seq_len(j))
m <- tam.mml(x, A = a, pweights = w, beta.fixed = FALSE, control = ctrl)
cases[["rasch"]] <- list(
  items = colnames(x), responses = unname(x), weights = w,
  design = design_rows(a, colnames(x)), features = c("f1", "f2"),
  beta = unname(m$xsi$xsi), beta_se_tam = unname(m$xsi$se.xsi),
  mean = unname(m$beta[1, 1]), variance = unname(m$variance[1, 1]),
  loglik = -m$ic$deviance / 2, iterations = m$iter
)

# ---- twopl: weighted 2PL with designed intercepts ---------------------------------------------
j2 <- 10
g1 <- rep(0:1, 5); g2 <- rep(c(0, 0, 1, 1, 0), 2)
a2 <- array(0, dim = c(j2, 2, 2))
a2[, 2, ] <- cbind(g1, g2)
d2 <- as.vector(a2[, 2, ] %*% c(-0.5, 0.4))
slopes <- rlnorm(j2, 0, 0.3)
w2 <- runif(n, 0.5, 2)
theta2 <- rnorm(n, -0.2)
x2 <- draw(outer(theta2, slopes) + matrix(d2, n, j2, byrow = TRUE))
colnames(x2) <- sprintf("t%02d", seq_len(j2))
m2 <- tam.mml.2pl(x2, A = a2, pweights = w2, irtmodel = "2PL", beta.fixed = FALSE,
                  control = ctrl)
cases[["twopl"]] <- list(
  items = colnames(x2), responses = unname(x2), weights = w2,
  design = design_rows(a2, colnames(x2)), features = c("g1", "g2"),
  beta = unname(m2$xsi$xsi), beta_se_tam = unname(m2$xsi$se.xsi),
  slopes = unname(m2$B[, 2, 1]), mean = unname(m2$beta[1, 1]),
  loglik = -m2$ic$deviance / 2, iterations = m2$iter
)

res <- list(
  meta = list(case = "v80_item_design_weights",
              description = "V80: item designs with sampling weights, TAM pweights",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), tam_version = as.character(packageVersion("TAM")),
              converged = TRUE, theta_lim = c(-8, 8), grid_check = range(nodes), quadpts = 81),
  cases = cases
)
path <- file.path(out_dir, "v80_item_design_weights.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
