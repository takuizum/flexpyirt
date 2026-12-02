# V86 reference values (VALIDATION.md V86, DESIGN.md §39.9, #184): item designs with multiple
# groups and multiple factors, with TAM. Run from the repository root:
#   Rscript validation/r/v86_item_design_groups_reference.R
# Writes tests/reference/v86_item_design_groups.json. CI does not run R; the JSON file is
# committed.
#
# TAM's P(X_i = 1) is proportional to exp(b_i . theta + A[i, 2, ] . xi), so the design row of
# (item i, "d") is A[i, 2, ] and beta = xi (as in V67). The design parameters are common to the
# groups.
#
# Every latent mean is free (beta.fixed = FALSE) and the designs have no intercept column (items
# whose features are all 0 have d = 0 and fix the location). TAM's covariance update centres the
# second moments at the estimated means and only then resets fixed means
# (tam_mml_mstep_regression), so with a mean fixed at 0 its variance is not the maximum-likelihood
# one (VALIDATION.md V86). The grids reach +-8 because TAM's log-likelihood does not renormalize
# the prior on the grid (an offset of the tail mass beyond the grid).
#   "groups":     Rasch LLTM, 10 items, two groups of N = 1000 (tam.mml(A = , group = )), each
#                 N(mu_g, s_g^2).
#   "groups_2pl": 2PL, 10 items with free slopes common to the groups and designed intercepts,
#                 two groups (tam.mml.2pl(A = , group = , irtmodel = "2PL")): the first group
#                 N(mu1, 1), the second N(mu2, s2^2).
#   "twodim":     between-item two-dimensional Rasch LLTM, 12 items, N = 1500
#                 (tam.mml(A = , Q = )): N(mu, Sigma) with mu and Sigma free.
# One dimension: 81 nodes on [-8, 8]; two dimensions: the product of 41 nodes on [-8, 8];
# conv = convD = 1e-10. mirt is not used; setup.R is sourced only so that meta records the
# installed mirt's commit like every reference (tests/test_reference_provenance).
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(TAM)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
nodes1 <- seq(-8, 8, length.out = 81)
nodes2 <- seq(-8, 8, length.out = 41)
ctrl <- function(nodes) {
  list(nodes = nodes, conv = 1e-10, convD = 1e-10, maxiter = 50000, progress = FALSE)
}

draw <- function(eta) {
  matrix(as.integer(runif(length(eta)) < plogis(eta)), nrow(eta), ncol(eta))
}

design_rows <- function(a, items) {
  lapply(seq_along(items), function(i) {
    list(item = items[i], param = "d", values = I(unname(a[i, 2, ])))
  })
}

set.seed(20261202)
cases <- list()

# ---- groups: Rasch LLTM with two groups ------------------------------------------------------
j <- 10; n <- 1000
f1 <- rep(0:1, 5); f2 <- rep(c(0, 0, 1, 1, 0), 2)
feat <- c("f1", "f2")
a <- array(0, dim = c(j, 2, length(feat)))
a[, 2, ] <- cbind(f1, f2)
d <- as.vector(a[, 2, ] %*% c(-0.8, 0.5))
grp <- rep(1:2, each = n)
theta <- c(rnorm(n, 0.3, 1.1), rnorm(n, 0.7, 0.9))
x <- draw(outer(theta, rep(1, j)) + matrix(d, 2 * n, j, byrow = TRUE))
colnames(x) <- sprintf("r%02d", seq_len(j))
m <- tam.mml(x, A = a, group = grp, beta.fixed = FALSE, control = ctrl(nodes1))
cases[["groups"]] <- list(
  items = colnames(x), responses = unname(x), group = grp,
  design = design_rows(a, colnames(x)), features = feat,
  beta = unname(m$xsi$xsi), beta_se_tam = unname(m$xsi$se.xsi),
  means = unname(m$beta[, 1]), variances = unname(m$variance[match(1:2, grp)]),
  loglik = -m$ic$deviance / 2, iterations = m$iter
)

# ---- groups_2pl: 2PL with designed intercepts and two groups ----------------------------------
feat2 <- c("f1", "f2")
a2 <- array(0, dim = c(j, 2, length(feat2)))
a2[, 2, ] <- cbind(f1, f2)
d2 <- as.vector(a2[, 2, ] %*% c(-0.6, 0.4))
slopes <- rlnorm(j, 0, 0.3)
theta2 <- c(rnorm(n, 0.2), rnorm(n, -0.3, 1.3))
x2 <- draw(outer(theta2, slopes) + matrix(d2, 2 * n, j, byrow = TRUE))
colnames(x2) <- sprintf("t%02d", seq_len(j))
m2 <- tam.mml.2pl(x2, A = a2, group = grp, irtmodel = "2PL", beta.fixed = FALSE,
                  control = ctrl(nodes1))
cases[["groups_2pl"]] <- list(
  items = colnames(x2), responses = unname(x2), group = grp,
  design = design_rows(a2, colnames(x2)), features = feat2,
  beta = unname(m2$xsi$xsi), beta_se_tam = unname(m2$xsi$se.xsi),
  slopes = unname(m2$B[, 2, 1]),
  means = unname(m2$beta[, 1]), variances = unname(m2$variance[match(1:2, grp)]),
  loglik = -m2$ic$deviance / 2, iterations = m2$iter
)

# ---- twodim: between-item two-dimensional Rasch LLTM -----------------------------------------
j3 <- 12; n3 <- 1500
f3 <- rep(c(0, 1, 0), 4)
dim_of <- rep(1:2, each = 6)
g3 <- rep(c(0, 0, 1), 4)
feat3 <- c("f1", "f2")
a3 <- array(0, dim = c(j3, 2, length(feat3)))
a3[, 2, ] <- cbind(f3, g3)
d3 <- as.vector(a3[, 2, ] %*% c(0.7, -0.5))
q3 <- cbind(as.numeric(dim_of == 1), as.numeric(dim_of == 2))
sigma <- matrix(c(1.0, 0.5, 0.5, 1.4), 2, 2)
theta3 <- matrix(rnorm(2 * n3), n3, 2) %*% chol(sigma) +
  matrix(c(-0.2, 0.3), n3, 2, byrow = TRUE)
x3 <- draw(theta3 %*% t(q3) + matrix(d3, n3, j3, byrow = TRUE))
colnames(x3) <- sprintf("w%02d", seq_len(j3))
m3 <- tam.mml(x3, A = a3, Q = q3, beta.fixed = FALSE, control = ctrl(nodes2))
cases[["twodim"]] <- list(
  items = colnames(x3), responses = unname(x3), dims = dim_of,
  design = design_rows(a3, colnames(x3)), features = feat3,
  beta = unname(m3$xsi$xsi), beta_se_tam = unname(m3$xsi$se.xsi),
  means = unname(m3$beta[1, ]), covariance = unname(m3$variance), loglik = -m3$ic$deviance / 2, iterations = m3$iter
)

res <- list(
  meta = list(case = "v86_item_design_groups",
              description = "V86: item designs with two groups and two factors, TAM",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), tam_version = as.character(packageVersion("TAM")),
              converged = TRUE, theta_lim = c(-8, 8), grid_check = range(nodes1),
              quadpts = 81, quadpts_2d = 41),
  cases = cases
)
path <- file.path(out_dir, "v86_item_design_groups.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
