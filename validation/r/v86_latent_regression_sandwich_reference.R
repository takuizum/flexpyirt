# V86 reference values (VALIDATION.md V86, DESIGN.md §34.13, #179): cross-product and sandwich
# standard errors of latent-regression fits, recomputed in R without mirt. Run from the
# repository root:
#   Rscript validation/r/v86_latent_regression_sandwich_reference.R
# Writes tests/reference/v86_latent_regression_sandwich.json. CI does not run R; the JSON file is
# committed.
#
# mirt's latent-regression SEs are not reliable (V62), and mirt has no sampling weights or clusters
# with covdata, so the reference is an independent R implementation of the discretized marginal
# log-likelihood that flexpyirt maximizes (DESIGN.md §34.4): a 2PL with
# P(y = 1 | theta) = plogis(a' theta + d) on an equispaced product grid, and each person's prior
# N(mu_g + B' x_i, Sigma_g) normalized on the grid. The estimates maximize the (weighted)
# log-likelihood (nlminb on numDeriv gradients, then Newton steps on the numDeriv Hessian); the
# per-person scores s_i are numDeriv::jacobian of the per-person log-likelihoods, and
#   crossprod:  (sum_i w_i s_i s_i')^-1                      (w_i = 1 unweighted)
#   sandwich:   H^-1 M H^-1,  H = -Hessian of sum_i w_i l_i,
#               M = sum_i w_i^2 s_i s_i'                     (no clusters)
#               M = G/(G-1) sum_c u_c u_c',  u_c = sum_{i in c} w_i s_i   (clusters)
# (Huber, 1967; White, 1982; Binder, 1983).
#
# Cases:
#   "groups": two groups A/B (A: mean 0, var 1; B: mean free, var 1), 2PL with 8 items equal across
#             groups, shared coefficients of x1 ~ N(0, 1) and x2 ~ Bernoulli(0.5), N = 600, 41
#             points on [-6, 6]; unweighted (crossprod, sandwich) and with sampling weights
#             U(0.5, 2) and 40 clusters (crossprod, sandwich, cluster sandwich).
#   "factors": one group, two correlated factors (items 1-4 on F1, 5-8 on F2), both covariates on
#             both factors, N = 500, 21 points per factor on [-5, 5]; unweighted crossprod and
#             sandwich.
# mirt is not used, so this script is not in run_references.sh and is rerun by hand. setup.R is
# sourced so that meta records the installed mirt's commit like every reference in
# tests/reference/.
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(numDeriv)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Per-person log-likelihoods l_i(par) of a confirmatory 2PL with a latent regression.
# `unpack(par)` returns list(a = (J, D), d = (J,), mu = (G, D), sigma = list of (D, D),
# beta_t = (D, C)) and `grid` the (Q, D) nodes.
person_loglik <- function(par, unpack, y, x, group, grid) {
  p <- unpack(par)
  eta <- grid %*% t(p$a) + matrix(p$d, nrow(grid), length(p$d), byrow = TRUE)  # (Q, J)
  lp1 <- plogis(eta, log.p = TRUE)
  lp0 <- plogis(-eta, log.p = TRUE)
  obs <- !is.na(y)
  y1 <- ifelse(obs & y == 1, 1, 0)
  y0 <- ifelse(obs & y == 0, 1, 0)
  item <- y1 %*% t(lp1) + y0 %*% t(lp0)  # (N, Q)
  mean_i <- p$mu[group, , drop = FALSE] + x %*% t(p$beta_t)  # (N, D)
  lw <- matrix(0, nrow(y), nrow(grid))
  for (g in unique(group)) {
    rows <- which(group == g)
    prec <- solve(p$sigma[[g]])
    m <- mean_i[rows, , drop = FALSE]
    # -(theta_q - m_i)' P (theta_q - m_i) / 2 for all (i, q)
    lw[rows, ] <- -0.5 * (matrix(rowSums((grid %*% prec) * grid), length(rows), nrow(grid),
                                 byrow = TRUE) -
                            2 * m %*% prec %*% t(grid) + rowSums((m %*% prec) * m))
  }
  lse <- function(z) {
    mx <- apply(z, 1, max)
    mx + log(rowSums(exp(z - mx)))
  }
  lw <- lw - lse(lw)  # each person's prior normalized on the grid
  lse(lw + item)
}

fit_case <- function(start, unpack, y, x, group, grid, w) {
  total <- function(par) sum(w * person_loglik(par, unpack, y, x, group, grid))
  opt <- nlminb(start, function(p) -total(p), gradient = function(p) -grad(total, p),
                control = list(eval.max = 2000, iter.max = 1000, rel.tol = 1e-14))
  par <- opt$par
  for (k in 1:3) {  # Newton polish
    h <- hessian(total, par)
    par <- par - solve(h, grad(total, par))
  }
  h <- hessian(total, par)
  scores <- jacobian(function(p) person_loglik(p, unpack, y, x, group, grid), par)  # (N, K)
  list(par = par, hessian = h, scores = scores, loglik = total(par),
       max_grad = max(abs(grad(total, par))))
}

ses <- function(f, w, cluster = NULL) {
  bread <- solve(-f$hessian)
  cp <- crossprod(f$scores * sqrt(w))
  meat <- if (is.null(cluster)) {
    crossprod(f$scores * w)
  } else {
    u <- rowsum(f$scores * w, cluster)
    nrow(u) / (nrow(u) - 1) * crossprod(u)
  }
  list(crossprod = sqrt(diag(solve(cp))), sandwich = sqrt(diag(bread %*% meat %*% bread)))
}

simulate_2pl <- function(theta, a, d) {
  p <- plogis(theta %*% t(a) + matrix(d, nrow(theta), length(d), byrow = TRUE))
  matrix(as.numeric(runif(length(p)) < p), nrow(p))
}

set.seed(20261203)
cases <- list()

# --- Two groups, one factor -------------------------------------------------------------------
n <- 600; j <- 8
group <- rep(1:2, each = n / 2)
x <- cbind(x1 = rnorm(n), x2 = rbinom(n, 1, 0.5))
theta <- matrix(c(0, 0.4)[group] + x %*% c(0.5, -0.6) + rnorm(n))
a_true <- rlnorm(j, 0.1, 0.25); d_true <- rnorm(j)
y <- simulate_2pl(theta, matrix(a_true), d_true)
w <- runif(n, 0.5, 2)
cluster <- sample(rep(1:40, length.out = n))
grid <- matrix(seq(-6, 6, length.out = 41))
names_groups <- c(sprintf("q%d.a", 1:j), sprintf("q%d.d", 1:j), "B.mean", "beta_x1", "beta_x2")
unpack_groups <- function(par) {
  list(a = matrix(par[1:j]), d = par[(j + 1):(2 * j)], mu = matrix(c(0, par[2 * j + 1])),
       sigma = list(matrix(1), matrix(1)), beta_t = matrix(par[2 * j + 2:3], 1))
}
start <- c(rep(1, j), rep(0, j), 0, 0, 0)
f_u <- fit_case(start, unpack_groups, y, x, group, grid, rep(1, n))
f_w <- fit_case(f_u$par, unpack_groups, y, x, group, grid, w)
cases[["groups"]] <- list(
  responses = unname(y), covdata = list(x1 = unname(x[, 1]), x2 = unname(x[, 2])),
  group = c("A", "B")[group], weights = w, cluster = cluster,
  n_points = nrow(grid), bounds = c(-6, 6), names = names_groups,
  unweighted = c(list(estimate = f_u$par, loglik = f_u$loglik, max_grad = f_u$max_grad),
                 ses(f_u, rep(1, n))),
  weighted = c(list(estimate = f_w$par, loglik = f_w$loglik, max_grad = f_w$max_grad),
               ses(f_w, w), list(sandwich_cluster = ses(f_w, w, cluster)$sandwich))
)

# --- Two correlated factors -------------------------------------------------------------------
n <- 500; j <- 8
x <- cbind(x1 = rnorm(n), x2 = rbinom(n, 1, 0.5))
b <- cbind(c(0.5, 0.3), c(-0.4, 0.6))  # (C, D)
sigma <- matrix(c(1, 0.4, 0.4, 1), 2)
theta <- x %*% b + matrix(rnorm(2 * n), n) %*% chol(sigma)
a_true <- matrix(0, j, 2); a_true[1:4, 1] <- rlnorm(4, 0.2, 0.2); a_true[5:8, 2] <- rlnorm(4, 0.2, 0.2)
y <- simulate_2pl(theta, a_true, rnorm(j))
nodes <- seq(-5, 5, length.out = 21)
grid <- as.matrix(expand.grid(nodes, nodes))
names_factors <- c(sprintf("q%d.a%d", 1:j, rep(1:2, each = 4)), sprintf("q%d.d", 1:j), "cor_12",
                   "beta_x1_1", "beta_x2_1", "beta_x1_2", "beta_x2_2")
unpack_factors <- function(par) {
  a <- matrix(0, j, 2); a[1:4, 1] <- par[1:4]; a[5:8, 2] <- par[5:8]
  rho <- par[2 * j + 1]
  list(a = a, d = par[(j + 1):(2 * j)], mu = matrix(0, 1, 2),
       sigma = list(matrix(c(1, rho, rho, 1), 2)),
       beta_t = matrix(par[2 * j + 2:5], 2, byrow = TRUE))
}
start <- c(rep(1, j), rep(0, j), 0.2, 0, 0, 0, 0)
f_f <- fit_case(start, unpack_factors, y, x, rep(1, n), grid, rep(1, n))
cases[["factors"]] <- list(
  responses = unname(y), covdata = list(x1 = unname(x[, 1]), x2 = unname(x[, 2])),
  n_points = length(nodes), bounds = c(-5, 5), names = names_factors,
  unweighted = c(list(estimate = f_f$par, loglik = f_f$loglik, max_grad = f_f$max_grad),
                 ses(f_f, rep(1, n)))
)

res <- list(
  meta = list(case = "v86_latent_regression_sandwich",
              description = paste("V86: crossprod / sandwich / cluster-sandwich SEs of latent",
                                  "regressions from an R marginal likelihood and numDeriv scores"),
              r_version = R.version.string,
              mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
              numDeriv_version = as.character(packageVersion("numDeriv")),
              converged = max(f_u$max_grad, f_w$max_grad, f_f$max_grad) < 1e-5),
  cases = cases
)
path <- file.path(out_dir, "v86_latent_regression_sandwich.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
for (nm in names(cases)) cat(nm, "done\n")
cat("max |grad|:", f_u$max_grad, f_w$max_grad, f_f$max_grad, "\n")
