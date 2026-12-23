# V69b reference values (VALIDATION.md V69, DESIGN.md §34.11, #179): latent regression with
# multiple groups. Run from the repository root:
#   Rscript validation/r/v69_latent_regression_groups_reference.R
# Writes tests/reference/v69_latent_regression_groups.json. CI does not run R; the JSON file is
# committed.
#
# mirt's multipleGroup() stops with "latent regression models not supported for multiple group
# yet" when given `formula =`, so the multiple-group model is checked through equivalent models:
#
#   Data: two groups A (reference) and B, N = 1000 each, 2PL with 10 items equal across groups,
#   x1 ~ N(0, 1) (N(0.3, 1) in B), x2 ~ Bernoulli(0.5), 5% MCAR missing;
#   theta = 0.6 x1 - 0.5 x2 + e in A and 0.4 + 0.8 x1 - 0.5 x2 + 1.2 e in B.
#
#   "shared":   B's intercept free, both residual variances fixed at 1, beta shared. This is
#               mirt(dat, 1, covdata = data.frame(gB, x1, x2), formula = ~ gB + x1 + x2) with
#               the dummy gB = 1 in B: B's intercept is the coefficient of gB.
#   "by_group": the same with group-specific coefficients: formula = ~ gB * (x1 + x2), so
#               beta_B = beta_A + the coefficients of gB:x1 and gB:x2.
#   "free_var": "by_group" with B's residual variance free as well, which no single-group mirt
#               model expresses.
#               The reference is the maximizer of an R implementation of the marginal
#               log-likelihood (2PL items, per-person normal prior normalized on the grid as in
#               mirt and flexpyirt, DESIGN.md §34.4) with its analytic gradient, by nlminb(). The
#               R function is first checked against mirt: with B's variance at 1 it must give
#               mirt's log-likelihood of "shared" at mirt's estimates and at perturbed values.
#
# As in v62_latent_regression_reference.R: optimizer = "NR", accelerate = "none", TOL = 1e-10,
# 101 points on [-10, 10] (wide enough that no prior is cut off: since 1.49 mirt divides the persons'
# normal densities by the sum of the N(0, 1) density on the grid, not their own sum); mirt's SEs are
# not used (VALIDATION.md V62). Each case stores the
# log-likelihood at 6 parameter vectors around the estimates (mirt's for "shared" and
# "by_group", the R function's for "free_var") and EAP / MAP scores (mirt's fscores(); for
# "free_var" the EAP from the R function).
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
common <- list(TOL = 1e-10, accelerate = "none", optimizer = "NR", verbose = FALSE)
quad <- list(quadpts = 101, theta_lim = c(-10, 10))
tech <- list(NCYCLES = 50000, theta_lim = quad$theta_lim)
nodes <- seq(quad$theta_lim[1], quad$theta_lim[2], length.out = quad$quadpts)

set.seed(20261201)
n_g <- 1000; j <- 10
group <- rep(c("A", "B"), each = n_g)
gB <- as.numeric(group == "B")
x1 <- rnorm(2 * n_g, mean = 0.3 * gB)
x2 <- rbinom(2 * n_g, 1, 0.5)
theta <- 0.4 * gB + (0.6 + 0.2 * gB) * x1 - 0.5 * x2 + rnorm(2 * n_g) * (1 + 0.2 * gB)
a_true <- rlnorm(j, 0, 0.3); d_true <- rnorm(j)
dat <- as.data.frame(simdata(matrix(a_true), matrix(d_true), 2 * n_g, itemtype = "2PL",
                             Theta = matrix(theta)))
colnames(dat) <- sprintf("q%02d", seq_len(j))
dat[matrix(runif(2 * n_g * j) < 0.05, 2 * n_g, j)] <- NA
y <- as.matrix(dat)
covdata <- data.frame(gB = gB, x1 = x1, x2 = x2)

# --- R marginal log-likelihood ---------------------------------------------------------------
# par = (a_1..a_J, d_1..d_J, mean_B, var_B, beta_A (x1, x2), beta_B (x1, x2)); A's intercept 0,
# A's variance 1. Returns the log-likelihood with the gradient as attribute.
loglik_r <- function(par, grad = FALSE) {
  a <- par[1:j]; d <- par[j + 1:j]
  mean_b <- par[2 * j + 1]; var_b <- par[2 * j + 2]
  beta_a <- par[2 * j + 3:4]; beta_b <- par[2 * j + 5:6]
  X <- cbind(x1, x2)
  m <- ifelse(gB == 1, mean_b + X %*% beta_b, X %*% beta_a)
  v <- ifelse(gB == 1, var_b, 1)
  # Normalized prior weights per person on the grid (N x Q).
  logphi <- -0.5 * outer(m, nodes, function(mm, q) (q - mm)^2) / v
  logphi <- logphi - apply(logphi, 1, max)
  w <- exp(logphi); w <- w / rowSums(w)
  # Item log-likelihood (N x Q).
  eta <- outer(d, rep(1, length(nodes))) + outer(a, nodes)  # J x Q
  p <- plogis(eta)
  obs <- !is.na(y)
  y0 <- ifelse(obs, y, 0)
  ll_item <- (y0 * obs) %*% log(p) + ((1 - y0) * obs) %*% log1p(-p)
  lj <- ll_item + log(w)
  mx <- apply(lj, 1, max)
  li <- mx + log(rowSums(exp(lj - mx)))
  val <- sum(li)
  if (!grad) return(val)
  h <- exp(lj - li)  # posterior N x Q
  # Items: d/dd_j = sum_i sum_q h_iq obs_ij (y_ij - p_jq); d/da_j adds theta_q.
  resid_d <- numeric(j); resid_a <- numeric(j)
  for (k in seq_len(j)) {
    r <- (obs[, k] * y0[, k]) - outer(obs[, k], p[k, ])  # N x Q
    resid_d[k] <- sum(h * r)
    resid_a[k] <- sum(h * r * rep(nodes, each = nrow(h)))
  }
  # Latent: d log L_i / d m_i = (E_h[theta] - E_w[theta]) / v,
  #         d log L_i / d v   = (E_h[(theta - m)^2] - E_w[(theta - m)^2]) / (2 v^2).
  eh <- h %*% nodes; ew <- w %*% nodes
  dev2 <- outer(as.vector(m), nodes, function(mm, q) (q - mm)^2)
  dm <- as.vector(eh - ew) / v
  dv <- (rowSums(h * dev2) - rowSums(w * dev2)) / (2 * v^2)
  g <- c(resid_a, resid_d,
         sum(dm[gB == 1]), sum(dv[gB == 1]),
         colSums(X[gB == 0, ] * dm[gB == 0]), colSums(X[gB == 1, ] * dm[gB == 1]))
  attr(val, "gradient") <- g
  val
}

eap_r <- function(par) {
  a <- par[1:j]; d <- par[j + 1:j]
  X <- cbind(x1, x2)
  m <- ifelse(gB == 1, par[2 * j + 1] + X %*% par[2 * j + 5:6], X %*% par[2 * j + 3:4])
  v <- ifelse(gB == 1, par[2 * j + 2], 1)
  logw <- -0.5 * outer(as.vector(m), nodes, function(mm, q) (q - mm)^2) / v
  p <- plogis(outer(d, rep(1, length(nodes))) + outer(a, nodes))
  obs <- !is.na(y); y0 <- ifelse(obs, y, 0)
  lj <- (y0 * obs) %*% log(p) + ((1 - y0) * obs) %*% log1p(-p) + logw
  h <- exp(lj - apply(lj, 1, max)); h <- h / rowSums(h)
  mu <- as.vector(h %*% nodes)
  list(theta = mu, se = sqrt(as.vector(h %*% nodes^2) - mu^2))
}

# --- mirt cases ------------------------------------------------------------------------------
run_mirt <- function(formula) {
  args <- c(list(dat, 1, itemtype = "2PL", covdata = covdata, formula = formula,
                 quadpts = quad$quadpts, technical = tech), common)
  elapsed <- system.time(m <- do.call(mirt, c(args, list(SE = FALSE))))[["elapsed"]]
  sv <- mod2values(m)
  est <- which(sv$est)
  perturbed <- lapply(seq_len(6), function(k) {
    v <- sv
    v$value[est] <- v$value[est] + rnorm(length(est), 0, 0.03)
    v$est <- FALSE
    mm <- do.call(mirt, c(args, list(pars = v)))
    list(values = v$value[est], loglik = extract.mirt(mm, "logLik"))
  })
  eap <- fscores(m, method = "EAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
                 theta_lim = quad$theta_lim)
  map <- fscores(m, method = "MAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
                 theta_lim = quad$theta_lim)
  list(
    model = m,
    out = list(
      meta = list(converged = extract.mirt(m, "converged"),
                  iterations = extract.mirt(m, "iterations"), elapsed_seconds = elapsed,
                  grid_check = range(m@Model$Theta), formula = deparse(formula)),
      loglik = extract.mirt(m, "logLik"),
      estimated = list(item = sv$item[est], name = sv$name[est], value = sv$value[est]),
      perturbed = perturbed,
      eap = list(theta = unname(eap[, "F1"]), se = unname(eap[, "SE_F1"])),
      map = list(theta = unname(map[, "F1"]), se = unname(map[, "SE_F1"]))
    )
  )
}

shared <- run_mirt(~ gB + x1 + x2)
by_group <- run_mirt(~ gB * (x1 + x2))

# R parameter vector from mirt's estimated values of "shared" (B's variance 1).
r_par_from_shared <- function(est) {
  val <- function(item, name) est$value[est$item == item & est$name == name]
  a <- sapply(colnames(dat), function(it) val(it, "a1"))
  d <- sapply(colnames(dat), function(it) val(it, "d"))
  b <- c(val("BETA", "F1_x1"), val("BETA", "F1_x2"))
  unname(c(a, d, val("BETA", "F1_gB"), 1, b, b))
}

# Check the R function against mirt (it must be the same function).
est_shared <- shared$out$estimated
r_check <- c(abs(loglik_r(r_par_from_shared(est_shared)) - shared$out$loglik),
             vapply(shared$out$perturbed, function(pt) {
               e <- est_shared; e$value <- pt$values
               abs(loglik_r(r_par_from_shared(e)) - pt$loglik)
             }, numeric(1)))
stopifnot(max(r_check) < 1e-8)

# Check the analytic gradient against central differences at a point off the optimum.
p0 <- r_par_from_shared(est_shared); p0[2 * j + 2] <- 1.3
g_an <- attr(loglik_r(p0, grad = TRUE), "gradient")
g_fd <- vapply(seq_along(p0), function(k) {
  e <- numeric(length(p0)); e[k] <- 1e-5
  (loglik_r(p0 + e) - loglik_r(p0 - e)) / 2e-5
}, numeric(1))
stopifnot(max(abs(g_an - g_fd)) < 1e-4)

# --- free_var: maximize the R function -------------------------------------------------------
lower <- c(rep(-Inf, 2 * j + 1), 1e-4, rep(-Inf, 4))
# nlminb stops on its relative-change test while the largest gradient element is still about
# 2e-5 (the log-likelihood is about -1e4); two Newton steps with a central-difference Hessian of
# the analytic gradient then bring it below 1e-8.
opt <- nlminb(p0, function(p) -loglik_r(p),
              gradient = function(p) -attr(loglik_r(p, grad = TRUE), "gradient"),
              lower = lower, control = list(rel.tol = 1e-13, x.tol = 1e-10, eval.max = 5000,
                                            iter.max = 5000))
stopifnot(opt$convergence == 0)
grad_r <- function(p) attr(loglik_r(p, grad = TRUE), "gradient")
par_hat <- opt$par
for (step in 1:2) {
  hess <- vapply(seq_along(par_hat), function(k) {
    e <- numeric(length(par_hat)); e[k] <- 1e-5
    (grad_r(par_hat + e) - grad_r(par_hat - e)) / 2e-5
  }, numeric(length(par_hat)))
  par_hat <- par_hat - solve(0.5 * (hess + t(hess)), grad_r(par_hat))
  cat("Newton step", step, "max |gradient|", max(abs(grad_r(par_hat))), "\n")
}
opt$par <- par_hat
opt$objective <- -loglik_r(par_hat)
g_opt <- grad_r(par_hat)
stopifnot(max(abs(g_opt)) < 1e-7)
fv_perturbed <- lapply(seq_len(6), function(k) {
  v <- opt$par + rnorm(length(opt$par), 0, 0.03)
  list(values = v, loglik = loglik_r(v))
})
fv_eap <- eap_r(opt$par)
par_names <- c(paste0(colnames(dat), ".a"), paste0(colnames(dat), ".d"), "B.mean", "B.var",
               "A.beta_x1", "A.beta_x2", "B.beta_x1", "B.beta_x2")

res <- list(
  meta = list(
    case = "v69_latent_regression_groups",
    description = paste(
      "V69b: two-group latent regression, 2PL 10 items equal across groups, N = 2 x 1000,",
      "x1 normal, x2 binary, 5% missing; mirt single-group fits with a group dummy and an",
      "R marginal likelihood for the free residual variance"
    ),
    r_version = R.version.string,
    mirt_version = mirt_version_string(),
    mirt_sha = mirt_commit_sha(),
    theta_lim = quad$theta_lim,
    quadpts = quad$quadpts,
    grid_check = shared$out$meta$grid_check,
    converged = isTRUE(shared$out$meta$converged) && isTRUE(by_group$out$meta$converged),
    r_function_vs_mirt_max_abs = max(r_check),
    gradient_check_max_abs = max(abs(g_an - g_fd))
  ),
  items = colnames(dat),
  group = group,
  responses = unname(y),
  covdata = list(x1 = x1, x2 = x2),
  shared = shared$out,
  by_group = by_group$out,
  free_var = list(
    meta = list(converged = opt$convergence == 0, iterations = opt$iterations,
                max_abs_gradient = max(abs(g_opt))),
    names = par_names,
    estimate = opt$par,
    loglik = -opt$objective,
    perturbed = fv_perturbed,
    eap = fv_eap
  )
)
path <- file.path(out_dir, "v69_latent_regression_groups.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
cat("shared loglik", shared$out$loglik, " by_group loglik", by_group$out$loglik,
    " free_var loglik", -opt$objective, "\n")
cat("R function vs mirt", max(r_check), " gradient check", max(abs(g_an - g_fd)), "\n")
print(setNames(round(opt$par, 4), par_names))
