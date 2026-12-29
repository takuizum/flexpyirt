# V87 reference values (VALIDATION.md V87, DESIGN.md §34.14, #179): statistics of a fitted latent
# regression that use the persons' priors. Run from the repository root:
#   Rscript validation/r/v87_latent_regression_downstream_reference.R
# Writes tests/reference/v87_latent_regression_downstream.json. CI does not run R; the JSON file is
# committed.
#
# One case: 2PL, 10 items, N = 1000, theta_i ~ N(0.6 x1 - 0.8 x2, 1), x1 ~ N(0, 1),
# x2 ~ Bernoulli(0.5), complete data; mirt(covdata =, formula = ~ x1 + x2) with 101 points on
# [-10, 10], TOL = 1e-10. The grid is wide because mirt (since 1.49) divides the persons' normal
# densities by the sum of the N(0, 1) density on the grid instead of their own sum: the two agree only
# when no person's prior is cut off by the grid.
#
# From mirt (which uses each person's prior for these): itemfit() infit / outfit (EAP scores),
# personfit() and testinfo().
# mirt's itemfit() S_X2 and fscores(method = "EAPsum") ignore the covariates of a latent regression
# (they pass only the group parameters, the residual N(0, 1), to mirt:::EAPsum), and its M2() and
# residuals(type = "LD") stop ("not yet supported"). These and the JSI are recomputed in R from
# mirt's estimates, with each person's prior N(x_i' beta, 1) normalized on the same grid
# (DESIGN.md §34.4); mirt's covariate-free S_X2 and EAPsum are recorded for the record only:
#   - S-X2 (Orlando & Thissen, 2000): E(s, k) = n_s sum_q w_bar_q P_jk L_(-j)(s - k) /
#     sum_q w_bar_q L(s) with the persons' prior mixture w_bar (Lord-Wingersky recursion in R),
#     collapsed by mirt's own mirt:::collapseCells() (mincell = 1); df = kept cells - rows - 2.
#   - EAPsum: each person's posterior given their summed score and their prior,
#     sum_q theta_q L(s_i | theta_q) w_iq / sum_q L(s_i | theta_q) w_iq.
#   - LD X2 / G2 (Chen & Thissen, 1997): E_ab = sum_i sum_q w_iq P_ia(theta_q) P_jb(theta_q).
#   - M2 (Maydeu-Olivares & Joe, 2005) with first- and second-order margins:
#     pi_bar = N^-1 sum_i pi_i; Gamma = N^-1 sum_i (E_i[m m'] - pi_i pi_i') (the covariance of
#     sqrt(N)(p - pi_bar) given the covariates); Delta = d pi_bar / d eta (numDeriv, items and
#     coefficients); M2 = N r' Dc (Dc' Gamma Dc)^-1 Dc' r with Dc the orthogonal complement of
#     Delta, df = s - q.
#   - JSI (Edwards, Houts & Cai, 2018) for the removal of items 1-4: the slopes of mirt refits
#     without item j, and their SEs from numDeriv::hessian of the R marginal log-likelihood
#     (which equals mirt's at mirt's estimates; recorded in `loglik_check`).
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
  library(numDeriv)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quad <- list(quadpts = 101, theta_lim = c(-10, 10))
common <- list(TOL = 1e-10, accelerate = "none", optimizer = "NR", verbose = FALSE,
               quadpts = quad$quadpts,
               technical = list(NCYCLES = 50000, theta_lim = quad$theta_lim))
grid <- seq(quad$theta_lim[1], quad$theta_lim[2], length.out = quad$quadpts)

set.seed(20261204)
n <- 1000; j <- 10
covdata <- data.frame(x1 = rnorm(n), x2 = rbinom(n, 1, 0.5))
theta <- 0.6 * covdata$x1 - 0.8 * covdata$x2 + rnorm(n)
dat <- as.data.frame(simdata(matrix(rlnorm(j, 0.1, 0.3)), matrix(rnorm(j)), n, itemtype = "2PL",
                             Theta = matrix(theta)))
colnames(dat) <- sprintf("q%02d", seq_len(j))
x <- as.matrix(covdata)
y <- as.matrix(dat)

fit_mirt <- function(d) {
  do.call(mirt, c(list(d, 1, itemtype = "2PL", covdata = covdata, formula = ~ x1 + x2), common))
}
m <- fit_mirt(dat)
stopifnot(extract.mirt(m, "converged"))
cf <- coef(m, simplify = TRUE)
a <- unname(cf$items[, "a1"]); d <- unname(cf$items[, "d"])
beta <- unname(cf$lr.betas[c("x1", "x2"), "F1"])

# Persons' priors on the grid and item traces ------------------------------------------------
prior_weights <- function(beta) {
  lw <- -0.5 * outer(as.vector(x %*% beta), grid, function(m, t) (t - m)^2)
  w <- exp(lw - apply(lw, 1, max))
  w / rowSums(w)
}
traces <- function(a, d) plogis(outer(grid, a) + matrix(d, length(grid), length(a), byrow = TRUE))
loglik_r <- function(a, d, beta, items = seq_len(j)) {
  w <- prior_weights(beta)
  p <- traces(a, d)[, items, drop = FALSE]
  yy <- y[, items, drop = FALSE]
  like <- exp(yy %*% t(log(p)) + (1 - yy) %*% t(log(1 - p)))  # (N, Q)
  sum(log(rowSums(w * like)))
}
loglik_check <- loglik_r(a, d, beta) - extract.mirt(m, "logLik")

w <- prior_weights(beta)
w_bar <- colMeans(w)
p1 <- traces(a, d)  # (Q, J)

# LD X2 / G2 ---------------------------------------------------------------------------------
pairs <- t(combn(j, 2))
ld <- t(apply(pairs, 1, function(ij) {
  pi_ab <- matrix(0, 2, 2)
  for (u in 0:1) for (v in 0:1) {
    pu <- if (u == 1) p1[, ij[1]] else 1 - p1[, ij[1]]
    pv <- if (v == 1) p1[, ij[2]] else 1 - p1[, ij[2]]
    pi_ab[u + 1, v + 1] <- sum(w_bar * pu * pv)
  }
  e <- n * pi_ab
  o <- unclass(table(factor(y[, ij[1]], 0:1), factor(y[, ij[2]], 0:1)))
  c(x2 = sum((o - e)^2 / e), g2 = 2 * sum(ifelse(o > 0, o * log(o / e), 0)))
}))

# M2 -----------------------------------------------------------------------------------------
margins_items <- c(lapply(seq_len(j), function(i) i),
                   lapply(seq_len(nrow(pairs)), function(k) pairs[k, ]))
s <- length(margins_items)
margin_nodes <- function(p) sapply(margins_items, function(it) apply(p[, it, drop = FALSE], 1, prod))
pi_bar_of <- function(par) {
  aa <- par[1:j]; dd <- par[(j + 1):(2 * j)]; bb <- par[2 * j + 1:2]
  as.vector(colMeans(prior_weights(bb)) %*% margin_nodes(traces(aa, dd)))
}
par <- c(a, d, beta)
pi_i <- w %*% margin_nodes(p1)  # (N, s)
pi_bar <- colMeans(pi_i)
second <- matrix(0, s, s)
for (u in seq_len(s)) for (v in u:s) {
  items <- union(margins_items[[u]], margins_items[[v]])
  second[u, v] <- second[v, u] <- sum(w_bar * apply(p1[, items, drop = FALSE], 1, prod))
}
gamma <- second - crossprod(pi_i) / n
delta <- jacobian(pi_bar_of, par)
q <- ncol(delta)
dc <- qr.Q(qr(delta), complete = TRUE)[, (q + 1):s]
obs <- c(colMeans(y),
         sapply(seq_len(nrow(pairs)), function(k) mean(y[, pairs[k, 1]] * y[, pairs[k, 2]])))
r <- obs - pi_bar
m2 <- n * as.numeric(t(r) %*% dc %*% solve(t(dc) %*% gamma %*% dc, t(dc) %*% r))
m2_df <- s - q

# JSI for the removal of items 1-4 -----------------------------------------------------------
jsi <- lapply(1:4, function(removed) {
  keep <- setdiff(seq_len(j), removed)
  mj <- fit_mirt(dat[, keep])
  cj <- coef(mj, simplify = TRUE)
  aj <- unname(cj$items[, "a1"]); dj <- unname(cj$items[, "d"])
  bj <- unname(cj$lr.betas[c("x1", "x2"), "F1"])
  k <- length(keep)
  ll <- function(p) loglik_r(replace(a, keep, p[1:k]), replace(d, keep, p[k + 1:k]),
                             p[2 * k + 1:2], items = keep)
  h <- hessian(ll, c(aj, dj, bj))
  se <- sqrt(diag(solve(-h)))[1:k]
  list(removed = removed, items = keep, a_refit = aj, se_refit = se,
       jsi = (a[keep] - aj) / se, max_grad = max(abs(grad(ll, c(aj, dj, bj)))))
})

# S-X2 and EAPsum with the persons' priors ----------------------------------------------------
lord_wingersky <- function(p) {  # (Q, J) P(y = 1) -> (Q, J + 1) P(sum = 0..J)
  out <- cbind(1 - p[, 1], p[, 1])
  if (ncol(p) > 1) for (k in 2:ncol(p)) {
    out <- cbind(out * (1 - p[, k]), 0) + cbind(0, out * p[, k])
  }
  out
}
l_all <- lord_wingersky(p1)
obs_tables <- mirt:::makeObstables(y, rep(2L, j), which.items = seq_len(j))
expected <- lapply(seq_len(j), function(i) {
  l_rest <- lord_wingersky(p1[, -i, drop = FALSE])
  sums <- 1:(j - 1)
  denom <- as.vector(w_bar %*% l_all[, sums + 1])
  e1 <- as.vector(w_bar %*% (p1[, i] * l_rest[, sums]))
  e0 <- as.vector(w_bar %*% ((1 - p1[, i]) * l_rest[, sums + 1]))
  cbind(e0, e1) / denom * rowSums(obs_tables[[i]])
})
coll <- mirt:::collapseCells(obs_tables, expected, mincell = 1)
sx2_cov <- sapply(seq_len(j), function(i) sum((coll$O[[i]] - coll$E[[i]])^2 / coll$E[[i]],
                                               na.rm = TRUE))
sx2_df <- sapply(seq_len(j), function(i) sum(!is.na(coll$E[[i]])) - nrow(coll$E[[i]]) - 2)
sum_score <- rowSums(y)
post <- w * t(l_all[, sum_score + 1])  # (N, Q)
eapsum_theta <- as.vector(post %*% grid) / rowSums(post)
eapsum_se <- sqrt(as.vector(post %*% grid^2) / rowSums(post) - eapsum_theta^2)

# mirt's own statistics ----------------------------------------------------------------------
sx2 <- itemfit(m)
# EAP scores on the fit's grid: itemfit() and personfit() would score on mirt's default [-6, 6].
theta_eap <- fscores(m, method = "EAP", quadpts = quad$quadpts, theta_lim = quad$theta_lim)
inf <- itemfit(m, fit_stats = "infit", Theta = theta_eap)
pf <- personfit(m, Theta = theta_eap)
eapsum <- fscores(m, method = "EAPsum", full.scores = TRUE, full.scores.SE = TRUE)
ti <- testinfo(m, Theta = matrix(c(-1, 0, 1)))

res <- list(
  meta = list(case = "v87_latent_regression_downstream",
              description = paste("V87: item / person fit, EAPsum, LD, M2 and JSI of a",
                                  "latent-regression 2PL"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), TOL = 1e-10, quadpts = quad$quadpts,
              theta_lim = quad$theta_lim, grid_check = range(m@Model$Theta),
              converged = extract.mirt(m, "converged"),
              numDeriv_version = as.character(packageVersion("numDeriv"))),
  items = colnames(dat), covariates = I(c("x1", "x2")),
  responses = unname(y), covdata = lapply(as.list(covdata), unname),
  loglik = extract.mirt(m, "logLik"), loglik_check = loglik_check,
  estimates = list(a = a, d = d, beta = beta),
  s_x2 = list(stat = sx2_cov, df = sx2_df,
              p = pchisq(sx2_cov, sx2_df, lower.tail = FALSE)),
  mirt_s_x2_residual_prior = list(stat = sx2$S_X2, df = sx2$df.S_X2),
  infit = list(infit = inf$infit, outfit = inf$outfit, z_infit = inf$z.infit,
               z_outfit = inf$z.outfit),
  personfit = list(zh = pf$Zh, infit = pf$infit, outfit = pf$outfit),
  eapsum = list(theta = eapsum_theta, se = eapsum_se),
  mirt_eapsum_residual_prior = list(theta = unname(eapsum[, "F1"]),
                                    se = unname(eapsum[, "SE_F1"])),
  test_information = list(theta = c(-1, 0, 1), information = unname(ti)),
  ld = list(i = pairs[, 1], j = pairs[, 2], x2 = unname(ld[, "x2"]), g2 = unname(ld[, "g2"])),
  m2 = list(stat = m2, df = m2_df, p = pchisq(m2, m2_df, lower.tail = FALSE)),
  jsi = jsi
)
stopifnot(abs(loglik_check) < 1e-8, all(res$meta$grid_check == quad$theta_lim))
path <- file.path(out_dir, "v87_latent_regression_downstream.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("loglik check", loglik_check, " M2", m2, "df", m2_df, "\n")
