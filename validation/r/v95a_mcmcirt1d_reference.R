# Posterior of a probit 2PL from MCMCpack::MCMCirt1d (Albert's Gibbs sampler; V95a, DESIGN.md §43.9).
# Does not use mirt; needs MCMCpack and posterior from CRAN. Run from the repository root (about
# 2 minutes):
#
#   Rscript validation/r/v95a_mcmcirt1d_reference.R
#
# Writes tests/reference/gibbs/v95a_mcmcirt1d.json with the simulated responses, posterior means,
# SDs and their Monte Carlo standard errors (R posterior) of a_j, d_j and theta_i, from 4 long
# chains. MCMCirt1d's model is z = -alpha_j + beta_j theta_i + e, so a_j = beta_j and
# d_j = -alpha_j. Its prior N2(ab0, AB0^-1) with ab0 = (0, 1), AB0 = diag(1/4, 1) is the prior of
# flexpyirt's ProbitPriors() (d ~ N(0, 2^2), a ~ N(1, 1)) except that flexpyirt truncates a_j > 0;
# with these data no draw of beta comes near 0 (meta$min_beta), so the truncation has no effect.
suppressMessages(library(MCMCpack))
suppressMessages(library(posterior))
library(jsonlite)

set.seed(95)
n_persons <- 500
n_items <- 6
theta <- rnorm(n_persons)
a <- c(0.7, 1.0, 1.3, 1.6, 0.9, 1.8)
d <- c(-1.0, -0.3, 0.0, 0.4, 0.9, 1.4)
p <- pnorm(outer(theta, a) + matrix(d, n_persons, n_items, byrow = TRUE))
y <- (matrix(runif(n_persons * n_items), n_persons, n_items) < p) * 1
y[sample(length(y), 150)] <- NA  # 5% missing at random
colnames(y) <- paste0("item", seq_len(n_items))

n_chains <- 4
fits <- lapply(seq_len(n_chains), function(chain) {
  MCMCirt1d(y, burnin = 5000, mcmc = 200000, thin = 40, seed = 1000 + chain,
            ab0 = c(0, 1), AB0 = diag(c(0.25, 1)), t0 = 0, T0 = 1,
            alpha.start = 0, beta.start = 1, store.item = TRUE, store.ability = TRUE,
            drop.constant.items = FALSE)
})
draws_of <- function(pattern, transform = identity) {
  cols <- grep(pattern, colnames(fits[[1]]))
  # (iterations, chains, parameters)
  arr <- simplify2array(lapply(fits, function(f) transform(as.matrix(f)[, cols, drop = FALSE])))
  aperm(arr, c(1, 3, 2))
}
summ <- function(arr) {
  k <- dim(arr)[3]
  stats <- t(vapply(seq_len(k), function(j) {
    x <- arr[, , j]
    c(mean = mean(x), sd = sd(x), mcse_mean = mcse_mean(x), mcse_sd = mcse_sd(x),
      ess_bulk = ess_bulk(x), rhat = rhat(x))
  }, numeric(6)))
  as.list(as.data.frame(stats))
}
beta <- draws_of("^beta\\.")
alpha <- draws_of("^alpha\\.")
ability <- draws_of("^theta\\.")
out <- list(
  meta = list(
    case = "v95a_mcmcirt1d",
    package = "MCMCpack",
    package_version = as.character(packageVersion("MCMCpack")),
    posterior_version = as.character(packageVersion("posterior")),
    r_version = paste(R.version$major, R.version$minor, sep = "."),
    n_chains = n_chains, burnin = 5000, mcmc = 200000, thin = 40,
    prior = "d ~ N(0, 2^2), a ~ N(1, 1), theta ~ N(0, 1)",
    min_beta = min(beta)
  ),
  responses = ifelse(is.na(y), NA, y),
  true = list(a = a, d = d, theta = theta),
  a = summ(beta),
  d = summ(-alpha),
  theta = summ(ability)
)
path <- "tests/reference/gibbs/v95a_mcmcirt1d.json"
dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
write_json(out, path, digits = NA, auto_unbox = TRUE, pretty = FALSE, na = "null")
cat("wrote", path, "min beta", min(beta), "\n")
print(data.frame(a = out$a$mean, a_ess = out$a$ess_bulk, d = out$d$mean, rhat = out$a$rhat))
cat("theta ess min", min(out$theta$ess_bulk), "\n")
