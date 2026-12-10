# Convergence diagnostics from R posterior on fixed arrays (V95b, DESIGN.md §43.8). Does not use
# mirt; needs posterior (install.packages("posterior")). Run from the repository root:
#
#   Rscript validation/r/v95b_posterior_diagnostics_reference.R
#
# Writes tests/reference/gibbs/v95b_posterior_diagnostics.json: each case holds its draws as
# (n_chains, n_draws) and posterior's rhat, rhat_basic, ess_bulk, ess_tail, ess_basic, mcse_mean
# and mcse_sd, which flexpyirt.experimental.diagnostics must reproduce
# (tests/test_experimental_gibbs_reference.py).
suppressMessages(library(posterior))
library(jsonlite)

set.seed(20261203)
ar1 <- function(n_chains, n, rho) {
  t(replicate(n_chains, as.numeric(stats::arima.sim(list(ar = rho), n = n))))
}
cases <- list(
  iid = matrix(rnorm(4 * 1000), 4, 1000),
  ar1_odd = ar1(4, 1001, 0.9),
  shifted = matrix(rnorm(4 * 500), 4, 500) + c(0, 0, 0, 0.5),
  scaled = matrix(rnorm(4 * 500), 4, 500) * c(1, 1, 1, 2),
  ties = matrix(round(rt(3 * 400, df = 3), 1), 3, 400),
  single_chain = matrix(ar1(1, 800, 0.5), 1, 800)
)
# posterior takes draws as (iterations, chains): pass the transpose.
summarise <- function(x) {
  d <- t(x)
  list(
    draws = x,
    rhat = rhat(d), rhat_basic = rhat_basic(d), ess_bulk = ess_bulk(d), ess_tail = ess_tail(d),
    ess_basic = ess_basic(d), mcse_mean = mcse_mean(d), mcse_sd = mcse_sd(d)
  )
}
out <- list(
  meta = list(
    case = "v95b_posterior_diagnostics",
    package = "posterior",
    package_version = as.character(packageVersion("posterior")),
    r_version = paste(R.version$major, R.version$minor, sep = "."),
    layout = "draws are (n_chains, n_draws)"
  ),
  cases = lapply(cases, summarise)
)
path <- "tests/reference/gibbs/v95b_posterior_diagnostics.json"
dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
write_json(out, path, digits = NA, auto_unbox = TRUE, pretty = FALSE)
cat("wrote", path, "\n")
