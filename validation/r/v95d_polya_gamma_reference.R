# Empirical CDF of PG(1, c) draws from BayesLogit::rpg (V95d, DESIGN.md §43.2). Does not use mirt;
# needs BayesLogit from CRAN (install.packages("BayesLogit")). Run from the repository root:
#
#   Rscript validation/r/v95d_polya_gamma_reference.R
#
# Writes tests/reference/gibbs/v95d_polya_gamma.json: for each c, 10^6 draws of BayesLogit's
# Devroye sampler summarized by their empirical CDF on a grid of quantiles of the draws, which
# flexpyirt.experimental._polya_gamma.polya_gamma must reproduce within sampling error
# (tests/test_experimental_gibbs_reference.py).
suppressMessages(library(BayesLogit))
library(jsonlite)

set.seed(20261203)
n_draws <- 1e6
probs <- c(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
cases <- lapply(c(0, 0.5, 1.5, 3, 6, 15), function(c) {
  x <- rpg(n_draws, h = 1, z = c)
  grid <- unname(quantile(x, probs))
  list(c = c, grid = grid, ecdf = vapply(grid, function(g) mean(x <= g), numeric(1)),
       mean = mean(x), var = var(x))
})
out <- list(
  meta = list(
    case = "v95d_polya_gamma",
    package = "BayesLogit",
    package_version = as.character(packageVersion("BayesLogit")),
    r_version = paste(R.version$major, R.version$minor, sep = "."),
    n_draws = n_draws
  ),
  cases = cases
)
path <- "tests/reference/gibbs/v95d_polya_gamma.json"
write_json(out, path, digits = NA, auto_unbox = TRUE, pretty = FALSE)
cat("wrote", path, "\n")
