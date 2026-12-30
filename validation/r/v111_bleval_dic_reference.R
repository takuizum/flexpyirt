# V111 reference values (VALIDATION.md V111, DESIGN.md §54.9.10): the marginal DIC of
# flexpyirt.experimental.dic() and the log marginal likelihood of each person at each posterior
# draw, against the R package bleval (Luo et al., 2026; github.com/luoxh3/bleval). Run from the
# repository root:
#   Rscript validation/r/v111_bleval_dic_reference.R
# Writes tests/reference/bleval/v111_dic.json. CI does not run R; the JSON file is committed.
#
# What bleval does (read from its source at the commit recorded in meta):
# - log_marglik(samples, data, Ngrid, lv_mu, lv_cov, log_joint_i) returns the draws-by-persons
#   matrix log p(y_i | eta_s) and the same vector at the column means of `samples`. The model
#   enters through the user's function log_joint_i (log p(y_i | theta, eta) + log p(theta | eta)
#   at given nodes); bleval contributes the integration over theta. It is not tied to a sampler.
# - The integration is an adaptive Gauss-Hermite rule with Ngrid nodes (statmod::gauss.quad.prob),
#   moved for person i to lv_mu[[i]] + sqrt(lv_cov[[i]]) * node: the posterior mean and variance
#   of theta_i over the draws. The adaptation is the same for every draw.
# - The plug-in point is apply(samples, 2, mean): the mean of every column on the scale on which
#   the caller passes it.
# - calc_IC(result, p_dic_version) returns, with l_s the row sums and l_hat the sum of the
#   plug-in vector:
#     version 1: p_dic = 2 (l_hat - mean(l_s))            (p_D of Spiegelhalter et al., 2002)
#     version 2: p_dic = 2 var(l_s)                       (p_V; var() divides by S - 1)
#     elpd_dic = l_hat - p_dic,  dic = -2 elpd_dic = D(eta_bar) + 2 p_dic
#   so with version 2 its DIC is D(eta_bar) + 2 p_V (Gelman et al., 2014), not Dbar + p_V.
#
# The comparison isolates the criteria from the samplers: two small models are fitted in Stan
# (rstan), the thinned draws of the structural parameters are stored, and bleval is run on them.
# The Python test gives the same draws to flexpyirt. The models are written on flexpyirt's scale
# (slope and intercept; the latent SD, not the variance), so both packages average the same
# columns.
#
#   logistic_2pl : P(y_ij = 1) = logistic(a_j theta_i + d_j), theta_i ~ N(0, 1)
#   rasch        : P(y_ij = 1) = logistic(theta_i + d_j),     theta_i ~ N(0, sigma^2)
#
# bleval is run with Ngrid = 9 (the number of its 2PL vignette), 41 and 81. The matrix is stored
# for 81 ("fine"). For 9 ("coarse") the row sums, the plug-in vector and the largest differences
# from 81 are stored: these are the quadrature error the test may allow for Ngrid = 9. For 41
# only the differences from 81 are stored ("convergence"): they show how far 81 nodes are from
# the limit.
#
# The chains are short and thinned to 25 draws each, so R-hat is noisy and Stan warns about it.
# That does not matter here: both packages get the same draws, whatever their distribution.
#
# mirt is not used (the JSON is outside the mirt references that tests/test_reference_meta.py
# checks), so setup.R is not sourced and meta has no mirt fields. bleval must be installed from
# GitHub so that its commit is recorded:
#   remotes::install_github("luoxh3/bleval@665df8d0981823c57d0ecfb5cc4f07912bdf26ba")
suppressMessages({
  library(rstan)
  library(bleval)
  library(jsonlite)
})

n_cores <- 4L
options(mc.cores = n_cores)
rstan_options(auto_write = FALSE)

bleval_sha <- utils::packageDescription("bleval")$RemoteSha
if (is.null(bleval_sha) || !nzchar(bleval_sha)) {
  stop("bleval was not installed from GitHub (no RemoteSha); see the header.", call. = FALSE)
}

out_dir <- file.path("tests", "reference", "bleval")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

n_persons <- 200L
n_items <- 10L
n_chains <- 4L
n_warmup <- 500L
n_iter <- 1500L
n_thin <- 40L # 25 draws per chain are kept
n_grid <- c(coarse = 9L, middle = 41L, fine = 81L)

stan_2pl <- "
data { int<lower=1> N; int<lower=1> J; array[N, J] int<lower=0, upper=1> y; }
parameters { vector<lower=0>[J] a; vector[J] d; vector[N] theta; }
model {
  a ~ lognormal(0, 0.5);
  d ~ normal(0, 2);
  theta ~ std_normal();
  for (j in 1:J) y[, j] ~ bernoulli_logit(a[j] * theta + d[j]);
}"

stan_rasch <- "
data { int<lower=1> N; int<lower=1> J; array[N, J] int<lower=0, upper=1> y; }
parameters { real<lower=0> sigma; vector[J] d; vector[N] z; }
transformed parameters { vector[N] theta = sigma * z; }
model {
  sigma ~ lognormal(0, 0.5);
  d ~ normal(0, 2);
  z ~ std_normal();
  for (j in 1:J) y[, j] ~ bernoulli_logit(theta + d[j]);
}"

# log p(y_i | theta, eta) + log p(theta | eta) at the nodes, as bleval's vignettes write it.
log_joint_2pl <- function(samples_s, data, i, Ngrid, nodes) {
  a <- as.vector(samples_s[grep("^a\\[\\d+\\]$", names(samples_s))])
  d <- as.vector(samples_s[grep("^d\\[\\d+\\]$", names(samples_s))])
  theta <- as.vector(nodes)
  p <- plogis(outer(theta, a) + matrix(d, length(theta), data$J, byrow = TRUE))
  y_i <- matrix(data$y[i, ], length(theta), data$J, byrow = TRUE)
  rowSums(dbinom(y_i, 1, p, log = TRUE)) + dnorm(theta, 0, 1, log = TRUE)
}

log_joint_rasch <- function(samples_s, data, i, Ngrid, nodes) {
  sigma <- as.numeric(samples_s["sigma"])
  d <- as.vector(samples_s[grep("^d\\[\\d+\\]$", names(samples_s))])
  theta <- as.vector(nodes)
  p <- plogis(theta + matrix(d, length(theta), data$J, byrow = TRUE))
  y_i <- matrix(data$y[i, ], length(theta), data$J, byrow = TRUE)
  rowSums(dbinom(y_i, 1, p, log = TRUE)) + dnorm(theta, 0, sigma, log = TRUE)
}

simulate <- function(a, d, sigma) {
  theta <- rnorm(n_persons, 0, sigma)
  p <- plogis(outer(theta, a) + matrix(d, n_persons, n_items, byrow = TRUE))
  y <- matrix(rbinom(length(p), 1, p), n_persons, n_items)
  storage.mode(y) <- "integer"
  y
}

run_case <- function(stan_code, y, structural, log_joint_i, seed) {
  data_list <- list(N = n_persons, J = n_items, y = y)
  fit <- stan(model_code = stan_code, data = data_list, chains = n_chains, cores = n_cores,
              warmup = n_warmup, iter = n_iter, thin = n_thin, seed = seed, refresh = 0)
  draws <- as.array(fit) # (draws per chain, chains, parameters), chains not mixed
  n_kept <- dim(draws)[1]
  stack <- function(names) { # rows: chain 1 draws, then chain 2, ...
    out <- do.call(rbind, lapply(seq_len(n_chains), function(k) draws[, k, names, drop = FALSE][, 1, ]))
    matrix(out, ncol = length(names), dimnames = list(NULL, names))
  }
  samples <- stack(structural)
  theta <- stack(sprintf("theta[%d]", seq_len(n_persons)))
  lv_mu <- lapply(seq_len(n_persons), function(i) mean(theta[, i]))
  lv_cov <- lapply(seq_len(n_persons), function(i) var(theta[, i]))

  runs <- lapply(n_grid, function(Ngrid) {
    result <- bleval::log_marglik(samples = samples, data = data_list, Ngrid = Ngrid,
                                  lv_mu = lv_mu, lv_cov = lv_cov, log_joint_i = log_joint_i,
                                  parallel = FALSE)
    stopifnot(all(is.finite(result$log_marglik_point)), all(is.finite(result$log_marglik_postmean)))
    list(result = result,
         ic_p_d = suppressWarnings(bleval::calc_IC(result, 1)),
         ic_p_v = suppressWarnings(bleval::calc_IC(result, 2)))
  })
  fine <- runs$fine
  coarse <- runs$coarse
  summarize <- function(run) list(
    p_dic_version_1 = as.list(run$ic_p_d[c("p_dic", "elpd_dic", "dic")]),
    p_dic_version_2 = as.list(run$ic_p_v[c("p_dic", "elpd_dic", "dic")]),
    waic_loo = as.list(run$ic_p_d[c("p_waic", "elpd_waic", "waic", "p_looic", "elpd_looic", "looic")])
  )
  differences <- function(run) list(
    max_abs_difference_point =
      max(abs(run$result$log_marglik_point - fine$result$log_marglik_point)),
    max_abs_difference_per_draw =
      max(abs(rowSums(run$result$log_marglik_point) - rowSums(fine$result$log_marglik_point))),
    max_abs_difference_postmean =
      max(abs(run$result$log_marglik_postmean - fine$result$log_marglik_postmean)))
  rhat <- summary(fit, pars = structural)$summary[, "Rhat"]
  list(
    n_chains = n_chains, n_draws = n_kept,
    y = y,
    # (chains * draws, parameters): chain 1 first; column names in `parameters`
    parameters = structural,
    samples = samples,
    samples_mean = as.list(colMeans(samples)),
    theta_posterior_mean = unlist(lv_mu),
    theta_posterior_variance = unlist(lv_cov),
    largest_rhat = max(rhat),
    n_divergent = sum(sapply(get_sampler_params(fit, inc_warmup = FALSE),
                             function(x) sum(x[, "divergent__"]))),
    fine = c(list(n_grid = n_grid[["fine"]],
                  log_marglik_point = fine$result$log_marglik_point,
                  log_marglik_postmean = fine$result$log_marglik_postmean),
             summarize(fine)),
    coarse = c(list(n_grid = n_grid[["coarse"]],
                    log_marglik_per_draw = rowSums(coarse$result$log_marglik_point),
                    log_marglik_postmean = coarse$result$log_marglik_postmean),
               differences(coarse), summarize(coarse)),
    convergence = c(list(n_grid = n_grid[["middle"]]), differences(runs$middle))
  )
}

set.seed(20261230)
a_true <- round(runif(n_items, 0.7, 2.0), 2)
d_true <- round(rnorm(n_items, 0, 1), 2)
sigma_true <- 1.3
y_2pl <- simulate(a_true, d_true, 1)
y_rasch <- simulate(rep(1, n_items), d_true, sigma_true)

item_columns <- function(name) sprintf("%s[%d]", name, seq_len(n_items))
cases <- list(
  logistic_2pl = run_case(stan_2pl, y_2pl, c(item_columns("a"), item_columns("d")),
                          log_joint_2pl, seed = 4001L),
  rasch = run_case(stan_rasch, y_rasch, c("sigma", item_columns("d")), log_joint_rasch,
                   seed = 4002L)
)

out <- list(
  meta = list(
    case = "v111_bleval_dic",
    description = paste(
      "V111: marginal DIC and the log marginal likelihood per person and draw, bleval",
      "log_marglik() and calc_IC() on thinned Stan draws of a logistic 2PL and a Rasch model."),
    r_version = R.version.string,
    bleval_version = as.character(packageVersion("bleval")),
    bleval_sha = bleval_sha,
    rstan_version = as.character(packageVersion("rstan")),
    stan_version = rstan::stan_version(),
    loo_version = as.character(packageVersion("loo")),
    statmod_version = as.character(packageVersion("statmod")),
    sampler = list(chains = n_chains, warmup = n_warmup, iter = n_iter, thin = n_thin),
    true_parameters = list(a = a_true, d = d_true, rasch_sigma = sigma_true)
  ),
  cases = cases
)
path <- file.path(out_dir, "v111_dic.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA), path)
cat("wrote", path, "\n")
for (name in names(cases)) {
  case <- cases[[name]]
  cat(sprintf("%s: Rhat <= %.4f, %d divergent; against Ngrid 81: 9 nodes %.3g, 41 nodes %.3g\n",
              name, case$largest_rhat, case$n_divergent,
              case$coarse$max_abs_difference_point, case$convergence$max_abs_difference_point))
  print(unlist(case$fine$p_dic_version_1)); print(unlist(case$fine$p_dic_version_2))
}
