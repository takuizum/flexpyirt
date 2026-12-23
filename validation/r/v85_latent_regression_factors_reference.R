# V85 reference values (VALIDATION.md V85, DESIGN.md §34.12, #179): latent regression with two
# correlated factors, mirt(..., covdata =, formula = list(F1 = ..., F2 = ...)). Run from the
# repository root:
#   Rscript validation/r/v85_latent_regression_factors_reference.R
# Writes tests/reference/v85_latent_regression_factors.json. CI does not run R; the JSON file is
# committed.
#
# One case, theta_i ~ N(B' x_i, Sigma) with the intercepts fixed at 0, the residual variances
# fixed at 1 and the residual correlation free: a confirmatory 2PL with 10 items (items 1-5 on F1,
# 6-10 on F2), N = 1000, x1 ~ N(0, 1), x2 ~ Bernoulli(0.5), 5% MCAR missing, both covariates on
# both factors. optimizer = "NR", accelerate = "none", TOL = 1e-10, 41 points per factor on
# [-8, 8] (a 1681-point product grid; wide enough that no person's prior is cut off, because mirt
# since 1.49 divides the persons' normal densities by the sum of the N(0, I) density on the grid).
#
# Standard errors: as in V62, mirt's latent-regression SEs are not the reference. `perturbed`
# holds mirt's log-likelihood at 4 parameter vectors around the estimates (every estimated
# parameter moved by N(0, 0.03^2), all fixed with est = FALSE); flexpyirt must reproduce these
# values, and its SEs must equal those from a finite-difference Hessian of the same function.
# mirt's own SEs are not computed: mirt 1.49 cannot invert its Oakes information for this model.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quad <- list(quadpts = 41, theta_lim = c(-8, 8))
common <- list(TOL = 1e-10, accelerate = "none", optimizer = "NR", verbose = FALSE,
               quadpts = quad$quadpts,
               technical = list(NCYCLES = 50000, theta_lim = quad$theta_lim))

set.seed(20261202)
n <- 1000; j <- 10
covdata <- data.frame(x1 = rnorm(n), x2 = rbinom(n, 1, 0.5))
beta <- cbind(F1 = c(0.5, 0.3), F2 = c(-0.4, 0.6))  # (C, D)
sigma <- matrix(c(1, 0.4, 0.4, 1), 2)
theta <- as.matrix(covdata) %*% beta + matrix(rnorm(2 * n), n) %*% chol(sigma)
a <- matrix(0, j, 2)
a[1:5, 1] <- rlnorm(5, 0.2, 0.25)
a[6:10, 2] <- rlnorm(5, 0.1, 0.25)
dat <- as.data.frame(simdata(a, matrix(rnorm(j)), n, itemtype = "2PL", Theta = theta))
colnames(dat) <- sprintf("q%02d", seq_len(j))
dat[matrix(runif(n * j) < 0.05, n, j)] <- NA

spec <- mirt.model("F1 = 1-5\nF2 = 6-10\nCOV = F1*F2")
formula <- list(F1 = ~ x1 + x2, F2 = ~ x1 + x2)
args <- c(list(dat, spec, itemtype = "2PL", covdata = covdata, formula = formula), common)
elapsed <- system.time(
  m <- do.call(mirt, args)
)[["elapsed"]]
stopifnot(extract.mirt(m, "converged"))
sv <- mod2values(m)
est <- which(sv$est)
perturbed <- lapply(seq_len(4), function(k) {
  v <- sv
  v$value[est] <- v$value[est] + rnorm(length(est), 0, 0.03)
  v$est <- FALSE
  mm <- do.call(mirt, c(args, list(pars = v)))
  list(values = v$value[est], loglik = extract.mirt(mm, "logLik"))
})
cf <- coef(m, simplify = TRUE)
betas <- cf$lr.betas
covs <- c("x1", "x2")
eap <- fscores(m, method = "EAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
               theta_lim = quad$theta_lim)
map <- fscores(m, method = "MAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
               theta_lim = quad$theta_lim)
grid <- range(m@Model$Theta)

res <- list(
  meta = list(case = "v85_latent_regression_factors",
              description = paste("V85: latent regression with two correlated factors",
                                  "(2PL, 10 items, N = 1000, 5% missing)"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), TOL = 1e-10, quadpts = quad$quadpts,
              theta_lim = quad$theta_lim, grid_check = grid, accelerate = "none",
              optimizer = "NR", converged = extract.mirt(m, "converged"),
              iterations = extract.mirt(m, "iterations"), elapsed_seconds = elapsed),
  items = colnames(dat),
  factors = list(F1 = colnames(dat)[1:5], F2 = colnames(dat)[6:10]),
  covariates = I(covs),
  responses = unname(as.matrix(dat)),
  covdata = lapply(as.list(covdata[covs]), unname),
  loglik = extract.mirt(m, "logLik"),
  beta = list(F1 = as.list(betas[covs, "F1"]), F2 = as.list(betas[covs, "F2"])),
  cor = unname(cf$cov["F2", "F1"]),
  estimated = list(item = sv$item[est], name = sv$name[est], value = sv$value[est]),
  perturbed = perturbed,
  eap = list(theta = unname(eap[, c("F1", "F2")]), se = unname(eap[, c("SE_F1", "SE_F2")])),
  map = list(theta = unname(map[, c("F1", "F2")]), se = unname(map[, c("SE_F1", "SE_F2")]))
)
stopifnot(all(grid == quad$theta_lim))
path <- file.path(out_dir, "v85_latent_regression_factors.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("loglik =", res$loglik, " iter =", res$meta$iterations, " elapsed =", elapsed, "\n")
print(sv[est, c("item", "name", "value")][sv$item[est] %in% c("BETA", "GROUP"), ])
