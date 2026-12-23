# V62 reference values (VALIDATION.md V62, DESIGN.md §34, #179): latent regression with mirt
# mirt(..., covdata =, formula =). Run from the repository root:
#   Rscript validation/r/v62_latent_regression_reference.R
# Writes tests/reference/v62_latent_regression.json. CI does not run R; the JSON file is committed.
#
# Three cases, theta_i ~ N(x_i' beta, sigma^2) with the intercept fixed at 0:
#   "2pl":   2PL, 12 items, N = 1500, x1 ~ N(0, 1), x2 ~ Bernoulli(0.5), 5% MCAR missing,
#            residual variance fixed at 1.
#   "grm":   GRM with 4 categories, 8 items, N = 1000, x1 ~ N(0, 1), x2 ~ U(-1, 1),
#            residual variance fixed at 1.
#   "rasch": Rasch, 10 items, N = 1000, x1 ~ N(0, 1), residual variance free.
# As in m2_reference.R: optimizer = "NR", accelerate = "none", TOL = 1e-10, 101 points on [-10, 10].
#
# Standard errors are checked through the log-likelihood itself (mirt's SE.type = "Oakes" understated
# those of a latent regression up to 1.48.7; VALIDATION.md V62): `perturbed` holds mirt's
# log-likelihood at 6 parameter vectors around the estimates (every estimated parameter moved by N(0, 0.03^2), all fixed with est = FALSE).
# flexpyirt must reproduce these values, and its SEs must equal those from a finite-difference
# Hessian of the same function. mirt's numerical "Richardson" SEs of the coefficients differed
# from that Hessian up to mirt 1.48.5; since philchalmers/mirt 6aa02d9 (1.48.6) they equal it
# and flexpyirt's SEs are compared with them, and with mirt's Oakes SEs of the
# coefficients where the residual variance is fixed (with a free one they are still 6% off).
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

clean_items <- function(cf, items) {
  out <- lapply(items, function(i) {
    x <- cf[[i]]
    keep <- colnames(x)[grepl("^(a1|d[0-9]*)$", colnames(x))]
    par <- x["par", keep]
    se <- if ("SE" %in% rownames(x)) x["SE", keep] else rep(NA, length(keep))
    nm <- sub("^a1$", "a", keep)
    names(par) <- nm
    names(se) <- paste0(nm, "_se")
    c(as.list(par), as.list(se))
  })
  names(out) <- items
  out
}

run_case <- function(name, dat, covdata, formula, itemtype, description) {
  args <- c(list(dat, 1, itemtype = itemtype, covdata = covdata, formula = formula,
                 quadpts = quad$quadpts, technical = tech), common)
  elapsed <- system.time(
    m <- do.call(mirt, c(args, list(SE = TRUE, SE.type = "Oakes")))
  )[["elapsed"]]
  m_rich <- do.call(mirt, c(args, list(SE = TRUE, SE.type = "Richardson")))
  sv <- mod2values(m)
  est <- which(sv$est)
  perturbed <- lapply(seq_len(6), function(k) {
    v <- sv
    v$value[est] <- v$value[est] + rnorm(length(est), 0, 0.03)
    v$est <- FALSE
    mm <- do.call(mirt, c(args, list(pars = v)))
    list(values = v$value[est], loglik = extract.mirt(mm, "logLik"))
  })
  cf <- coef(m, printSE = TRUE)
  lr <- cf$lr.betas
  betas <- lr$betas[, 1]
  beta_se <- lr$SE[, 1]
  covs <- setdiff(names(betas), "(Intercept)")
  rich <- coef(m_rich, printSE = TRUE)
  gp <- cf$GroupPars
  eap <- fscores(m, method = "EAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
                 theta_lim = quad$theta_lim)
  map <- fscores(m, method = "MAP", full.scores.SE = TRUE, quadpts = quad$quadpts,
                 theta_lim = quad$theta_lim)
  list(
    meta = list(case = paste0("v62_", name), description = description,
                converged = extract.mirt(m, "converged"),
                iterations = extract.mirt(m, "iterations"), elapsed_seconds = elapsed,
                grid_check = range(m@Model$Theta)),
    itemtype = itemtype,
    items = colnames(dat),
    covariates = I(covs),
    responses = unname(as.matrix(dat)),
    covdata = lapply(as.list(covdata[covs]), unname),
    loglik = extract.mirt(m, "logLik"),
    items_est = clean_items(cf, colnames(dat)),
    beta = as.list(betas[covs]),
    intercept = unname(betas["(Intercept)"]),
    var = unname(gp["par", "COV_11"]),
    var_se = if ("SE" %in% rownames(gp)) unname(gp["SE", "COV_11"]) else NA,
    mirt_beta_se_oakes = as.list(beta_se[covs]),
    mirt_beta_se_richardson = as.list(rich$lr.betas$SE[covs, 1]),
    estimated = list(item = sv$item[est], name = sv$name[est], value = sv$value[est]),
    perturbed = perturbed,
    eap = list(theta = unname(eap[, "F1"]), se = unname(eap[, "SE_F1"])),
    map = list(theta = unname(map[, "F1"]), se = unname(map[, "SE_F1"]))
  )
}

set.seed(20261130)
cases <- list()

# 2PL with a continuous and a binary covariate, 5% missing.
n <- 1500; j <- 12
cov_2pl <- data.frame(x1 = rnorm(n), x2 = rbinom(n, 1, 0.5))
theta <- 0.6 * cov_2pl$x1 - 0.8 * cov_2pl$x2 + rnorm(n)
dat <- as.data.frame(simdata(matrix(rlnorm(j, 0, 0.3)), matrix(rnorm(j)), n, itemtype = "2PL",
                             Theta = matrix(theta)))
colnames(dat) <- sprintf("q%02d", seq_len(j))
dat[matrix(runif(n * j) < 0.05, n, j)] <- NA
cases[["2pl"]] <- run_case("2pl", dat, cov_2pl, ~ x1 + x2, "2PL",
                           "V62 2PL: 12 items, N = 1500, x1 normal, x2 binary, 5% missing")

# GRM with 4 categories.
n <- 1000; j <- 8
cov_grm <- data.frame(x1 = rnorm(n), x2 = runif(n, -1, 1))
theta <- 0.4 * cov_grm$x1 + 0.5 * cov_grm$x2 + rnorm(n)
d <- cbind(rnorm(j, 1.5, 0.3), rnorm(j, 0, 0.3), rnorm(j, -1.5, 0.3))
dat <- as.data.frame(simdata(matrix(rlnorm(j, 0.2, 0.25)), d, n, itemtype = "graded",
                             Theta = matrix(theta)))
colnames(dat) <- sprintf("g%02d", seq_len(j))
cases[["grm"]] <- run_case("grm", dat, cov_grm, ~ x1 + x2, "graded",
                           "V62 GRM: 4 categories, 8 items, N = 1000, x1 normal, x2 uniform")

# Rasch with a free residual variance.
n <- 1000; j <- 10
cov_rasch <- data.frame(x1 = rnorm(n))
theta <- 0.5 * cov_rasch$x1 + rnorm(n, 0, 1.2)
dat <- as.data.frame(simdata(matrix(1, j), matrix(rnorm(j)), n, itemtype = "2PL",
                             Theta = matrix(theta)))
colnames(dat) <- sprintf("r%02d", seq_len(j))
cases[["rasch"]] <- run_case("rasch", dat, cov_rasch, ~ x1, "Rasch",
                             "V62 Rasch: 10 items, N = 1000, x1 normal, residual variance free")

res <- list(
  meta = list(case = "v62_latent_regression",
              description = "V62: latent regression (covdata, formula) for 2PL, GRM and Rasch",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), TOL = 1e-10, quadpts = quad$quadpts,
              theta_lim = quad$theta_lim, grid_check = quad$theta_lim,
              accelerate = "none", optimizer = "NR", SE_type = "Oakes",
              converged = all(vapply(cases, function(x) isTRUE(x$meta$converged), logical(1)))),
  cases = cases
)
for (x in cases) stopifnot(isTRUE(x$meta$converged), all(x$meta$grid_check == quad$theta_lim))
path <- file.path(out_dir, "v62_latent_regression.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
for (nm in names(cases)) {
  cat(nm, " loglik =", cases[[nm]]$loglik, " iter =", cases[[nm]]$meta$iterations, "\n")
}
cat("wrote", path, "\n")
