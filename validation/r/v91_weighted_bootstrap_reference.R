# V91 reference values (VALIDATION.md V91, DESIGN.md §36.8): the design-based rescaling bootstrap
# under sampling weights and clusters, recomputed in R. Run from the repository root:
#   Rscript validation/r/v91_weighted_bootstrap_reference.R [case ...]
# Writes tests/reference/v91_<case>.json. CI does not run R; the JSON files are committed.
#
# mirt has no design-based bootstrap (boot.mirt() resamples rows and ignores survey.weights). The
# reference is built from independent pieces:
#   - the replicate weights come from the survey package (survey:::subbootweights, the "subbootstrap"
#     of as.svrepdesign(): in each stratum n_h - 1 of the n_h PSUs are drawn with replacement and the
#     weights multiplied by n_h / (n_h - 1) times the number of draws; Rao, Wu & Yue, 1992);
#   - every replicate is refitted by mirt with survey.weights = w * multiplier (rows whose replicate
#     weight is 0 are dropped: they contribute nothing to the weighted likelihood);
#   - the bootstrap SE is survey's replicate variance, scale * sum_b (theta_b - mean)^2 with
#     scale = 1 / (B - 1) (subbootweights()$scale, mse = FALSE).
# The test feeds survey's multipliers to flexpyirt's replicate machinery and compares every replicate
# estimate and the SEs.
#
# Cases: (a) school_2pl: 2PL, 40 schools x 20, school effect, unequal weights, 3% MCAR; one stratum,
# PSU = school. (b) twogroup_rows: two groups (all items invariant, focal mean free, variance 1),
# unequal weights without clusters; strata = groups, PSU = respondent.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
  library(survey)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
TOL <- 1e-10
B <- 30L
quad <- list(quadpts = 101, theta_lim = c(-10, 10))
common <- list(TOL = TOL, accelerate = "none", optimizer = "NR", verbose = FALSE,
               quadpts = quad$quadpts, technical = list(NCYCLES = 100000, theta_lim = quad$theta_lim))

values_rows <- function(m) {
  v <- mod2values(m)
  lapply(seq_len(nrow(v)), function(i) {
    list(group = as.character(v$group[i]), item = as.character(v$item[i]),
         name = as.character(v$name[i]), parnum = v$parnum[i], value = v$value[i], est = v$est[i])
  })
}

estimates <- function(m) {
  v <- mod2values(m)
  v <- v[v$est, ]
  # One value per parnum (copies constrained equal across groups are kept; they are equal).
  v$value[!duplicated(v$parnum)]
}

write_case <- function(case, description, dat, grp, w, strata, psu, fit_fun, extra = list()) {
  set.seed(79)
  m <- suppressMessages(fit_fun(dat, grp, w))
  stopifnot(isTRUE(extract.mirt(m, "converged")))
  rw <- subbootweights(strata, psu, replicates = B, compress = FALSE)
  mult <- as.matrix(rw$repweights)
  stopifnot(nrow(mult) == nrow(dat), ncol(mult) == B)
  est <- matrix(NA_real_, B, length(estimates(m)))
  for (b in seq_len(B)) {
    wb <- w * mult[, b]
    keep <- wb > 0
    mb <- suppressMessages(fit_fun(dat[keep, , drop = FALSE],
                                   if (is.null(grp)) NULL else grp[keep], wb[keep]))
    stopifnot(isTRUE(extract.mirt(mb, "converged")))
    est[b, ] <- estimates(mb)
  }
  centred <- sweep(est, 2, colMeans(est))
  boot_se <- sqrt(rw$scale * colSums(centred^2))
  v <- mod2values(m)
  v <- v[v$est, ]
  v <- v[!duplicated(v$parnum), ]
  res <- c(list(
    meta = list(case = case, description = description, r_version = R.version.string,
                mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
                survey_version = as.character(packageVersion("survey")), TOL = TOL,
                quadpts = quad$quadpts, theta_lim = quad$theta_lim,
                grid_check = range(m@Model$Theta), accelerate = "none", optimizer = "NR",
                converged = TRUE, n_replicates = B, survey_scale = rw$scale),
    items = colnames(dat),
    responses = unname(dat),
    group = if (is.null(grp)) NULL else grp,
    weights = w,
    cluster = psu,
    strata = strata,
    loglik = extract.mirt(m, "logLik"),
    values = values_rows(m),
    estimated = lapply(seq_len(nrow(v)), function(i) {
      list(group = as.character(v$group[i]), item = as.character(v$item[i]),
           name = as.character(v$name[i]), parnum = v$parnum[i])
    }),
    multipliers = unname(t(mult)),  # B x N
    replicates = unname(est),       # B x n_estimated, in the order of `estimated`
    boot_se = boot_se
  ), extra)
  path <- file.path(out_dir, paste0("v91_", case, ".json"))
  write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = FALSE, na = "null")
  cat(sprintf("wrote %s (%d replicates)\n", path, B))
  print(round(rbind(est = v$value, boot_se = boot_se), 4))
}

RUN <- commandArgs(trailingOnly = TRUE)
run <- function(case) length(RUN) == 0 || case %in% RUN

if (run("school_2pl")) {
  set.seed(20261203)
  J <- 8; G <- 40; n_per <- 20; N <- G * n_per
  school <- rep(sprintf("s%02d", 1:G), each = n_per)
  theta <- rep(rnorm(G, 0, 0.6), each = n_per) + rnorm(N, 0, 0.8)
  a <- runif(J, 0.8, 2.0); d <- rnorm(J, 0, 0.9)
  dat <- simdata(matrix(a), matrix(d), N, itemtype = "2PL", Theta = matrix(theta))
  dat[matrix(runif(N * J) < 0.03, N, J)] <- NA
  colnames(dat) <- sprintf("q%02d", 1:J)
  w <- rep(runif(G, 0.5, 2.5), each = n_per) * runif(N, 0.5, 1.5)
  write_case("school_2pl", "2PL, 40 schools x 20, school effect, unequal weights, 3% MCAR, J=8",
             dat, NULL, w, rep("all", N), school,
             function(d, g, wt) do.call(mirt, c(list(d, 1, itemtype = "2PL", SE = FALSE,
                                                     survey.weights = wt), common)))
}

if (run("twogroup_rows")) {
  set.seed(20261204)
  J <- 8; N <- 700
  grp <- ifelse(runif(N) < 0.45, "focal", "ref")
  theta <- rnorm(N, ifelse(grp == "focal", 0.3, 0), 1)
  a <- runif(J, 0.8, 2.0); d <- rnorm(J, 0, 0.9)
  dat <- simdata(matrix(a), matrix(d), N, itemtype = "2PL", Theta = matrix(theta))
  colnames(dat) <- sprintf("q%02d", 1:J)
  # Unequal weights, larger in the focal group. The focal variance is fixed at 1: with it free,
  # mirt's EM (TOL = 1e-10) stopped 4e-4 to 6e-2 below the weighted maximum in log-likelihood
  # (flexpyirt's EM climbs from mirt's estimates), because the variance converges slowly.
  w <- runif(N, 0.5, 2) * ifelse(grp == "focal", 1.3, 1)
  w <- w * N / sum(w)
  write_case("twogroup_rows", "2PL, ref/focal, all items invariant, focal mean free (variance 1), weights, strata = groups",
             dat, grp, w, grp, sprintf("r%04d", 1:N),
             function(d, g, wt) do.call(multipleGroup, c(list(d, 1, group = factor(g, levels = c("ref", "focal")),
                                                              itemtype = "2PL",
                                                              invariance = c(colnames(d), "free_means"),
                                                              SE = FALSE, survey.weights = wt),
                                                         common)))
}
