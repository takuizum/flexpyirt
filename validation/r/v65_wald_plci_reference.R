# V65 reference values (VALIDATION.md V65, DESIGN.md §37, #182): general Wald tests with mirt's
# wald() and profile-likelihood confidence intervals with PLCI.mirt(). Run from the repository root:
#   Rscript validation/r/v65_wald_plci_reference.R
# Writes tests/reference/v65_wald_plci.json. CI does not run R; the JSON file is committed.
#
# Cases (as in m2_reference.R: optimizer = "NR", accelerate = "none", TOL = 1e-10, 81 points on
# [-8, 8]):
#   "lsat7": 2PL on LSAT7. Wald tests: a1 = a3 (one row), a1 = a2 = a3 (two rows), d1 + d2 = 0.5
#            (with C); PLCI for every parameter.
#   "3pl":   3PL, 8 items, N = 2000 (simulated). PLCI for the slopes and intercepts; PLCI.mirt()
#            cannot profile the guessing parameter (see plci_json()).
#   "rasch": Rasch on LSAT7 with the latent variance free. PLCI for every parameter (COV_11).
# Each estimated parameter is stored with mirt's item and name, in mirt's order (the columns of L).
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quad <- list(quadpts = 81, theta_lim = c(-8, 8))
tech <- list(NCYCLES = 50000, theta_lim = quad$theta_lim)
common <- list(TOL = 1e-10, accelerate = "none", optimizer = "NR", verbose = FALSE)

fit_case <- function(dat, itemtype) {
  do.call(mirt, c(list(dat, 1, itemtype = itemtype, SE = TRUE, SE.type = "Oakes",
                       quadpts = quad$quadpts, technical = tech), common))
}

estimated <- function(m) {
  sv <- mod2values(m)
  sv <- sv[sv$est, ]
  list(item = sv$item, name = sv$name, value = sv$value)
}

plci_json <- function(m) {
  sv <- mod2values(m)
  # PLCI.mirt() fails on the 3PL guessing parameter (search_bound = TRUE stops with
  # "got.LL$vals: $ operator is invalid for atomic vectors"; FALSE returns 0 and 1, not
  # converged), so only the other parameters are profiled (VALIDATION.md V65).
  keep <- sv$est & sv$name != "g"
  p <- PLCI.mirt(m, parnum = sv$parnum[keep], verbose = FALSE)
  bad <- !(p$lower_conv & p$upper_conv)
  if (any(bad)) cat("PLCI not converged:", paste(p$Item[bad], p$parnam[bad]), "\n")
  list(item = p$Item, name = p$parnam, value = p$value,
       lower = p[["lower_2.5"]], upper = p[["upper_97.5"]],
       lower_converged = p$lower_conv, upper_converged = p$upper_conv)
}

case_json <- function(m, dat, itemtype, description, walds = list()) {
  list(
    meta = list(converged = extract.mirt(m, "converged"), description = description),
    itemtype = itemtype,
    items = colnames(dat),
    responses = unname(as.matrix(dat)),
    loglik = extract.mirt(m, "logLik"),
    estimated = estimated(m),
    wald = walds,
    plci = plci_json(m)
  )
}

wald_json <- function(m, L, C = NULL) {
  w <- if (is.null(C)) wald(m, L) else wald(m, L, C)
  list(L = unname(L), C = if (is.null(C)) NULL else unname(C), W = w$W, df = w$df, p = w$p)
}

cases <- list()

lsat <- expand.table(LSAT7)
m <- fit_case(lsat, "2PL")
n_par <- sum(mod2values(m)$est)
L1 <- matrix(0, 1, n_par); L1[1, 1] <- 1; L1[1, 5] <- -1                 # a1 = a3
L2 <- matrix(0, 2, n_par); L2[1, c(1, 3)] <- c(1, -1); L2[2, c(1, 5)] <- c(1, -1)  # a1 = a2 = a3
L3 <- matrix(0, 1, n_par); L3[1, c(2, 4)] <- 1                            # d1 + d2 = 0.5
cases[["lsat7"]] <- case_json(m, lsat, "2PL", "LSAT7 2PL",
                              list(wald_json(m, L1), wald_json(m, L2),
                                   wald_json(m, L3, C = 0.5)))

set.seed(20261130)
n <- 2000; j <- 8
a <- rlnorm(j, 0.2, 0.2); d <- rnorm(j); g <- runif(j, 0.1, 0.25)
dat3 <- as.data.frame(simdata(matrix(a), matrix(d), n, itemtype = "3PL", guess = g))
colnames(dat3) <- sprintf("t%02d", seq_len(j))
m3 <- fit_case(dat3, "3PL")
cases[["3pl"]] <- case_json(m3, dat3, "3PL", "3PL, 8 items, N = 2000")

mr <- fit_case(lsat, "Rasch")
cases[["rasch"]] <- case_json(mr, lsat, "Rasch", "LSAT7 Rasch, latent variance free")

res <- list(
  meta = list(case = "v65_wald_plci",
              description = "V65: wald() and PLCI.mirt() on LSAT7 2PL / Rasch and a 3PL",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), TOL = 1e-10, quadpts = quad$quadpts,
              theta_lim = quad$theta_lim, grid_check = quad$theta_lim,
              converged = all(vapply(cases, function(x) isTRUE(x$meta$converged), logical(1)))),
  cases = cases
)
path <- file.path(out_dir, "v65_wald_plci.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
