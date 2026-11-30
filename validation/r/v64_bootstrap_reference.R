# V64 reference values (VALIDATION.md V64, DESIGN.md §36, #181): nonparametric bootstrap standard
# errors with mirt's boot.mirt(). Run from the repository root:
#   Rscript validation/r/v64_bootstrap_reference.R
# Writes tests/reference/v64_bootstrap.json. CI does not run R; the JSON file is committed.
#
# boot.mirt() resamples respondents (boot::boot, ordinary nonparametric bootstrap) and refits.
# The bootstrap is random, so flexpyirt's bootstrap SEs (other random draws) agree with these only
# up to Monte Carlo error: with R = 2000 replicates on each side the relative error of an SE is
# about 1 / sqrt(2 R) = 1.6% per side. The Oakes SEs of the fit are stored as well.
#
# Cases: (a) 2PL, 10 items, N = 1500, 5% MCAR; (b) GRM with 4 categories, 6 items, N = 1000.
# As in m2_reference.R: optimizer = "NR", accelerate = "none", 81 points on [-8, 8]; TOL = 1e-6
# for the fit and the replicates.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quad <- list(quadpts = 81, theta_lim = c(-8, 8))
tech <- list(NCYCLES = 50000, theta_lim = quad$theta_lim)
common <- list(TOL = 1e-6, accelerate = "none", optimizer = "NR", verbose = FALSE)
n_boot <- as.integer(Sys.getenv("V64_N_BOOT", "2000"))  # smaller only for a smoke run

clean <- function(cf, items) {
  out <- lapply(items, function(i) {
    x <- cf[[i]]
    keep <- colnames(x)[grepl("^(a1|d[0-9]*)$", colnames(x))]
    nm <- sub("^a1$", "a", keep)
    est <- setNames(as.list(x["par", keep]), nm)
    se <- setNames(as.list(x["SE", keep]), paste0(nm, "_se"))
    c(est, se)
  })
  setNames(out, items)
}

run_case <- function(name, dat, itemtype, description) {
  m <- do.call(mirt, c(list(dat, 1, itemtype = itemtype, SE = TRUE, SE.type = "Oakes",
                            quadpts = quad$quadpts, technical = tech), common))
  oakes <- clean(coef(m, printSE = TRUE), colnames(dat))
  set.seed(64)
  elapsed <- system.time(
    b <- boot.mirt(m, R = n_boot, technical = tech, quadpts = quad$quadpts, TOL = 1e-6,
                   optimizer = "NR")
  )[["elapsed"]]
  # boot.mirt() returns a boot object: b$t has one column per estimated parameter, in the order
  # of mod2values(m)[est, ]. The bootstrap SE is each column's standard deviation.
  sv <- mod2values(m)
  sv <- sv[sv$est, ]
  stopifnot(ncol(b$t) == nrow(sv))
  ok <- stats::complete.cases(b$t)
  boot_se <- apply(b$t[ok, , drop = FALSE], 2, stats::sd)
  boot_cf <- lapply(setNames(colnames(dat), colnames(dat)), function(i) {
    rows <- which(sv$item == i)
    nm <- sub("^a1$", "a", sv$name[rows])
    setNames(as.list(boot_se[rows]), paste0(nm, "_se"))
  })
  list(
    meta = list(case = paste0("v64_", name), description = description,
                converged = extract.mirt(m, "converged"), n_boot = n_boot,
                n_boot_used = sum(ok),
                elapsed_seconds = elapsed),
    itemtype = itemtype,
    items = colnames(dat),
    responses = unname(as.matrix(dat)),
    oakes = oakes,
    boot = boot_cf
  )
}

set.seed(20261130)
cases <- list()
n <- 1500; j <- 10
dat <- as.data.frame(simdata(matrix(rlnorm(j, 0, 0.3)), matrix(rnorm(j)), n, itemtype = "2PL"))
colnames(dat) <- sprintf("q%02d", seq_len(j))
dat[matrix(runif(n * j) < 0.05, n, j)] <- NA
cases[["2pl"]] <- run_case("2pl", dat, "2PL", "V64 2PL: 10 items, N = 1500, 5% MCAR")

n <- 1000; j <- 6
d <- cbind(rnorm(j, 1.5, 0.3), rnorm(j, 0, 0.3), rnorm(j, -1.5, 0.3))
dat <- as.data.frame(simdata(matrix(rlnorm(j, 0.2, 0.25)), d, n, itemtype = "graded"))
colnames(dat) <- sprintf("g%02d", seq_len(j))
cases[["grm"]] <- run_case("grm", dat, "graded", "V64 GRM: 4 categories, 6 items, N = 1000")

res <- list(
  meta = list(case = "v64_bootstrap",
              description = "V64: nonparametric bootstrap SEs with boot.mirt (2PL, GRM)",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), quadpts = quad$quadpts, theta_lim = quad$theta_lim,
              grid_check = quad$theta_lim, n_boot = n_boot,
              converged = all(vapply(cases, function(x) isTRUE(x$meta$converged), logical(1)))),
  cases = cases
)
path <- file.path(out_dir, "v64_bootstrap.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
for (nm in names(cases)) cat(nm, "boot.mirt seconds:", cases[[nm]]$meta$elapsed_seconds, "\n")
cat("wrote", path, "\n")
