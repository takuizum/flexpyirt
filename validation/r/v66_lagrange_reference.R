# V66 reference values (VALIDATION.md V66, DESIGN.md §38, #183): Lagrange multiplier (score) tests
# with mirt's lagrange(). Run from the repository root:
#   Rscript validation/r/v66_lagrange_reference.R
# Writes tests/reference/v66_lagrange.json. CI does not run R; the JSON file is committed.
#
# Cases (optimizer = "NR", accelerate = "none", TOL = 1e-10, 81 points on [-8, 8]):
#   "rasch": LSAT7 Rasch (latent variance free). Tests: release each item's fixed slope a1 (five
#            tests) and the slopes of items 2 and 3 together.
#   "dif":   2PL, 8 items, two groups of 1000 (B: mean 0.4, variance 1.3), intercept DIF of -0.6
#            in item 3 for group B. Fitted with every item equal across groups and the focal mean
#            and variance free. Tests for every item: release group B's d, group B's a1, and both.
# mirt's lagrange() computes its information matrix with mirt(dat, model, sv = ...) without the item
# type or the constraints, i.e. for a different model (for the Rasch case: every slope free and
# the latent variance fixed), so its statistics are wrong (VALIDATION.md V66). They are stored as
# `mirt_lagrange` for the record. The reference `X2` is the same statistic built correctly from
# mirt's own pieces (lm_correct()): the Richardson numerical gradient of mirt's log-likelihood in
# the released parameters at the restricted estimates, and mirt's Oakes information of the
# released model (the item type kept, the released parameters estimated and their const set to
# "none"), with the full score: LM = g' I^-1 g over every free parameter of the released model.
# lagrange() also keeps only the released parameters' gradient, g_r' [I^-1]_rr g_r, which is the
# score statistic only when the other scores are zero: true when a fixed parameter is released,
# not when an equality is split (the parameter still shared then has a nonzero score). It also sets
# const to "none" on a copy it does not use.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
quad <- list(quadpts = 81, theta_lim = c(-8, 8))
tech <- list(NCYCLES = 50000, theta_lim = quad$theta_lim)
common <- list(TOL = 1e-10, accelerate = "none", optimizer = "NR", verbose = FALSE,
               quadpts = quad$quadpts, technical = tech, SE = TRUE, SE.type = "Oakes")

lm_correct <- function(mod, pns, itemtype, dat, group = NULL) {
  sv <- mod2values(mod)
  sv2 <- sv
  sv2$est[pns] <- TRUE
  # mod2values() holds the equality constraints in its const column: release them there.
  sv2$const[pns] <- "none"
  left <- table(sv2$const[sv2$const != "none"])
  sv2$const[sv2$const %in% names(left)[left < 2]] <- "none"  # a group of one is no constraint
  tech_info <- c(tech, list(infoAsVcov = TRUE, warn = FALSE, message = FALSE))
  refit <- function(s, se) {
    args <- list(dat, 1, itemtype = itemtype, pars = s, TOL = NaN,
                 quadpts = quad$quadpts, technical = tech_info, verbose = FALSE, SE = se,
                 SE.type = "Oakes")
    if (is.null(group)) do.call(mirt, args) else do.call(multipleGroup, c(args, list(group = group)))
  }
  info <- vcov(refit(sv2, TRUE))
  # One column per free parameter of the released model; a constrained set moves together.
  cols <- as.integer(sub(".*\\.", "", colnames(info)))
  members <- lapply(cols, function(p) {
    cid <- sv2$const[sv2$parnum == p]
    if (cid == "none") p else sv2$parnum[sv2$const == cid]
  })
  loglik <- function(par) {
    s <- sv2
    for (j in seq_along(members)) s$value[members[[j]]] <- par[j]
    extract.mirt(refit(s, FALSE), "logLik")
  }
  # The full score: after an equality is split, the parameter still shared by the other groups
  # has a nonzero score too, so the statistic is g' I^-1 g over every free parameter.
  g <- mirt:::numerical_deriv(sv2$value[cols], loglik, type = "Richardson")
  as.numeric(g %*% solve(info, g))
}

test_json <- function(m, sv, tests, labels, itemtype, dat, group = NULL) {
  res <- lagrange(m, parnum = tests)
  x2 <- vapply(tests, function(pns) lm_correct(m, pns, itemtype, dat, group), numeric(1))
  list(labels = labels, X2 = x2, df = lengths(tests),
       mirt_lagrange = list(X2 = unname(res$X2), df = unname(res$df), p = unname(res$p)))
}

cases <- list()

lsat <- expand.table(LSAT7)
mr <- do.call(mirt, c(list(lsat, 1, itemtype = "Rasch"), common))
sv <- mod2values(mr)
slope <- function(i) sv$parnum[sv$item == colnames(lsat)[i] & sv$name == "a1"]
tests <- c(lapply(1:5, slope), list(c(slope(2), slope(3))))
labels <- c(lapply(1:5, function(i) paste0(colnames(lsat)[i], ".a")),
            list(c(paste0(colnames(lsat)[2], ".a"), paste0(colnames(lsat)[3], ".a"))))
cases[["rasch"]] <- list(
  meta = list(converged = extract.mirt(mr, "converged")),
  itemtype = "Rasch", items = colnames(lsat), responses = unname(as.matrix(lsat)),
  loglik = extract.mirt(mr, "logLik"),
  tests = test_json(mr, sv, tests, labels, "Rasch", lsat)
)

set.seed(20261130)
j <- 8; n <- 1000
a <- rlnorm(j, 0, 0.25); d <- rnorm(j)
d_b <- d; d_b[3] <- d[3] - 0.6
dat <- rbind(simdata(matrix(a), matrix(d), n, itemtype = "2PL"),
             simdata(matrix(a), matrix(d_b), n, itemtype = "2PL", mu = 0.4, sigma = matrix(1.3)))
dat <- as.data.frame(dat)
colnames(dat) <- sprintf("q%02d", seq_len(j))
grp <- rep(c("A", "B"), each = n)
mg <- do.call(multipleGroup, c(list(dat, 1, group = grp,
                                    invariance = c(colnames(dat), "free_means", "free_var")),
                               common))
svg <- mod2values(mg)
pn <- function(item, name) svg$parnum[svg$group == "B" & svg$item == item & svg$name == name]
tests <- list(); labels <- list()
for (it in colnames(dat)) {
  tests <- c(tests, list(pn(it, "d"), pn(it, "a1"), c(pn(it, "a1"), pn(it, "d"))))
  labels <- c(labels, list(paste0("B.", it, ".d"), paste0("B.", it, ".a"),
                           c(paste0("B.", it, ".a"), paste0("B.", it, ".d"))))
}
cases[["dif"]] <- list(
  meta = list(converged = extract.mirt(mg, "converged")),
  itemtype = "2PL", items = colnames(dat), responses = unname(as.matrix(dat)), group = grp,
  loglik = extract.mirt(mg, "logLik"),
  tests = test_json(mg, svg, tests, labels, "2PL", dat, grp)
)

res <- list(
  meta = list(case = "v66_lagrange",
              description = "V66: lagrange() on LSAT7 Rasch slopes and two-group DIF (2PL)",
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), TOL = 1e-10, quadpts = quad$quadpts,
              theta_lim = quad$theta_lim, grid_check = quad$theta_lim,
              converged = all(vapply(cases, function(x) isTRUE(x$meta$converged), logical(1)))),
  cases = cases
)
path <- file.path(out_dir, "v66_lagrange.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
