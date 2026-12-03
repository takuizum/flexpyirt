# Projective IRT reference values for 3PL, GPCM and nominal items (VALIDATION.md V61c-e,
# DESIGN.md §32.1) from R mirt's pirt(). Run from the repository root:
#   Rscript validation/r/v61_projection_items_reference.R
# Writes tests/reference/v61_projection_items.json. CI does not run R; the JSON is committed.
#
# Parent models: bfactor() with the settings of v61_projection_reference.R (Gibbons-Hedeker
# dimension reduction, optimizer = "NR", accelerate = "none", TOL = 1e-10, SE.type = "Oakes",
# 31 points per dimension on [-6, 6]).
#
# Projections (pirt(mod, project = 1), onto the general factor):
#   - estimator = "MML" with SE.type = "Oakes", "complete" and "Richardson" (flexpyirt se =
#     "oakes", "complete", "hessian"); TOL = 1e-10 is passed to mirt().
#     3PL: flexpyirt keeps g (and u) at the parent's estimates (DESIGN.md §32.1). mirt's pirt()
#     re-estimates g by default, so the reference passes `pars`: the projected model's values
#     table (pirt(mod, pars = "values")) with g at the parent's estimates and est = FALSE.
#     pirt()'s default (g re-estimated) is recorded as `mml_free_g` for DESIGN.md §32.1; it is
#     not a reference value.
#   - estimator = "LKA" and "FA" (closed forms, with FA's delta-method SEs): 3PL only. mirt
#     transforms a1 and d and drops g and u.
#   GPCM and nominal items are projected by MML only (the closed forms do not apply, §32.1).
#
# Parameter mapping (mirt -> flexpyirt): a1 -> a; 3PL d, g, u unchanged; gpcm d1..d{K-1}
# unchanged (mirt's d0 = 0 and ak0..ak{K-1} = 0..K-1 are fixed); nominal ak1..ak{K-2} and
# d1..d{K-1} unchanged (ak0 = 0, ak{K-1} = K-1 and d0 = 0 are fixed).
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

pack_patterns <- function(dat) {
  key <- apply(dat, 1, paste, collapse = ",")
  first <- !duplicated(key)
  pats <- as.matrix(dat[first, , drop = FALSE])
  list(patterns = unname(pats), counts = as.integer(table(key)[key[first]]))
}

# flexpyirt's non-slope parameters of each item type, by mirt column name.
other_names <- function(itemtype, n_cat) {
  switch(itemtype,
    "3PL" = c("d", "g", "u"),
    "gpcm" = paste0("d", seq_len(n_cat - 1L)),
    "nominal" = c(if (n_cat > 2L) paste0("ak", seq_len(n_cat - 2L)), paste0("d", seq_len(n_cat - 1L)))
  )
}
# The projected parameters estimated by MML (3PL: g and u are fixed at the parent's values).
mml_names <- function(itemtype, n_cat) {
  if (itemtype == "3PL") c("a1", "d") else c("a1", other_names(itemtype, n_cat))
}

run_case <- function(case, description, dat, specific, itemtype, n_cat, quadpts = 31L,
                     theta_lim = c(-6, 6)) {
  items <- colnames(dat)
  model <- rep(NA_integer_, ncol(dat))
  for (s in seq_along(specific)) model[match(specific[[s]], items)] <- s
  n_factors <- length(specific) + 1L
  t0 <- proc.time()[3L]
  m <- bfactor(
    dat, model,
    itemtype = itemtype, SE = TRUE, SE.type = "Oakes", quadpts = quadpts, TOL = 1e-10,
    accelerate = "none", optimizer = "NR",
    technical = list(NCYCLES = 20000L, theta_lim = theta_lim), verbose = FALSE
  )
  conv <- isTRUE(extract.mirt(m, "converged"))
  grid_check <- range(m@Model$Theta)
  stopifnot(conv, all(grid_check == theta_lim), nrow(m@Model$Theta) == quadpts^2)

  cf <- coef(m)  # printSE = TRUE would label the 3PL asymptotes on the logit scale
  keep_parent <- c(paste0("a", seq_len(n_factors)), other_names(itemtype, n_cat))
  parent <- lapply(items, function(i) as.list(cf[[i]]["par", keep_parent]))
  if (itemtype == "3PL") {
    # Keep every lower asymptote off its bound: at g = 0 the parent's information for g is
    # singular on mirt's logit scale, and the delta-method SEs are not comparable.
    stopifnot(min(vapply(parent, function(x) x$g, numeric(1))) > 0.02)
  }
  names(parent) <- items

  # MML-PIRT; for the 3PL with g fixed at the parent's estimates.
  pirt_args <- list(TOL = 1e-10)
  if (itemtype == "3PL") {
    sv <- pirt(m, SE = FALSE, pars = "values")
    for (i in items) {
      for (p in c("g", "u")) {
        row <- sv$item == i & sv$name == p
        stopifnot(sum(row) == 1L)
        sv$value[row] <- parent[[i]][[p]]
        sv$est[row] <- FALSE
      }
    }
    pirt_args$pars <- sv
  }
  se_types <- c(oakes = "Oakes", complete = "complete", hessian = "Richardson")
  fits <- lapply(se_types, function(st) {
    pm <- do.call(pirt, c(list(m), pirt_args, list(SE.type = st)))
    stopifnot(isTRUE(extract.mirt(pm, "converged")))
    coef(pm, printSE = TRUE)
  })
  keep <- mml_names(itemtype, n_cat)
  mml <- lapply(items, function(i) {
    par <- fits$oakes[[i]]["par", keep]
    names(par) <- sub("^a1$", "a", keep)
    se <- lapply(fits, function(pcf) {
      v <- pcf[[i]]["SE", keep]
      names(v) <- names(par)
      as.list(v)
    })
    list(estimate = as.list(par), se = se)
  })
  names(mml) <- items

  out <- list(mml = mml)
  if (itemtype == "3PL") {
    free <- pirt(m, TOL = 1e-10, SE = FALSE)
    stopifnot(isTRUE(extract.mirt(free, "converged")))
    fcf <- coef(free, simplify = TRUE)$items
    out$mml_free_g <- lapply(items, function(i) {
      v <- fcf[i, c("a1", "d", "g")]
      names(v) <- c("a", "d", "g")
      as.list(v)
    })
    names(out$mml_free_g) <- items

    closed <- function(mat, se = NULL) {
      res <- lapply(seq_along(items), function(k) {
        nm <- colnames(mat)
        r <- list(estimate = setNames(as.list(unname(mat[k, ])), nm))
        if (!is.null(se)) r$se <- setNames(as.list(unname(se[k, ])), nm)
        r
      })
      names(res) <- items
      res
    }
    lka <- pirt(m, estimator = "LKA")
    fa <- pirt(m, estimator = "FA")
    stopifnot(is.list(fa), !is.null(fa$SE), identical(colnames(lka), c("a", "d")))
    colnames(fa$items) <- colnames(lka)
    out$lka <- closed(lka)
    out$fa <- closed(fa$items, fa$SE)
  }
  elapsed <- proc.time()[3L] - t0

  packed <- pack_patterns(dat)
  cat(sprintf("%-16s loglik=%.6f iter=%d n_pat=%d time=%.1fs\n", case,
              extract.mirt(m, "logLik"), extract.mirt(m, "iterations"),
              nrow(packed$patterns), elapsed))
  c(
    list(
      meta = list(
        case = case, description = description, itemtype = itemtype, n_factors = n_factors,
        n_cat = n_cat, quadpts = quadpts, theta_lim = theta_lim, grid_check = grid_check,
        TOL = 1e-10, accelerate = "none", optimizer = "NR", converged = conv,
        iterations = extract.mirt(m, "iterations")
      ),
      items = items,
      specific = specific,
      patterns = packed$patterns,
      counts = packed$counts,
      parent = list(loglik = extract.mirt(m, "logLik"), params = parent)
    ),
    out
  )
}

cases <- list()

# ---- V61c: bifactor 3PL, three testlets of five items ------------------------------------------
set.seed(20261202)
J <- 15L
a <- matrix(0, nrow = J, ncol = 4L)
a[, 1] <- c(1.6, 1.2, 1.9, 1.4, 1.1, 1.7, 1.3, 1.5, 1.0, 1.8, 1.4, 1.2, 1.6, 1.3, 1.5)
a[1:5, 2] <- c(1.2, 0.9, 1.4, 1.0, 1.1)
a[6:10, 3] <- c(0.8, 1.1, 0.7, 1.0, 0.9)
a[11:15, 4] <- c(0.6, 0.9, 0.7, 1.0, 0.8)
# Moderately hard items, so the data inform each lower asymptote (V61c keeps every g off 0).
d <- seq(-1.5, 0.3, length.out = J)
g <- rep(c(0.2, 0.25, 0.15), 5)
dat <- as.data.frame(simdata(a, d, 4000L, itemtype = "3PL", guess = g, sigma = diag(4)))
colnames(dat) <- sprintf("t%02d", seq_len(J))
cases$bifactor_3pl <- run_case(
  case = "bifactor_3pl",
  description = "V61c: bifactor 3PL (s1 = t01-t05, s2 = t06-t10, s3 = t11-t15), N = 4000",
  dat = dat,
  specific = list(s1 = sprintf("t%02d", 1:5), s2 = sprintf("t%02d", 6:10), s3 = sprintf("t%02d", 11:15)),
  itemtype = "3PL", n_cat = 2L
)

# ---- V61d: bifactor GPCM (K = 4), two testlets of four items and two general-only items --------
set.seed(20261203)
J <- 10L; K <- 4L
a <- matrix(0, nrow = J, ncol = 3L)
a[, 1] <- c(1.1, 0.9, 1.3, 1.0, 1.2, 0.8, 1.4, 1.0, 0.9, 1.1)
a[1:4, 2] <- c(1.0, 1.2, 0.8, 0.9)
a[5:8, 3] <- c(0.7, 0.9, 1.1, 0.8)
d <- t(sapply(seq_len(J), function(j) c(0, 1.2, 1.4, 0.3) + c(0, 1, 2, 3) * (j - 5.5) * 0.08))
dat <- as.data.frame(simdata(a, d, 1500L, itemtype = "gpcm", sigma = diag(3)))
colnames(dat) <- sprintf("p%02d", seq_len(J))
stopifnot(all(apply(dat, 2, function(x) length(unique(x)) == K)))
cases$bifactor_gpcm <- run_case(
  case = "bifactor_gpcm",
  description = "V61d: bifactor GPCM (K = 4; s1 = p01-p04, s2 = p05-p08; p09, p10 general only)",
  dat = dat,
  specific = list(s1 = sprintf("p%02d", 1:4), s2 = sprintf("p%02d", 5:8)),
  itemtype = "gpcm", n_cat = K
)

# ---- V61e: bifactor nominal (K = 3), two testlets of four items ---------------------------------
set.seed(20261204)
J <- 8L; K <- 3L
a <- matrix(0, nrow = J, ncol = 3L)
a[, 1] <- c(1.2, 1.0, 1.4, 1.1, 0.9, 1.3, 1.0, 1.2)
a[1:4, 2] <- c(0.9, 1.1, 0.8, 1.0)
a[5:8, 3] <- c(1.0, 0.7, 0.9, 0.8)
ak <- matrix(c(0, 0.8, 2), nrow = J, ncol = K, byrow = TRUE)
ak[, 2] <- c(0.6, 0.9, 1.2, 0.7, 1.0, 1.3, 0.8, 1.1)
d <- t(sapply(seq_len(J), function(j) c(0, 0.8, 0.2) + c(0, 1, 2) * (j - 4.5) * 0.1))
dat <- as.data.frame(simdata(a, d, 2000L, itemtype = "nominal", nominal = ak, sigma = diag(3)))
colnames(dat) <- sprintf("n%02d", seq_len(J))
stopifnot(all(apply(dat, 2, function(x) length(unique(x)) == K)))
cases$bifactor_nominal <- run_case(
  case = "bifactor_nominal",
  description = "V61e: bifactor nominal (K = 3; s1 = n01-n04, s2 = n05-n08)",
  dat = dat,
  specific = list(s1 = sprintf("n%02d", 1:4), s2 = sprintf("n%02d", 5:8)),
  itemtype = "nominal", n_cat = K
)

bundle <- list(
  meta = list(
    case = "v61_projection_items",
    description = "V61c-e: projective IRT for 3PL, GPCM and nominal items, mirt pirt() on bfactor() fits",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    TOL = 1e-10,
    accelerate = "none",
    optimizer = "NR",
    theta_lim = c(-6, 6),
    grid_check = c(-6, 6),
    converged = all(vapply(cases, function(c) isTRUE(c$meta$converged), logical(1)))
  ),
  cases = cases
)
stopifnot(isTRUE(bundle$meta$converged))

path <- file.path(out_dir, "v61_projection_items.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
