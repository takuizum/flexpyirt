# V88 reference values (VALIDATION.md V88: exploratory MIRT with 3PL, 4PL and nominal items,
# DESIGN.md §41.3) from R mirt.
# Run from the repository root:  Rscript validation/r/v88_exploratory_items_reference.R
# Writes tests/reference/v88_exploratory_items.json. CI does not run R; the JSON is committed.
#
# As V75 (validation/r/v75_exploratory_reference.R): `mirt(data, 2, itemtype = )` on a 31-point
# product grid per dimension on [-6, 6], SE.type = "Oakes", TOL = 1e-8, accelerate = "squarem",
# mirt's echelon identification on the last item (flexpyirt's default anchors).
#
# Scale of g and u: mirt estimates them on the logit scale and coef(m, printSE = TRUE) reports
# "logit(g)" / "logit(u)" with logit-scale SEs; they are converted to the natural scale as in
# m3_reference.R (g = plogis(logit g), SE_g = g (1 - g) SE_logit(g)).
#
# Nominal items: mirt's parameters are a1, a2, ak0..ak(K-1), d0..d(K-1) with ak0 = 0,
# ak(K-1) = K - 1 and d0 = 0 fixed; flexpyirt's are a1, a2, ak1..ak(K-2), d1..d(K-1).
#
# Rotated output (summary(rotate = ) loadings, Phi, h2) is stored for each case. coef(rotate = )
# slopes and fscores(rotate = ) EAPs are stored for 3PL and 4PL only: for nominal items mirt's
# Lambdas() multiplies the slopes by max(ak) / (K - 1) * sqrt((K - 1) 1.702) and the sign of a1, and
# coef() / fscores() use the model rebuilt from those loadings (issue #20, item 26, for GPCM).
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
  patterns <- as.matrix(dat[first, , drop = FALSE])
  counts <- as.integer(table(factor(key, levels = key[first])))
  list(patterns = unname(patterns), counts = counts)
}

extract_item <- function(par, se, n_factors) {
  nm <- names(par)
  out <- list()
  put <- function(name, value, value_se) {
    out[[name]] <<- unname(value)
    out[[paste0(name, "_se")]] <<- if (is.na(value_se)) NA else unname(value_se)
  }
  for (m in seq_len(n_factors)) put(paste0("a", m), par[[paste0("a", m)]], se[[paste0("a", m)]])
  if ("d" %in% nm) put("d", par[["d"]], se[["d"]])
  for (p in c("g", "u")) {
    lp <- sprintf("logit(%s)", p)
    # An estimated asymptote (a fixed one is stored as logit +-999 with no SE).
    if (lp %in% nm && abs(par[[lp]]) < 900) {
      v <- plogis(par[[lp]])
      put(p, v, v * (1 - v) * se[[lp]])
    } else if (p %in% nm && par[[p]] > 1e-12 && par[[p]] < 1 - 1e-12) {
      # Without SEs coef(printSE = TRUE) reports the natural scale (the 4PL case with priors).
      put(p, par[[p]], NA)
    }
  }
  aks <- grep("^ak[0-9]+$", nm, value = TRUE)
  if (length(aks)) {
    k <- length(aks)
    for (i in seq_len(k - 2L)) put(paste0("ak", i), par[[paste0("ak", i)]], se[[paste0("ak", i)]])
    for (i in seq_len(k - 1L)) put(paste0("d", i), par[[paste0("d", i)]], se[[paste0("d", i)]])
  }
  out
}

extract_items <- function(m, items, n_factors) {
  cf <- coef(m, printSE = TRUE)
  # mirt drops the SE row when it cannot invert the information (the 4PL case with priors).
  params <- lapply(items, function(i) {
    x <- cf[[i]]
    se <- if ("SE" %in% rownames(x)) x["SE", ] else setNames(rep(NA_real_, ncol(x)), colnames(x))
    extract_item(x["par", ], se, n_factors)
  })
  names(params) <- items
  params
}

rotations <- c("oblimin", "geominQ", "varimax", "promax")

rotated_output <- function(m, items, n_factors, patterns, scores) {
  res <- list()
  for (r in rotations) {
    s <- summary(m, rotate = r, verbose = FALSE)
    entry <- list(
      loadings = unname(as.matrix(s$rotF)),
      phi = unname(as.matrix(s$fcor)),
      h2 = unname(as.numeric(s$h2))
    )
    if (scores) {
      cf <- coef(m, rotate = r, verbose = FALSE)
      entry$slopes <- unname(t(sapply(items, function(i) cf[[i]][1L, paste0("a", seq_len(n_factors))])))
      sc <- fscores(m, rotate = r, method = "EAP", response.pattern = patterns, verbose = FALSE)
      entry$eap <- unname(as.matrix(sc[, paste0("F", seq_len(n_factors)), drop = FALSE]))
    }
    res[[r]] <- entry
  }
  none <- summary(m, rotate = "none", verbose = FALSE)
  res[["none"]] <- list(loadings = unname(as.matrix(none$rotF)), h2 = unname(as.numeric(none$h2)))
  res
}

run_case <- function(case, description, dat, itemtype, n_factors = 2L, quadpts = 31L,
                     theta_lim = c(-6, 6), n_eap = 40L, tol = 1e-8, scores = TRUE,
                     beta_priors = NULL) {
  items <- colnames(dat)
  pars <- NULL
  if (!is.null(beta_priors)) {
    # Beta priors on the natural-scale asymptotes (mirt's "expbeta": dbeta(plogis(logit g)),
    # no Jacobian; flexpyirt's BetaPrior, as validated in m3_priors_reference.R).
    pars <- mirt(dat, n_factors, itemtype = itemtype, pars = "values")
    for (p in names(beta_priors)) {
      rows <- pars$name == p & pars$est
      pars$prior.type[rows] <- "expbeta"
      pars$prior_1[rows] <- beta_priors[[p]][1]
      pars$prior_2[rows] <- beta_priors[[p]][2]
    }
  }
  t0 <- proc.time()[3L]
  m <- mirt(
    dat, n_factors,
    itemtype = itemtype,
    pars = pars,
    quadpts = quadpts,
    SE = TRUE,
    SE.type = "Oakes",
    TOL = tol,
    accelerate = "squarem",
    technical = list(theta_lim = theta_lim, NCYCLES = 50000L),
    verbose = FALSE
  )
  seconds <- unname(proc.time()[3L] - t0)
  conv <- isTRUE(extract.mirt(m, "converged"))
  grid_check <- range(m@Model$Theta)
  stopifnot(conv, all(grid_check == theta_lim), nrow(m@Model$Theta) == quadpts^n_factors)
  values <- mod2values(m)
  fixed_zero <- values[values$name %in% paste0("a", seq_len(n_factors)) & !values$est,
                       c("item", "name")]
  packed <- pack_patterns(dat)
  eap_patterns <- packed$patterns[seq_len(min(n_eap, nrow(packed$patterns))), , drop = FALSE]
  colnames(eap_patterns) <- items
  cat(sprintf("%s: loglik=%.6f iter=%d time=%.0fs\n", case, extract.mirt(m, "logLik"),
              extract.mirt(m, "iterations"), seconds))
  list(
    meta = list(
      case = case,
      description = description,
      itemtype = itemtype,
      n_factors = n_factors,
      quadpts = quadpts,
      theta_lim = theta_lim,
      grid_check = grid_check,
      n_nodes = nrow(m@Model$Theta),
      TOL = tol,
      converged = conv,
      iterations = extract.mirt(m, "iterations"),
      seconds = seconds,
      beta_priors = beta_priors
    ),
    items = items,
    fixed_zero = list(item = as.character(fixed_zero$item), param = fixed_zero$name),
    patterns = packed$patterns,
    counts = packed$counts,
    loglik = extract.mirt(m, "logLik"),
    params = extract_items(m, items, n_factors),
    eap_patterns = unname(eap_patterns),
    rotated = rotated_output(m, items, n_factors, eap_patterns, scores)
  )
}

cases <- list()

# ---- V88a: 3PL, two factors --------------------------------------------------------------------
# Hard-to-moderate items with strong slopes so that the lower asymptotes are interior (m3_reference.R).
set.seed(20261210)
J <- 12L
a <- matrix(0, J, 2)
a[1:7, 1] <- runif(7, 1.4, 2.4)
a[6:12, 2] <- runif(7, 1.4, 2.4)
d <- matrix(runif(J, -1.5, 0.5))
g <- matrix(runif(J, 0.1, 0.25))
dat <- as.data.frame(simdata(a, d, 5000L, itemtype = "3PL", guess = g))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$`3pl_2d` <- run_case("3pl_2d", "V88a: exploratory 3PL, two factors, J = 12, N = 5000",
                           dat, "3PL")

# ---- V88b: 4PL, two factors --------------------------------------------------------------------
set.seed(20261211)
J <- 12L
a <- matrix(0, J, 2)
a[1:7, 1] <- runif(7, 1.8, 2.8)
a[6:12, 2] <- runif(7, 1.8, 2.8)
d <- matrix(runif(J, -0.5, 0.5))
g <- matrix(runif(J, 0.1, 0.2))
u <- matrix(runif(J, 0.8, 0.9))
dat <- as.data.frame(simdata(a, d, 10000L, itemtype = "4PL", guess = g, upper = u))
colnames(dat) <- sprintf("i%02d", seq_len(J))
# Without priors mirt's EM made no visible progress towards TOL = 1e-8 in two CPU hours (the
# asymptotes are weakly determined), so g ~ Beta(3, 17) and u ~ Beta(17, 3) (MAP).
cases$`4pl_2d` <- run_case("4pl_2d",
                           "V88b: exploratory 4PL, two factors, J = 12, N = 10000, Beta priors",
                           dat, "4PL", beta_priors = list(g = c(3, 17), u = c(17, 3)))

# ---- V88c: nominal (4 categories), two factors -------------------------------------------------
# Scoring functions ak = (0, ak1, ak2, 3) with some interior values out of order.
set.seed(20261212)
J <- 8L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 0.6, 1.2)
a[4:8, 2] <- runif(5, 0.6, 1.2)
ak <- cbind(0, matrix(c(1, 2, 1.4, 1.2, 0.8, 2.3, 1, 2, 0.5, 1.6, 1.2, 2.6, 1, 2, 1.8, 0.9),
                      ncol = 2, byrow = TRUE), 3)
d <- cbind(0, t(sapply(seq_len(J), function(j) cumsum(rnorm(3, 0.2, 0.7)))))
dat <- as.data.frame(simdata(a, d, 2500L, itemtype = "nominal", nominal = ak))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$nominal_2d <- run_case("nominal_2d",
                             "V88c: exploratory nominal (K = 4), two factors, J = 8, N = 2500",
                             dat, "nominal", scores = FALSE)

# Drop mirt's matrix classes (mirt_matrix, loadings), which jsonlite cannot write.
strip_classes <- function(x) {
  if (is.matrix(x)) return(matrix(as.numeric(x), nrow = nrow(x)))
  if (is.list(x)) return(lapply(x, strip_classes))
  if (is.numeric(x)) return(as.numeric(x))
  x
}
cases <- strip_classes(cases)

bundle <- list(
  meta = list(
    case = "v88_exploratory_items",
    description = "V88: exploratory MIRT with 3PL, 4PL and nominal items (unrotated fits, rotations)",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    TOL = 1e-8,
    rotations = rotations,
    converged = all(vapply(cases, function(x) x$meta$converged, logical(1)))
  ),
  cases = cases
)

path <- file.path(out_dir, "v88_exploratory_items.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
