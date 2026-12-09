# V75 / V76b reference values (VALIDATION.md V75, V76: exploratory MIRT, DESIGN.md §41) from R mirt.
# Run from the repository root:  Rscript validation/r/v75_exploratory_reference.R
# Writes tests/reference/v75_exploratory.json. CI does not run R; the JSON is committed.
#
# Each case is an exploratory fit `mirt(data, D, itemtype = )` on a product grid matching
# flexpyirt's (quadpts per dimension, theta_lim inside technical), SE.type = "Oakes",
# TOL = 1e-8 (1e-6 for the four-factor case on 11^4 nodes, which is slow, as V60),
# accelerate = "squarem" (exploratory EM is slow along the nearly flat rotation directions: the
# three-factor case takes 2,345 SQUAREM cycles, 7 minutes, to reach TOL = 1e-8). mirt's exploratory identification fixes a_{J,m} = 0 for m >= 2, a_{J-1,m} = 0 for
# m >= 3, ... with N(0, I) latent (the default anchors of flexpyirt's with_exploratory_factors()).
#
# For V76b each case also stores mirt's rotated output for several rotations:
#   summary(m, rotate = r)  -> standardized rotated loadings, Phi (fcor), h2
#   coef(m, rotate = r)     -> rotated slopes (IRT metric)
#   fscores(m, rotate = r, method = "EAP", full.scores = FALSE)  -> rotated EAPs per pattern
# mirt rotates the standardized loadings lambda = (a / 1.702) / sqrt(1 + ||a / 1.702||^2) with
# GPArotation at its defaults (normalize = FALSE, eps = 1e-5) and reflects each column so that its
# largest absolute loading is positive.
source(file.path("validation", "r", "setup.R"))  # mirt from GitHub; mirt_version / mirt_sha
suppressMessages({
  library(mirt)
  library(jsonlite)
  library(GPArotation)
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

param_names <- function(cf_item, n_factors) {
  nm <- colnames(cf_item)
  slopes <- paste0("a", seq_len(n_factors))
  c(slopes, setdiff(nm[grepl("^d[0-9]*$", nm)], slopes))
}

extract_items <- function(m, items, n_factors, se) {
  cf <- coef(m, printSE = se)
  params <- lapply(items, function(i) {
    x <- cf[[i]]
    keep <- param_names(x, n_factors)
    out <- as.list(x["par", keep])
    if (se) {
      s <- x["SE", keep]
      names(s) <- paste0(keep, "_se")
      out <- c(out, as.list(s))
    }
    out
  })
  names(params) <- items
  params
}

rotations <- c("oblimin", "quartimin", "geominQ", "geominT", "varimax", "quartimax", "promax")

rotated_output <- function(m, items, n_factors, patterns) {
  res <- list()
  for (r in rotations) {
    s <- summary(m, rotate = r, verbose = FALSE)
    cf <- coef(m, rotate = r, verbose = FALSE)
    slopes <- t(sapply(items, function(i) cf[[i]][1L, paste0("a", seq_len(n_factors))]))
    sc <- fscores(m, rotate = r, method = "EAP", response.pattern = patterns, verbose = FALSE)
    res[[r]] <- list(
      loadings = unname(as.matrix(s$rotF)),
      phi = unname(as.matrix(s$fcor)),
      h2 = unname(as.numeric(s$h2)),
      slopes = unname(slopes),
      eap = unname(as.matrix(sc[, paste0("F", seq_len(n_factors)), drop = FALSE]))
    )
  }
  none <- summary(m, rotate = "none", verbose = FALSE)
  # fscores(rotate = "none", response.pattern = ) failed up to mirt 1.48.6 ("attempt to select
  # less than one element in get1index"; fixed in philchalmers/mirt ced91ea); the unique-pattern
  # table of full.scores = FALSE works on both.
  tab <- fscores(m, rotate = "none", method = "EAP", full.scores = FALSE, verbose = FALSE)
  tab_key <- apply(tab[, items, drop = FALSE], 1, paste, collapse = ",")
  sc0 <- tab[match(apply(patterns, 1, paste, collapse = ","), tab_key), , drop = FALSE]
  stopifnot(!anyNA(sc0[, "F1"]))
  res[["none"]] <- list(
    loadings = unname(as.matrix(none$rotF)),
    h2 = unname(as.numeric(none$h2)),
    eap = unname(as.matrix(sc0[, paste0("F", seq_len(n_factors)), drop = FALSE]))
  )
  res
}

run_case <- function(case, description, dat, n_factors, itemtype, quadpts, theta_lim,
                     rotate = TRUE, n_eap = 40L, tol = 1e-8) {
  items <- colnames(dat)
  t0 <- proc.time()[3L]
  m <- mirt(
    dat, n_factors,
    itemtype = itemtype,
    quadpts = quadpts,
    SE = TRUE,
    SE.type = "Oakes",
    TOL = tol,
    accelerate = "squarem",
    technical = list(theta_lim = theta_lim, NCYCLES = 20000L, MAXQUAD = 30000L),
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
      seconds = seconds
    ),
    items = items,
    fixed_zero = list(item = as.character(fixed_zero$item), param = fixed_zero$name),
    patterns = packed$patterns,
    counts = packed$counts,
    loglik = extract.mirt(m, "logLik"),
    params = extract_items(m, items, n_factors, se = TRUE),
    eap_patterns = unname(eap_patterns),
    rotated = if (rotate) rotated_output(m, items, n_factors, eap_patterns) else NULL
  )
}

cases <- list()

# ---- V75a: 2PL, two factors ------------------------------------------------------------------
set.seed(20261201)
J <- 10L
a <- matrix(0, J, 2)
a[1:6, 1] <- runif(6, 1.0, 2.0)
a[5:10, 2] <- runif(6, 1.0, 2.0)
a[, 1] <- a[, 1] + 0.2
d <- matrix(seq(-1.0, 1.0, length.out = J))
dat <- as.data.frame(simdata(a, d, 2000L, itemtype = "2PL"))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$`2pl_2d` <- run_case("2pl_2d", "V75a: exploratory 2PL, two factors, J = 10, N = 2000",
                           dat, 2L, "2PL", 31L, c(-6, 6))

# ---- V75b: 2PL, three factors ----------------------------------------------------------------
set.seed(20261202)
J <- 12L
a <- matrix(0, J, 3)
a[1:4, 1] <- runif(4, 1.2, 2.2)
a[5:8, 2] <- runif(4, 1.2, 2.2)
a[9:12, 3] <- runif(4, 1.2, 2.2)
a[c(4, 8, 12), ] <- a[c(4, 8, 12), ] + 0.5
d <- matrix(seq(-1.2, 1.2, length.out = J))
dat <- as.data.frame(simdata(a, d, 2500L, itemtype = "2PL"))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$`2pl_3d` <- run_case("2pl_3d", "V75b: exploratory 2PL, three factors, J = 12, N = 2500",
                           dat, 3L, "2PL", 15L, c(-6, 6))

# ---- V75c: GRM (4 categories), two factors -----------------------------------------------------
set.seed(20261203)
J <- 8L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 1.0, 2.0)
a[4:8, 2] <- runif(5, 1.0, 2.0)
d <- t(sapply(seq_len(J), function(j) sort(rnorm(3, 0, 1), decreasing = TRUE)))
dat <- as.data.frame(simdata(a, d, 1500L, itemtype = "graded"))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$grm_2d <- run_case("grm_2d", "V75c: exploratory GRM (K = 4), two factors, J = 8, N = 1500",
                         dat, 2L, "graded", 31L, c(-6, 6))

# ---- V75d: GPCM (3 categories), two factors ----------------------------------------------------
set.seed(20261204)
J <- 8L
a <- matrix(0, J, 2)
a[1:5, 1] <- runif(5, 0.8, 1.6)
a[4:8, 2] <- runif(5, 0.8, 1.6)
d <- cbind(0, t(sapply(seq_len(J), function(j) cumsum(rnorm(2, 0, 0.8)))))
dat <- as.data.frame(simdata(a, d, 1500L, itemtype = "gpcm"))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$gpcm_2d <- run_case("gpcm_2d", "V75d: exploratory GPCM (K = 3), two factors, J = 8, N = 1500",
                          dat, 2L, "gpcm", 31L, c(-6, 6))

# ---- V70e: 2PL, four factors on a fine grid (flexpyirt: Quadrature.qmc) ----------------------
set.seed(20261205)
J <- 16L
a <- matrix(0, J, 4)
for (k in 1:4) a[(4L * (k - 1L) + 1L):(4L * k), k] <- runif(4, 1.2, 2.2)
a[, 1] <- a[, 1] + 0.3
d <- matrix(seq(-1.0, 1.0, length.out = J))
dat <- as.data.frame(simdata(a, d, 2000L, itemtype = "2PL"))
colnames(dat) <- sprintf("i%02d", seq_len(J))
cases$`2pl_4d` <- run_case("2pl_4d", "V70e: exploratory 2PL, four factors, J = 16, N = 2000",
                           dat, 4L, "2PL", 11L, c(-5, 5), rotate = FALSE, tol = 1e-6)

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
    case = "v75_exploratory",
    description = "V75 / V76b: exploratory MIRT (unrotated fits and mirt's rotations)",
    r_version = R.version.string,
    mirt_version = mirt_version_string(), mirt_sha = mirt_commit_sha(),
    gparotation_version = as.character(packageVersion("GPArotation")),
    TOL = 1e-8,
    rotations = rotations,
    converged = all(vapply(cases, function(x) x$meta$converged, logical(1)))
  ),
  cases = cases
)

path <- file.path(out_dir, "v75_exploratory.json")
write_json(bundle, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
