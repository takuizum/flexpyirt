# V82 reference values (VALIDATION.md V82, DESIGN.md §40.6): item and test information with
# residual-dependence testlet copulas, at given parameters. Run from the repository root:
#   Rscript validation/r/v82_copula_information_reference.R
# Writes tests/reference/v82_copula_information.json. CI does not run R; the JSON file is committed.
#
# Seven items in the slope-intercept parameterization of mirt (2PL: P(X = 1) = plogis(a theta + d);
# graded: P(X >= k) = plogis(a theta + d_k)): testlet A = q1 (2PL), q2 (2PL), q3 (graded, K = 3);
# q4 (2PL) on its own; testlet B = q5 (graded, K = 4), q6 (2PL); q7 (graded, K = 3) on its own.
#
# - Item information: mirt's iteminfo() at the given parameters. The copula leaves the margins
#   unchanged, so this is the information of an item's response taken alone.
# - Testlet information I_c(theta) = sum_y pi_y (d log pi_y / d theta)^2, written here
#   independently of flexpyirt: the copula C(F_1(y_1), ..., F_m(y_m)) on the grid of cumulative
#   probabilities from mirt's probtrace(), first differences along every axis, and the derivative
#   by central differences with one Richardson step (h = 1e-5: truncation O(h^4), rounding about
#   1e-11; a larger h lets the stencil straddle a kink of min / max of the boundary mixture).
# - Test information: the items outside testlets plus the testlets.
# Copulas (DESIGN.md §40.2): Frank, Cook-Johnson (Clayton), boundary mixture, Gumbel-Hougaard,
# coded from their defining formulas.
source(file.path("validation", "r", "setup.R"))
suppressMessages({
  library(mirt)
  library(jsonlite)
})

out_dir <- file.path("tests", "reference")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

items <- list(
  q1 = list(type = "2PL", a = 1.2, d = 0.3),
  q2 = list(type = "2PL", a = 0.8, d = -0.5),
  q3 = list(type = "graded", a = 1.5, d = c(1.0, -0.8)),
  q4 = list(type = "2PL", a = 1.0, d = 0.2),
  q5 = list(type = "graded", a = 0.9, d = c(1.5, 0.2, -1.1)),
  q6 = list(type = "2PL", a = 1.4, d = -0.3),
  q7 = list(type = "graded", a = 1.1, d = c(0.6, -0.9))
)
testlets <- list(A = c("q1", "q2", "q3"), B = c("q5", "q6"))
deltas <- list(
  frank = c(A = 2.5, B = 4.0),
  cook_johnson = c(A = 1.2, B = 0.6),
  boundary_mixture = c(A = 0.4, B = 0.25),
  gumbel_hougaard = c(A = 1.6, B = 1.3)
)
# Shifted by 0.1: on seq(-3, 3, 0.5) two cumulative probabilities are equal (q1 and q2 at -2, q5
# and q6 at 1), where min / max of the boundary mixture have a kink and its information is not
# defined (the one-sided derivatives differ).
theta <- seq(-3, 3, length.out = 13) + 0.1

copula_cdf <- function(family, u, delta) {
  # u: (n, m) matrix of arguments in (0, 1]
  m <- ncol(u)
  switch(family,
    frank = -log1p(apply(expm1(-delta * u), 1, prod) / expm1(-delta)^(m - 1)) / delta,
    cook_johnson = (rowSums(u^(-delta)) - m + 1)^(-1 / delta),
    boundary_mixture = (1 - delta) * apply(u, 1, prod) + delta * apply(u, 1, min),
    gumbel_hougaard = exp(-rowSums((-log(u))^delta)^(1 / delta))
  )
}

# A mirt model with every parameter fixed at the values above.
n_categories <- sapply(items, function(it) if (it$type == "2PL") 2L else length(it$d) + 1L)
dummy <- sapply(n_categories, function(k) rep(0:(k - 1), length.out = 12))
colnames(dummy) <- names(items)
sv <- mirt(dummy, 1, itemtype = sapply(items, `[[`, "type"), pars = "values")
for (name in names(items)) {
  it <- items[[name]]
  rows <- sv$item == name
  sv$value[rows & sv$name == "a1"] <- it$a
  if (it$type == "2PL") {
    sv$value[rows & sv$name == "d"] <- it$d
  } else {
    for (k in seq_along(it$d)) sv$value[rows & sv$name == paste0("d", k)] <- it$d[k]
  }
}
sv$est <- FALSE
mod <- mirt(dummy, 1, itemtype = sapply(items, `[[`, "type"), pars = sv, TOL = NaN, verbose = FALSE)

Theta <- matrix(theta)
item_information <- sapply(names(items), function(name) {
  iteminfo(extract.item(mod, which(names(items) == name)), Theta)
})

cell_table <- function(family, members, delta, th) {
  # (length(th), prod K) cell probabilities by inclusion-exclusion,
  #   pi(y) = sum_{s in {0,1}^m} (-1)^|s| C(F_1(y_1 - s_1), ..., F_m(y_m - s_m)),
  # with F_j(-1) = 0 (a term with a zero argument is 0). Cells in row-major order (the first
  # item is the major axis, the last varies fastest).
  cum <- lapply(members, function(name) {
    p <- probtrace(extract.item(mod, which(names(items) == name)), matrix(th))
    out <- t(apply(p, 1, cumsum))
    out[, ncol(out)] <- 1
    cbind(0, out) # column k + 1 is F(k - 1): column 1 is F(-1) = 0
  })
  ks <- sapply(cum, ncol) - 1L
  m <- length(ks)
  grid <- as.matrix(expand.grid(rev(lapply(ks, function(k) 0:(k - 1)))))[, rev(seq_len(m)),
                                                                          drop = FALSE]
  signs <- as.matrix(expand.grid(rep(list(0:1), m)))
  out <- matrix(0, length(th), nrow(grid))
  for (r in seq_len(nrow(signs))) {
    s <- signs[r, ]
    for (cell in seq_len(nrow(grid))) {
      index <- grid[cell, ] - s # category y_j - s_j; F at column index + 2
      if (any(index < 0)) next
      u <- sapply(seq_len(m), function(j) cum[[j]][, index[j] + 2])
      u <- matrix(u, nrow = length(th))
      out[, cell] <- out[, cell] + (-1)^sum(s) * copula_cdf(family, u, delta)
    }
  }
  out
}

testlet_information <- function(family, members, delta) {
  h <- 1e-5
  logpi <- function(th) log(cell_table(family, members, delta, th))
  central <- function(step) (logpi(theta + step) - logpi(theta - step)) / (2 * step)
  slope <- (4 * central(h / 2) - central(h)) / 3
  rowSums(cell_table(family, members, delta, theta) * slope^2)
}

cases <- list()
outside <- setdiff(names(items), unlist(testlets))
for (family in names(deltas)) {
  testlet_info <- sapply(names(testlets), function(name) {
    testlet_information(family, testlets[[name]], deltas[[family]][[name]])
  })
  tables <- lapply(names(testlets), function(name) {
    cell_table(family, testlets[[name]], deltas[[family]][[name]], theta)
  })
  names(tables) <- names(testlets)
  cases[[family]] <- list(
    delta = as.list(deltas[[family]]),
    testlet_information = as.list(as.data.frame(testlet_info)),
    test_information = rowSums(item_information[, outside, drop = FALSE]) + rowSums(testlet_info),
    cell_tables = tables
  )
}

res <- list(
  meta = list(case = "v82_copula_information",
              description = paste("V82: item and test information with testlet copulas;",
                                  "mirt iteminfo() and an independent R computation"),
              r_version = R.version.string, mirt_version = mirt_version_string(),
              mirt_sha = mirt_commit_sha(), converged = TRUE, richardson_h = 1e-5),
  theta = theta,
  items = items,
  testlets = testlets,
  item_information = as.list(as.data.frame(item_information)),
  cases = cases
)
path <- file.path(out_dir, "v82_copula_information.json")
write_json(res, path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("wrote", path, "\n")
