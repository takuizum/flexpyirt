# TAM and ltm on the benchmark CSVs (benchmarks/data.py). Usage, from the repository root:
#   Rscript benchmarks/libraries/run_r.R benchmarks/data benchmarks/data/libraries_r.json 3
# 61 equally spaced nodes on [-6, 6] and TOL 1e-4 where the package allows it (TAM). ltm only takes
# Gauss-Hermite points (GHk = 61) and is otherwise run with its defaults: raising iter.em makes it
# more than 10 times slower without changing the solution.
suppressMessages({library(TAM); library(ltm); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]; out <- args[2]; reps <- as.integer(args[3])
man <- fromJSON(file.path(data_dir, "manifest.json"), simplifyDataFrame = FALSE)$cases
nodes <- seq(-6, 6, length.out = 61)
ctl <- list(nodes = nodes, conv = 1e-4, convD = 1e-4, maxiter = 2000, progress = FALSE)

timed <- function(expr_fn) {
  gc(); t <- system.time(m <- expr_fn())
  list(m = m, wall = unname(t[["elapsed"]]), cpu = unname(t[["user.self"]] + t[["sys.self"]]))
}

fit_tam <- function(ci, dat, grp) {
  I <- ncol(dat)
  if (ci$model == "2pl") return(tam.mml.2pl(dat, irtmodel = "2PL", control = ctl, verbose = FALSE))
  if (ci$model == "3pl") return(tam.mml.3pl(dat, gammaslope.des = "2PL", est.guess = 1:I,
                                            guess = rep(0.15, I), control = ctl, verbose = FALSE))
  if (ci$model == "twogroup_2pl") {
    # anchors shared; non-anchor items split into group-specific virtual items
    anc <- unlist(ci$anchors); non <- setdiff(colnames(dat), anc)
    g1 <- grp == levels(grp)[1]
    a <- dat[, non]; b <- dat[, non]
    a[!g1, ] <- NA; b[g1, ] <- NA
    colnames(a) <- paste0(non, "_ref"); colnames(b) <- paste0(non, "_foc")
    wide <- cbind(dat[, anc], a, b)
    return(tam.mml.2pl(wide, irtmodel = "2PL", group = as.integer(grp), control = ctl, verbose = FALSE))
  }
  NULL  # TAM has no graded response model
}
fit_ltm <- function(ci, dat) {
  c1 <- list(GHk = 61)  # ltm defaults (iter.em = 40, then quasi-Newton)
  if (ci$model == "2pl") return(ltm(dat ~ z1, control = c1))
  if (ci$model == "grm") return(grm(dat + 1L, control = list(GHk = 61, iter.qN = 2000)))
  if (ci$model == "3pl") return(tpm(dat, control = list(GHk = 61, iter.qN = 2000)))
  NULL  # ltm has no multiple-group model
}

runs <- list()
for (ci in man) {
  raw <- read.csv(file.path(data_dir, ci$csv))
  if (ci$n_groups > 1) { grp <- factor(raw$group, levels = unlist(ci$groups)); dat <- raw[, -1] } else { grp <- NULL; dat <- raw }
  for (lib in c("TAM", "ltm")) {
    fn <- if (lib == "TAM") function() fit_tam(ci, dat, grp) else function() fit_ltm(ci, dat)
    first <- tryCatch(timed(fn), error = function(e) list(err = conditionMessage(e)))
    if (!is.null(first$err)) { runs[[length(runs) + 1]] <- list(case = ci$name, lib = lib, error = first$err); next }
    if (is.null(first$m)) next
    res <- list(first); for (r in seq_len(reps - 1)) res[[r + 1]] <- timed(fn)
    m <- first$m
    ll <- if (lib == "TAM") -m$ic$deviance / 2 else as.numeric(logLik(m)); conv <- if (lib == "TAM") m$iter < 2000 else (m$conv == 0)
    iters <- if (lib == "TAM") m$iter else NA
    runs[[length(runs) + 1]] <- list(case = ci$name, lib = lib,
      wall_s = median(sapply(res, `[[`, "wall")), cpu_s = median(sapply(res, `[[`, "cpu")),
      loglik = ll, iterations = iters, converged = conv)
    cat(ci$name, lib, runs[[length(runs)]]$wall_s, ll, "\n")
  }
}
write_json(list(meta = list(R = R.version.string, TAM = as.character(packageVersion("TAM")),
  ltm = as.character(packageVersion("ltm"))), runs = runs), out, auto_unbox = TRUE, digits = NA, pretty = TRUE)
