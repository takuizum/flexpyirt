# Wall time of mirt's MH-RM on the data of benchmarks/mhrm.py. Run from the repository root:
#
#   uv run python benchmarks/mhrm.py data
#   Rscript benchmarks/mhrm_mirt.R [--cases <name>...] [--seeds <int>...]
#
# mirt's defaults (BURNIN 150, SEMCYCLES 100, NCYCLES 2000, TOL 1e-3, MHDRAWS 5), SE = FALSE.
# The seed goes through technical = list(set.seed = ): mirt reseeds MH-RM itself. Writes
# benchmarks/data/mhrm/mirt_<case>.json with the wall time of each fit and mirt's own split of it
# (extract.mirt(m, "time"): Data, MH_draws, Mstep, Post; Post is the Monte Carlo log-likelihood).
suppressMessages({
  library(mirt)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
option <- function(flag, default) {
  at <- match(flag, args)
  if (is.na(at)) return(default)
  rest <- args[seq_len(length(args) - at) + at]
  stop_at <- which(startsWith(rest, "--"))
  if (length(stop_at)) rest <- rest[seq_len(stop_at[1] - 1)]
  rest
}

data_dir <- file.path("benchmarks", "data", "mhrm")
manifest <- fromJSON(file.path(data_dir, "manifest.json"))
cases <- option("--cases", manifest$name)
seeds <- as.integer(option("--seeds", c("1", "2", "3")))
sha <- utils::packageDescription("mirt")$RemoteSha

for (case in cases) {
  spec <- manifest[manifest$name == case, ]
  dat <- read.csv(file.path(data_dir, paste0(case, ".csv")))
  d <- spec$n_factors
  per <- spec$n_items / d
  itemtype <- if (spec$n_categories == 2) "2PL" else "graded"
  if (spec$kind == "exploratory") {
    model <- d
  } else {
    first <- (seq_len(d) - 1) * per + 1
    lines <- sprintf("F%d = %d-%d", seq_len(d), first, first + per - 1)
    cov <- paste0("COV = ", paste0("F", seq_len(d), collapse = "*"))
    model <- mirt.model(paste(c(lines, cov), collapse = "\n"))
  }
  fits <- list()
  for (s in seeds) {
    t0 <- proc.time()[3]
    m <- mirt(dat, model, itemtype = itemtype, method = "MHRM", SE = FALSE, verbose = FALSE,
              technical = list(set.seed = s))
    total <- unname(proc.time()[3] - t0)
    tm <- extract.mirt(m, "time")
    fits[[length(fits) + 1]] <- list(
      seed = s, total_s = total, data_s = unname(tm["Data"]),
      mh_draws_s = unname(tm["MH_draws"]), mstep_s = unname(tm["Mstep"]),
      post_s = unname(tm["Post"]), iterations = extract.mirt(m, "iterations"),
      converged = isTRUE(extract.mirt(m, "converged")), loglik = extract.mirt(m, "logLik")
    )
    cat(case, toJSON(fits[[length(fits)]], auto_unbox = TRUE, digits = 5), "\n")
  }
  load <- as.numeric(strsplit(sub(".*load averages?: *", "", system("uptime", intern = TRUE)),
                              "[, ]+")[[1]][1])
  out <- list(
    mirt_version = as.character(utils::packageVersion("mirt")),
    mirt_sha = if (is.null(sha)) NA else sha,
    r_version = R.version.string, load_average = load, fits = fits
  )
  write_json(out, file.path(data_dir, paste0("mirt_", case, ".json")),
             auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
}
