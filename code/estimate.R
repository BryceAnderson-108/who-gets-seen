# Population estimators used by code/estimate.py: independence floor, Chapman, dga, LCMCR and their mixture.
#   Rscript code/estimate.R estimate TABLE.csv OUTDIR [lcm 1|0] [prior default|flat|delta1]
#   Rscript code/estimate.R simulate SIM_TABLES.csv OUT.csv
library(dga); library(LCMCR); library(coda)
data(graphs3); data(graphs4); data(graphs5)
SEED <- 20261122

active_channels <- function(df, chans = c("V", "G", "C", "M")) {
  chans[sapply(chans, function(ch) any(df[[ch]] %in% 1 & df$count > 0))]
}

collapse <- function(df, chans) {
  key <- apply(df[, chans, drop = FALSE], 1, paste, collapse = "")
  agg <- aggregate(df$count, by = list(key = key), FUN = sum)
  out <- as.data.frame(do.call(rbind, lapply(strsplit(agg$key, ""), as.integer)))
  names(out) <- chans; out$count <- agg$x
  out[rowSums(out[chans]) > 0, , drop = FALSE]
}

to_array <- function(df, chans) {
  Y <- array(0, dim = rep(2, length(chans)))
  for (r in seq_len(nrow(df))) {
    idx <- matrix(as.integer(unlist(df[r, chans])) + 1, nrow = 1)
    Y[idx] <- Y[idx] + df$count[r]
  }
  Y
}

run_floor <- function(df, chans) {
  d <- df[rowSums(df[chans]) > 0, ]
  f <- glm(reformulate(chans, "count"), family = poisson, data = d)
  n <- sum(d$count); b0 <- unname(coef(f)[1]); se <- sqrt(vcov(f)[1, 1])
  c(est = n + exp(b0), lo = n + exp(b0 - 1.96 * se), hi = n + exp(b0 + 1.96 * se))
}

run_chapman <- function(df, a = "V", b = "G") {
  n1 <- sum(df$count[df[[a]] == 1]); n2 <- sum(df$count[df[[b]] == 1])
  m <- sum(df$count[df[[a]] == 1 & df[[b]] == 1])
  (n1 + 1) * (n2 + 1) / (m + 1) - 1
}

run_dga <- function(df, chans, ndraws = 4000, mult = 20, delta = NULL, flat_prior = FALSE) {
  J <- length(chans); Y <- to_array(df, chans); n <- sum(Y)
  if (is.null(delta)) delta <- 1 / 2^J
  graphs <- switch(as.character(J), "3" = graphs3, "4" = graphs4, "5" = graphs5)
  repeat {
    Nmiss <- 0:(mult * n)
    w <- if (flat_prior) bma.cr(Y, Nmiss, delta = delta, graphs = graphs, logprior = rep(0, length(Nmiss)))
         else bma.cr(Y, Nmiss, delta = delta, graphs = graphs)
    post <- colSums(w); post <- post / sum(post)
    if (tail(post, 1) < 1e-4 || mult >= 160) break   # widen the grid if mass piles at the top
    mult <- mult * 2
  }
  attr_unbounded <- tail(post, 1) >= 1e-4
  set.seed(SEED)
  draws <- n + sample(Nmiss, ndraws, replace = TRUE, prob = post)
  attr(draws, "unbounded") <- attr_unbounded
  draws
}

run_lcmcr <- function(df, chans, seed = SEED, samples = 4000, burnin = 10000, thinning = 20) {
  rows <- df[rep(seq_len(nrow(df)), df$count), chans, drop = FALSE]
  rows <- rows[rowSums(rows) > 0, , drop = FALSE]
  caps <- as.data.frame(lapply(rows, function(x) factor(x, levels = c(0, 1))))
  s <- lcmCR(captures = caps, tabular = FALSE, in_list_label = "1", not_in_list_label = "0",
             K = 10, a_alpha = 0.25, b_alpha = 0.25, seed = seed, verbose = FALSE)
  as.numeric(lcmCR_PostSampl(s, burnin = burnin, samples = samples, thinning = thinning, output = FALSE))
}

run_lcmcr_checked <- function(df, chans, samples = 4000) {
  go <- function(burnin, thinning) {
    d1 <- run_lcmcr(df, chans, seed = SEED, samples = samples / 2, burnin = burnin, thinning = thinning)
    d2 <- run_lcmcr(df, chans, seed = SEED + 1, samples = samples / 2, burnin = burnin, thinning = thinning)
    list(draws = c(d1, d2), rhat = gelman.diag(mcmc.list(mcmc(d1), mcmc(d2)))$psrf[1, 1])
  }
  r <- go(10000, 20)
  if (r$rhat >= 1.05) r <- go(40000, 50)
  r$converged <- r$rhat < 1.05
  r
}

summ <- function(draws) c(est = median(draws), lo = unname(quantile(draws, .025)),
                          hi = unname(quantile(draws, .975)))

intervals_overlap <- function(a, b) summ(a)[["lo"]] <= summ(b)[["hi"]] && summ(b)[["lo"]] <= summ(a)[["hi"]]

estimate_stratum <- function(df_raw) {
  chans <- active_channels(df_raw); df <- collapse(df_raw, chans)
  d_dga <- run_dga(df, chans); lcm <- run_lcmcr_checked(df, chans)
  mix <- if (lcm$converged) c(d_dga, lcm$draws) else d_dga
  list(chans = chans, n = sum(df$count), floor = run_floor(df, chans),
       dga = d_dga, lcm = lcm$draws, lcm_rhat = lcm$rhat, lcm_converged = lcm$converged,
       mix = mix, flag_disagree = !intervals_overlap(d_dga, lcm$draws),
       dga_unbounded = attr(d_dga, "unbounded"))
}

args <- commandArgs(trailingOnly = TRUE)

if (args[1] == "estimate") {
tab <- read.csv(args[2]); out <- args[3]
do_lcm <- if (length(args) > 3) args[4] == "1" else TRUE
prior <- if (length(args) > 4) args[5] else "default"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
rows <- list()
for (s in unique(tab$stratum)) {
  df <- tab[tab$stratum == s, c("V", "G", "C", "M", "count")]
  chans <- active_channels(df)
  if (length(chans) < 3) { cat(s, ": fewer than 3 channels in this version, skipped\n"); next }
  d <- collapse(df, chans); n <- sum(d$count)
  fl <- run_floor(d, chans); ch <- run_chapman(d, chans[1], chans[2])
  dg <- switch(prior, flat = run_dga(d, chans, flat_prior = TRUE), delta1 = run_dga(d, chans, delta = 1), run_dga(d, chans))
  write.csv(data.frame(N = dg), file.path(out, paste0(s, "_dga.csv")), row.names = FALSE)
  r <- list(stratum = s, channels = paste(chans, collapse = ";"), n_mse = n, chapman = ch,
            floor_est = fl[["est"]], floor_lo = fl[["lo"]], floor_hi = fl[["hi"]],
            dga_med = median(dg), dga_lo = quantile(dg, .025)[[1]], dga_hi = quantile(dg, .975)[[1]],
            dga_unbounded = attr(dg, "unbounded"))
  if (do_lcm) {
    lc <- run_lcmcr_checked(d, chans)
    mix <- if (lc$converged) c(dg, lc$draws) else dg
    write.csv(data.frame(N = lc$draws), file.path(out, paste0(s, "_lcm.csv")), row.names = FALSE)
    write.csv(data.frame(N = mix), file.path(out, paste0(s, "_mix.csv")), row.names = FALSE)
    r <- c(r, list(lcm_med = median(lc$draws), lcm_lo = quantile(lc$draws, .025)[[1]], lcm_hi = quantile(lc$draws, .975)[[1]],
                   lcm_rhat = lc$rhat, lcm_converged = lc$converged,
                   mix_med = median(mix), mix_lo = quantile(mix, .025)[[1]], mix_hi = quantile(mix, .975)[[1]],
                   flag_disagree = !intervals_overlap(dg, lc$draws)))
  }
  rows[[s]] <- as.data.frame(r)
  cat(sprintf("%s [%s] n=%d floor %.0f dga %.0f [%.0f, %.0f]%s\n", s, r$channels, n, r$floor_est, r$dga_med, r$dga_lo, r$dga_hi,
              if (do_lcm) sprintf(" lcm %.0f [%.0f, %.0f] rhat %.2f mix %.0f", r$lcm_med, r$lcm_lo, r$lcm_hi, r$lcm_rhat, r$mix_med) else ""))
}
summ_df <- do.call(rbind, lapply(rows, function(x) { x[setdiff(names(rows[[which.max(sapply(rows, length))]]), names(x))] <- NA; x }))
write.csv(summ_df, file.path(out, "summary.csv"), row.names = FALSE)
}

if (args[1] == "simulate") {
sim <- read.csv(args[2], na.strings = "NA")
for (ch in c("V", "G", "C", "M")) sim[[ch]][is.na(sim[[ch]])] <- 0
keys <- unique(sim[, c("stratum", "generator", "rep")])
rows <- vector("list", nrow(keys))
for (i in seq_len(nrow(keys))) {
  k <- keys[i, ]
  d <- sim[sim$stratum == k$stratum & sim$generator == k$generator & sim$rep == k$rep, ]
  truth <- d$truth_N[1]
  r <- tryCatch(estimate_stratum(d), error = function(e) NULL)
  if (is.null(r)) { cat("table", i, "failed; counted as non-covering\n")
    rows[[i]] <- data.frame(stratum = k$stratum, generator = k$generator, rep = k$rep, truth = truth,
      estimator = c("floor", "dga", "lcmcr", "mixture"), est = NA, cover = FALSE); next }
  one <- function(est, lo, hi) c(est = est, cover = lo <= truth && truth <= hi)
  f <- r$floor; g <- summ(r$dga); l <- summ(r$lcm); m <- summ(r$mix)
  rows[[i]] <- data.frame(stratum = k$stratum, generator = k$generator, rep = k$rep, truth = truth,
    estimator = c("floor", "dga", "lcmcr", "mixture"),
    est = c(f[["est"]], g[["est"]], l[["est"]], m[["est"]]),
    cover = c(f[["lo"]] <= truth & truth <= f[["hi"]], g[["lo"]] <= truth & truth <= g[["hi"]],
              l[["lo"]] <= truth & truth <= l[["hi"]], m[["lo"]] <= truth & truth <= m[["hi"]]))
  if (i %% 10 == 0) cat(i, "of", nrow(keys), "\n")
}
res <- do.call(rbind, rows)
score <- do.call(rbind, lapply(split(res, list(res$stratum, res$generator, res$estimator), drop = TRUE),
  function(x) data.frame(stratum = x$stratum[1], generator = x$generator[1], estimator = x$estimator[1],
    bias_pct = round(100 * mean((x$est - x$truth) / x$truth, na.rm = TRUE), 1), n_failed = sum(is.na(x$est)),
    rmse_pct = round(100 * sqrt(mean(((x$est - x$truth) / x$truth)^2, na.rm = TRUE)), 1),
    coverage_pct = round(100 * mean(x$cover)), n_reps = nrow(x))))
write.csv(score, args[3], row.names = FALSE)
print(score)
}
