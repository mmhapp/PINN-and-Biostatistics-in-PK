#!/usr/bin/env Rscript
# Paired statistical comparison of PINN and NLS subject estimates.
# Uses only R's base and recommended stats/graphics packages.

args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[[1]] else file.path("..", "parameters.csv")
out_dir <- if (length(args) >= 2) args[[2]] else "."
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(input)) stop("Input CSV not found: ", input)
raw <- read.csv(input, stringsAsFactors = FALSE, check.names = FALSE)
needed <- c("subject", "method", "ka", "ke", "V", "t_half_h", "CL_L_per_h", "tmax_h", "AUC_inf", "rmse")
missing <- setdiff(needed, names(raw))
if (length(missing)) stop("Missing required columns: ", paste(missing, collapse = ", "))
raw$method <- tolower(raw$method)
raw <- raw[raw$method %in% c("pinn", "nls"), ]
if (anyDuplicated(raw[c("subject", "method")])) stop("Duplicate subject/method rows found.")

parameters <- c("ka", "ke", "V", "t_half_h", "CL_L_per_h", "tmax_h", "AUC_inf")
set.seed(2026)
# Bayesian normal model for paired log ratios d = log(PINN / NLS):
# d_i | mu, sigma^2 ~ Normal(mu, sigma^2)
# mu | sigma^2 ~ Normal(0, sigma^2 / kappa0), sigma^2 ~ Inv-Gamma(a0, b0).
# Gibbs sampling uses conjugate full conditionals. Prior is deliberately broad;
# inspect prior sensitivity before interpreting results as clinical evidence.
n_iter <- 30000L
n_warmup <- 5000L
kappa0 <- 0.01
a0 <- 2
b0 <- 0.5
bayes_log_ratio <- function(x) {
  n <- length(x)
  if (n < 2L) return(NULL)
  mu <- mean(x)
  sigma2 <- var(x)
  draws <- matrix(NA_real_, nrow = n_iter, ncol = 2L,
                  dimnames = list(NULL, c("mu", "sigma2")))
  for (iteration in seq_len(n_iter)) {
    kappa_n <- kappa0 + n
    mu_n <- n * mean(x) / kappa_n
    mu <- rnorm(1L, mu_n, sqrt(sigma2 / kappa_n))
    shape <- a0 + (n + 1) / 2
    scale <- b0 + (sum((x - mu)^2) + kappa0 * mu^2) / 2
    sigma2 <- 1 / rgamma(1L, shape = shape, rate = scale)
    draws[iteration, ] <- c(mu, sigma2)
  }
  draws <- draws[seq.int(n_warmup + 1L, n_iter), , drop = FALSE]
  mu_draws <- draws[, "mu"]
  gmr_draws <- exp(mu_draws)
  data.frame(
    bayes_log_ratio_mean = mean(mu_draws),
    bayes_log_ratio_median = median(mu_draws),
    bayes_log_ratio_CrI95_low = unname(quantile(mu_draws, .025)),
    bayes_log_ratio_CrI95_high = unname(quantile(mu_draws, .975)),
    bayes_GMR_median = median(gmr_draws),
    bayes_GMR_CrI95_low = unname(quantile(gmr_draws, .025)),
    bayes_GMR_CrI95_high = unname(quantile(gmr_draws, .975)),
    posterior_probability_PINN_higher = mean(mu_draws > 0),
    posterior_probability_GMR_in_0.80_1.25 = mean(gmr_draws >= .80 & gmr_draws <= 1.25),
    posterior_sigma_median = median(sqrt(draws[, "sigma2"]))
  )
}
ccc <- function(x, y) {
  vx <- var(x); vy <- var(y)
  if (!is.finite(vx + vy) || vx + vy == 0) return(NA_real_)
  2 * cov(x, y) / (vx + vy + (mean(x) - mean(y))^2)
}

rows <- list()
plot_data <- list()
for (parameter in parameters) {
  pinn <- raw[raw$method == "pinn", c("subject", parameter)]
  nls <- raw[raw$method == "nls", c("subject", parameter)]
  names(pinn)[2] <- "pinn"
  names(nls)[2] <- "nls"
  wide <- merge(pinn, nls, by = "subject")
  wide <- wide[is.finite(wide$pinn) & is.finite(wide$nls) & wide$pinn > 0 & wide$nls > 0, ]
  if (!nrow(wide)) next

  # Agreement is assessed on log scale, suitable for positive PK parameters.
  log_ratio <- log(wide$pinn / wide$nls)
  mean_log_ratio <- mean(log_ratio)
  sd_log_ratio <- sd(log_ratio)
  log_lo <- mean_log_ratio - 1.96 * sd_log_ratio
  log_hi <- mean_log_ratio + 1.96 * sd_log_ratio
  posterior <- bayes_log_ratio(log_ratio)

  rows[[length(rows) + 1L]] <- data.frame(
    parameter = parameter, n_subjects = nrow(wide),
    PINN_geomean = exp(mean(log(wide$pinn))), NLS_geomean = exp(mean(log(wide$nls))),
    observed_GMR_PINN_to_NLS = exp(mean_log_ratio),
    mean_log_bias = mean_log_ratio, RMSE_absolute = sqrt(mean((wide$pinn - wide$nls)^2)),
    CCC_raw_scale = ccc(wide$pinn, wide$nls),
    Bland_Altman_ratio_lower = exp(log_lo), Bland_Altman_ratio_upper = exp(log_hi),
    posterior,
    stringsAsFactors = FALSE
  )
  plot_data[[parameter]] <- data.frame(parameter = parameter, log_mean = (log(wide$pinn) + log(wide$nls)) / 2, log_ratio = log_ratio)
}

if (!length(rows)) stop("No paired positive PINN/NLS estimates found.")
summary <- do.call(rbind, rows)
write.csv(summary, file.path(out_dir, "pk_agreement_statistics.csv"), row.names = FALSE)
plot_df <- do.call(rbind, plot_data)
png(file.path(out_dir, "pk_bland_altman_log_ratio.png"), width = 1400, height = 900, res = 140)
par(mfrow = c(2, 4), mar = c(4, 4, 3, 1))
for (parameter in unique(plot_df$parameter)) {
  d <- plot_df[plot_df$parameter == parameter, ]
  m <- mean(d$log_ratio); s <- sd(d$log_ratio)
  plot(d$log_mean, d$log_ratio, main = parameter, xlab = "Mean log(PINN, NLS)", ylab = "log(PINN / NLS)", pch = 19, col = "#286090")
  abline(h = m, col = "#c0392b", lwd = 2)
  if (is.finite(s)) abline(h = m + c(-1.96, 1.96) * s, col = "#c0392b", lty = 2)
  abline(h = 0, col = "grey50", lty = 3)
}
dev.off()
cat("Wrote", file.path(out_dir, "pk_agreement_statistics.csv"), "and", file.path(out_dir, "pk_bland_altman_log_ratio.png"), "\n")
