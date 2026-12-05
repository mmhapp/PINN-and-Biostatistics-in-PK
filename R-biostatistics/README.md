# R-biostatistics

`analyze_pk.R` now performs **Bayesian inference** for paired PINN/NLS subject estimates. It models each positive parameter's log ratio, `log(PINN / NLS)`, across subjects with a normal likelihood and a conjugate Normal–Inverse-Gamma prior. Gibbs sampling draws the population log ratio and between-subject variability. The script uses base R only.

Run from this directory:

```bash
Rscript analyze_pk.R ../parameters.csv .
```

Or provide an input CSV and output folder:

```bash
Rscript analyze_pk.R /path/to/parameters.csv /path/to/output
```

The CSV needs paired `pinn` and `nls` rows per subject and the columns documented in `analyze_pk.R`.

Outputs:

- `pk_agreement_statistics.csv`: Bayesian posterior mean/median and 95% credible interval for the log ratio and PINN/NLS geometric mean ratio (GMR); posterior probability PINN is higher; posterior probability GMR lies within 0.80–1.25; and posterior between-subject SD. It also includes descriptive GMR, absolute RMSE, concordance correlation coefficient, and log-scale Bland–Altman limits of agreement.
- `pk_bland_altman_log_ratio.png`: observed subject-level Bland–Altman plots on the log ratio scale.

The prior is broad and specified in the script (`kappa0 = 0.01`, `a0 = 2`, `b0 = 0.5`); conclusions should be checked for sensitivity to these choices. The 0.80–1.25 interval is a descriptive practical-equivalence region, not a claim that regulatory bioequivalence criteria apply to these model-estimate comparisons. Subject estimates come from one dataset and do not provide independent validation.
