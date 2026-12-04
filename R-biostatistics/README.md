# R-biostatistics

`analyze_pk.R` performs paired agreement and difference analyses for PINN and NLS subject estimates. It uses base R only and reads the project `parameters.csv` by default.

Run from this directory:

```bash
Rscript analyze_pk.R ../parameters.csv .
```

Or provide any compatible results CSV and an output directory:

```bash
Rscript analyze_pk.R /path/to/parameters.csv /path/to/output
```

Outputs:

- `pk_agreement_statistics.csv`: per-parameter sample count, geometric means and PINN/NLS geometric mean ratio with subject bootstrap 95% confidence interval, absolute RMSE, concordance correlation coefficient, log-scale Bland–Altman ratio limits, and paired log-scale t-test and Wilcoxon p-values.
- `pk_bland_altman_log_ratio.png`: Bland–Altman plots on log ratio scale, including mean bias and 95% limits of agreement.

The paired tests assess mean proportional difference across subjects; CCC and Bland–Altman limits assess agreement. Estimates from one dataset are not independent validation, and p-values do not establish clinical interchangeability. Synthetic truth-based bias/RMSE evaluation requires a CSV that includes the known truth values and should be analyzed separately.
