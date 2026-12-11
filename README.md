# PINN and Biostatistics in PK

This project applies Physics-Informed Neural Networks (PINN) to pharmacokinetics. PINNs embed the governing ordinary differential equations directly into the loss function, so the predictions remain physically consistent even with sparse or noisy data ([MathWorks](https://www.mathworks.com/discovery/physics-informed-neural-networks.html)).

<div align="left">
  <img src="results/theoph/fits.png" alt="PINN fits on Theoph" width="50%">
  <br>
  <sub>Figure 1: Concentration–time fits for all 12 Theoph subjects (data, PINN, NLS).</sub>
</div>

---

## Dataset

Real clinical data ([Theoph](https://github.com/vincentarelbundock/Rdatasets)) includes 12 subjects, single oral dose of theophylline, 11 plasma concentration measurements per subject over 25 h. File included as `data/Theoph.csv` – re-download with `python download_data.py`. Pre-processing: rows with $t=0$ are removed because the model assumes $C(0)=0$, while some subjects have a non-zero sample at time zero. `--data synthetic` generates simulated data with known ground-truth parameters.
 
| Column    | Explanation                                  |
|-----------|------------------------------------------|
| `Subject` | Subject ID (1–12)                        |
| `Wt`      | Body weight (kg)                         |
| `Dose`    | Dose (mg/kg); total dose $D = \texttt{Dose}\cdot\texttt{Wt}$ |
| `Time`    | Time since dose (h)                      |
| `conc`    | Plasma theophylline concentration (mg/L) |

## Model

A one-compartment model with first-order absorption and elimination as
 
$\frac{dA_g}{dt} = -k_a A_g, \quad A_g(0) = D$, and 
 
$\frac{dC}{dt} = \frac{k_a A_g}{V} - k_e C, \quad C(0) = 0$.

The system has a closed-form solution (used by the NLS baseline) as
 
$C(t) = \frac{D\,k_a}{V\,(k_a - k_e)}\left(e^{-k_e t} - e^{-k_a t}\right)$.

| Symbol | Meaning | Unit |
|--------|---------|------|
| $A_g(t)$ | Amount of drug in the gut | mg |
| $C(t)$ | Plasma concentration | mg/L |
| $k_a$ | Absorption rate constant | 1/h |
| $k_e$ | Elimination rate constant | 1/h |
| $V$ | Volume of distribution | L |
| $D$ | Dose | mg |
 
Inverse problem: a separate PINN is trained for each subject. It learns the state $C(t)$, the latent state $A_g(t)$, and the individual parameters $k_a$, $k_e$, $V$. Derived quantities are
 
$t_{1/2} = \frac{\ln 2}{k_e}, \quad
CL = k_e V, \quad
t_{\max} = \frac{\ln(k_a/k_e)}{k_a - k_e}, \quad
\mathrm{AUC}_\infty = \frac{D}{CL}$ (assuming full bioavailability, $F = 1$).
 
Training method is loss function as
 
$\mathcal{L} = w_{\text{data}}\,\mathrm{MSE}\!\left(\log C_{\text{pred}},\, \log C_{\text{obs}}\right) + w_{\text{phys}}(\text{ep})\left(\lVert r_{A_g}\rVert^2 + \lVert r_C\rVert^2\right)$.
 
The ODE residuals are evaluated at collocation points with `torch.autograd` as
 
$r_{A_g} = \frac{dA_g}{dt} + k_a A_g, \quad r_C = \frac{dC}{dt} - \frac{k_a A_g}{V} + k_e C$.
 
The data term is computed on the log scale, which corresponds to a log-normal error model and matches the noise structure of PK data as
 
$\log C_{\text{obs}}(t_j) = \log C(t_j) + \varepsilon_j, \quad \varepsilon_j \sim \mathcal{N}(0, \sigma^2)$.

Log-scaled input and collocation points: the network input is $\tau = \log(1+t)$, and collocation points are log-spaced, because absorption is fast relative to the 25 h window. Soft initial condition: with $s = 1 - e^{-t}$, the outputs are $a = 1 + s\,N_a, \quad c = s\,N_c,$ where $N_a$, $N_c$ are network outputs and $a$ is the normalised gut amount. This guarantees $A_g(0)=D$ and $C(0)=0$. The earlier form $s = t/t_{\text{end}}$ forced the network to produce very large values and the fit stalled. Data-driven initial guess (curve peeling): $k_e$ and $V$ come from a terminal log-linear regression. $k_a$ is started faster than $k_e$ to avoid the flip-flop solution ($k_a \leftrightarrow k_e$ swapped). Warm-up: only the data loss is used for the first 10 % of epochs. After that $w_{\text{phys}}$ ramps up linearly. Positivity: parameters are learned on the log scale, so $k_a, k_e, V > 0$: $k_a = e^{\theta_a}, \quad k_e = e^{\theta_e}, \quad V = e^{\theta_V}$.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
 
python pinn_pk.py                             # all 12 Theoph subjects (~5 min on CPU)
python pinn_pk.py --subject 3                 # single subject
python pinn_pk.py --data synthetic            # synthetic data
python pinn_pk.py --epochs 10000 --w-phys 30
```

| Output file | Content |
|------|---------|
| `fits.png` | All-subject fits (data, PINN, NLS; true curve for synthetic data) |
| `<subject>_training.png` | Loss and parameter trajectories |
| `parameters.csv` | Parameters and derived quantities, PINN vs NLS |
| `results.json` | Full results |

## Results
 
Theoph, default settings, seed 42. $R^2$ is computed at the observation points.
 
| Subj | Dose (mg) | PINN $k_a$ | PINN $k_e$ | PINN $V$ | $t_{1/2}$ (h) | $CL$ (L/h) | NLS $k_a$ | NLS $k_e$ | NLS $V$ | $R^2$ |
|------|-----------|------------|------------|----------|---------------|------------|-----------|-----------|---------|-------|
| 1    | 320 | 1.31 | 0.070 | 26.9 | 9.9  | 1.89 | 1.49 | 0.052 | 29.5 | 0.927 |
| 2    | 319 | 1.08 | 0.136 | 27.4 | 5.1  | 3.74 | 1.27 | 0.105 | 31.0 | 0.797 |
| 3    | 319 | 2.16 | 0.090 | 32.7 | 7.7  | 2.94 | 2.20 | 0.092 | 32.4 | 0.989 |
| 4    | 320 | 0.72 | 0.121 | 26.3 | 5.7  | 3.18 | 0.83 | 0.096 | 29.3 | 0.876 |
| 5    | 320 | 0.82 | 0.128 | 22.4 | 5.4  | 2.87 | 1.02 | 0.089 | 26.6 | 0.799 |
| 6    | 320 | 0.72 | 0.140 | 34.2 | 5.0  | 4.79 | 0.92 | 0.094 | 41.8 | 0.913 |
| 7    | 320 | 0.34 | 0.182 | 21.6 | 3.8  | 3.93 | 0.54 | 0.098 | 32.9 | 0.967 |
| 8    | 319 | 1.27 | 0.099 | 34.6 | 7.0  | 3.44 | 1.44 | 0.083 | 37.6 | 0.911 |
| 9    | 268 | 3.12 | 0.143 | 26.9 | 4.8  | 3.85 | 9.84 | 0.081 | 33.4 | 0.860 |
| 10   | 320 | 0.75 | 0.068 | 26.5 | 10.2 | 1.81 | 0.72 | 0.073 | 25.7 | 0.977 |
| 11   | 320 | 2.61 | 0.132 | 33.2 | 5.3  | 4.37 | 3.79 | 0.096 | 38.3 | 0.970 |
| 12   | 321 | 0.43 | 0.176 | 17.1 | 3.9  | 3.01 | 0.59 | 0.112 | 22.9 | 0.946 |
 
## Observations and Limitations
 
PINN curves follow both the data and the NLS fit closely.

On average, $V$ differs from NLS by about 14 % and $k_e$ by about 39 %. The PINN tends toward slightly faster elimination and smaller $V$.

$k_a$ is poorly identifiable when absorption-phase observations are scarce. For subject 9, NLS gives $k_a \approx 9.8\ \text{h}^{-1}$ (almost instantaneous absorption), while the PINN gives $\approx 3.1\ \text{h}^{-1}$.

On synthetic data (10 points, 5 % noise), PINN parameter errors were 12–19 %, versus about 5 % for NLS. In this simple one-compartment setting the PINN is not more accurate than NLS. Its advantages are expected in more complex models (missing states, nonlinear kinetics, PDEs).

Individual fits with about 10 points are weakly determined, and the parameters are correlated.

Only one random seed was run, so the results contain stochastic variation.

The hyperparameters (`--w-phys`, `--lr-params`, `--epochs`) affect the estimates. An L-BFGS refinement after Adam would likely improve them.
 
## Dashboard
 
For visualising results and model. An interactive dashboard (e.g. Streamlit, Dash or Gradio) would make `fits.png`, `<subject>_training.png`, `parameters.csv` and `results.json` easier to explore.
 
Per-subject view (Subject 1–12): concentration–time curves (data, PINN, NLS), the latent gut amount $A_g(t)$, and $t_{1/2}$, $CL$, $t_{\max}$, $\mathrm{AUC}_\infty$.

PINN vs NLS comparison: scatter plots and percentage differences for $k_a$, $k_e$, $V$, $CL$, $t_{1/2}$, plus $R^2$.

Run comparison: side-by-side results for different settings (`--w-phys`, `--epochs`, `--data synthetic`).
 
## Biostatistical evaluation
 
The observations above (parameter differences, weak identifiability on small samples, flip-flop risk, seed variability) call for a formal statistical assessment.
 
Bias and precision (synthetic data, true $\theta$ known) as

$\text{Bias} = \frac{1}{n}\sum_{i=1}^{n}(\hat\theta_i - \theta_i), \quad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat\theta_i - \theta_i)^2}, \quad
\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{\hat\theta_i - \theta_i}{\theta_i}\right|$.
  
Agreement between PINN and NLS: Bland–Altman plots with limits of agreement $\bar d \pm 1.96\,s_d$, and Lin's concordance correlation coefficient as

$\text{CCC} = \frac{2\rho\,\sigma_x\sigma_y}{\sigma_x^2 + \sigma_y^2 + (\mu_x - \mu_y)^2}$.
  
Population-level variability: geometric means, geometric mean ratios (GMR), and for log-normally distributed parameters ($\log\theta \sim \mathcal{N}(\mu, \sigma^2)$) as

$\text{CV}\% = 100\sqrt{e^{\sigma^2} - 1}$ together with confidence intervals for $CL$, $t_{1/2}$ and $\mathrm{AUC}_\infty$.

Uncertainty and identifiability: spread across random seeds, parameter correlations, and bootstrap or profile-likelihood analyses for the sparse sample (about 10–11 points per subject).
