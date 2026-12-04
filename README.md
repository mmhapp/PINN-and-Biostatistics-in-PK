# PINN and Biostatistics in PK

This project applies Physics-Informed Neural Networks (PINN) to pharmacokinetics. PINNs embed the governing ordinary differential equations directly into the loss function, so the predictions remain physically consistent even with sparse or noisy data ([MathWorks](https://www.mathworks.com/discovery/physics-informed-neural-networks.html)).

<div align="center">
  <img src="results/theoph/fits.png" alt="PINN fits on Theoph" width="80%">
  <br>
  <sub>Figure 1: Concentration–time fits for all 12 Theoph subjects (data, PINN, NLS).</sub>
</div>

---

## Dataset

Real clinical data (Theoph) includes 12 subjects, single oral dose of theophylline, ~11 plasma concentration measurements per subject over 25 h. ([Source](https://github.com/vincentarelbundock/Rdatasets) – Boeckmann, Sheiner & Beal, 1994). File included as `data/Theoph.csv`; re-download with `python download_data.py`. Pre-processing: rows with `t = 0` are removed because the model assumes `C(0) = 0`, while some subjects have a non-zero sample at time zero. `--data synthetic` generates simulated data with known ground-truth parameters.

| Column   | Meaning                                      |
|----------|----------------------------------------------|
| `Subject`| Subject ID 1–12                              |
| `Wt`     | Body weight (kg)                             |
| `Dose`   | Dose (mg/kg); total dose = `Dose · Wt`       |
| `Time`   | Time since dose (h)                          |
| `conc`   | Plasma theophylline concentration (mg/L)     |

## Model

One-compartment model for an oral dose:

`dAg/dt = -ka · Ag, Ag(0) = D (amount in gut, mg)`

`dC/dt  =  ka · Ag / V  -  ke · C, C(0)  = 0 (plasma concentration, mg/L)`

Where `ka` = absorption rate (1/h), `ke` = elimination rate (1/h), `V` = volume of distribution (L).  
A separate PINN is trained for each subject; it learns `C(t)`, the latent state `Ag(t)` and the individual parameters `ka`, `ke`, `V` (inverse problem). Derived quantities: half-life `t½`, clearance `CL = ke·V`, `tmax` and `AUC∞`.

Loss is calculated as  `L = w_data · MSE(log C_pred, log C_obs)  +  w_phys(ep) · (‖r_Ag‖² + ‖r_C‖²)`.

ODE residuals `r_Ag`, `r_C` are evaluated at collocation points via `torch.autograd`.

Implementation choices (found by experiment):
- Log-scaled time input `log(1+t)` and log-spaced collocation points (absorption is fast relative to the 25 h window).
- Soft initial condition: `a = 1 + s·N_a`, `c = s·N_c` with `s = 1 − e^(−t)` guarantees `Ag(0)=D`, `C(0)=0`. The earlier form `s = t/t_end` forced the network to produce very large values and the fit stalled.
- Data-driven initial guess (curve peeling): `ke` and `V` from terminal log-linear regression, `ka` started faster than `ke` to avoid the flip-flop solution.
- Warm-up: data loss only for the first 10 % of epochs, then physics weight ramps linearly.
- Log-parameters keep `ka`, `ke`, `V` positive.
- Log-normal data loss matches the noise structure of PK data.

## Running

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python pinn_pk.py                       # all 12 Theoph subjects (~5 min on CPU)
python pinn_pk.py --subject 3           # single subject
python pinn_pk.py --data synthetic      # synthetic data
python pinn_pk.py --epochs 10000 --w-phys 30
```

| File                  | Content                                              |
|-----------------------|------------------------------------------------------|
| `fits.png`            | All-subject fits (data, PINN, NLS; true curve for synthetic) |
| `<subject>_training.png` | Loss and parameter trajectories                   |
| `parameters.csv`       | Parameters & derived quantities, PINN vs NLS         |
| `results.json`        | Full results                                         |

Results (Theoph, default settings, seed 42):

| Subj | Dose (mg) | PINN ka | PINN ke | PINN V | t½ (h) | CL (L/h) | NLS ka | NLS ke | NLS V | R²   |
|------|-----------|---------|---------|--------|--------|----------|--------|--------|-------|------|
| 1    | 320       | 1.31    | 0.070   | 26.9   | 9.9    | 1.89     | 1.49   | 0.052  | 29.5  | 0.927|
| 2    | 319       | 1.08    | 0.136   | 27.4   | 5.1    | 3.74     | 1.27   | 0.105  | 31.0  | 0.797|
| 3    | 319       | 2.16    | 0.090   | 32.7   | 7.7    | 2.94     | 2.20   | 0.092  | 32.4  | 0.989|
| 4    | 320       | 0.72    | 0.121   | 26.3   | 5.7    | 3.18     | 0.83   | 0.096  | 29.3  | 0.876|
| 5    | 320       | 0.82    | 0.128   | 22.4   | 5.4    | 2.87     | 1.02   | 0.089  | 26.6  | 0.799|
| 6    | 320       | 0.72    | 0.140   | 34.2   | 5.0    | 4.79     | 0.92   | 0.094  | 41.8  | 0.913|
| 7    | 320       | 0.34    | 0.182   | 21.6   | 3.8    | 3.93     | 0.54   | 0.098  | 32.9  | 0.967|
| 8    | 319       | 1.27    | 0.099   | 34.6   | 7.0    | 3.44     | 1.44   | 0.083  | 37.6  | 0.911|
| 9    | 268       | 3.12    | 0.143   | 26.9   | 4.8    | 3.85     | 9.84   | 0.081  | 33.4  | 0.860|
| 10   | 320       | 0.75    | 0.068   | 26.5   | 10.2   | 1.81     | 0.72   | 0.073  | 25.7  | 0.977|
| 11   | 320       | 2.61    | 0.132   | 33.2   | 5.3    | 4.37     | 3.79   | 0.096  | 38.3  | 0.970|
| 12   | 321       | 0.43    | 0.176   | 17.1   | 3.9    | 3.01     | 0.59   | 0.112  | 22.9  | 0.946|

Observations:
- PINN curves follow the data and the NLS fit closely (R² at observation points shown in the table).
- On average `V` is ~14 % and `ke` ~39 % different from NLS; PINN tends toward slightly faster elimination and smaller `V`.
- `ka` is poorly identifiable when absorption-phase observations are scarce (subject 9: NLS ≈ 9.8 ≈ instantaneous absorption, PINN ≈ 3.1).
- On synthetic data (10 points, 5 % noise) PINN parameter errors were 12–19 % versus ~5 % for NLS. In this simple one-compartment setting PINN is not more accurate than NLS; its advantages appear in more complex models (missing states, nonlinear kinetics, PDEs).
- Individual fits with ~10 points are weakly determined; parameters are correlated.
- Only one random seed was run; results contain stochastic variation.
- Hyper-parameters (`--w-phys`, `--lr-params`, `--epochs`) affect the estimates; an L-BFGS refinement after Adam would likely improve them.

Molemmat täydentävät `PINN in Pharmacokinetics` -projektia luontevasti, kun ne rajataan selkeästi tukemaan mallinnusta ja tulosten tulkintaa.

---

! Notes
- lisää dashboard ja R-biostatistics

### 1. Dashboard (tulosten ja mallin visualisointi)

Tällä hetkellä projektissa syntyy kuvia (`fits.png`, `<subject>_training.png`) sekä `parameters.csv` ja `results.json`. Interaktiivinen dashboard (esim. **Streamlit**, **Dash** tai **Gradio**) tekee tuloksista helpommin tarkasteltavia:

* **Koehenkilökohtainen tarkastelu (`Subject 1–12`):** pitoisuus–aika-käyrät (havainnot, PINN, NLS), suoliston lääkemäärän latentti tila `Ag(t)` sekä `t½`, `CL`, `tmax` ja `AUC∞`.
* **PINN vs. NLS -vertailu:** hajontakuvat ja prosenttierot parametreille (`ka`, `ke`, `V`, `CL`, `t½`) sekä `R²`-arvot.
* **Hyperparametrien ja synteettisen datan vertailu:** eri ajojen (`--w-phys`, `--epochs`, `--data synthetic`) tulosten rinnakkainen vertailu.

---

### 2. Biostatistics (tilastollinen arviointi farmakokinetiikassa)

Taulukon havainnot (`V` ~14 % ero, `ke` ~39 % ero, heikko identifioituvuus pienellä otoksella, flip-flop-riski, satunnaisvaihtelu) ovat suoraan biostatistiikkaa ja farmakometristä arviointia:

* **Harha ja tarkkuus:** bias, RMSE / MAPE synteettisessä datassa (kun todelliset parametrit tunnetaan) sekä **Bland–Altman**-kuvaajat ja **CCC** (Concordance Correlation Coefficient) PINN- ja NLS-estimaattien välille.
* **Populaatio- ja yksilötason vaihtelu:** geometriset keskiarvot (GMR), variaatiokertoimet (`CV%`) sekä **log-normaalien** parametrien ja johdettujen suureiden (`AUC∞`, `CL`, `t½`) luottamusvälit.
* **Epävarmuus ja identifioituvuus:** useiden satunnaissiementen (`seed`) hajonta, parametriestimaattien korrelaatiot sekä bootstrap- tai profiilitarkastelut niukalla näytemäärällä (~10–11 pistettä/henkilö).

---

### 3. Miten ne kannattaa sijoittaa projektiin?

* **Erillisinä moduuleina saman repon sisällä** (esim. `dashboard/` ja `biostatistics/`): pitää pääskriptin `pinn_pk.py` selkeänä ja tekee kokonaisuudesta monipuolisemman ilman, että README paisuu hallitsemattomasti.
* **Osana nimeä ja teknologiapinoa:** jos haluat tuoda ne esiin otsikossa tai pinossa, esim. `PINN in Pharmacokinetics | Python, Streamlit, SciPy` (tai `... Biostatistics & Dashboard`).
