"""
PINN Pharmacokinetics
=====================
Physics-Informed Neural Network (Raissi, Perdikaris & Karniadakis, 2019)
yhden kehon osaston (one-compartment) oraaliselle farmakokinetiikalle.

ODE-järjestelmä (t tunteina):
    dAg/dt = -ka * Ag                   Ag(0) = D   (annos suolistossa, mg)
    dC/dt  =  ka * Ag / V - ke * C      C(0)  = 0   (pitoisuus plasmassa, mg/L)

Käänteisongelma: verkko oppii C(t):n, Ag(t):n sekä parametrit ka, ke, V
harvasta ja kohinaisesta pitoisuusdatasta.

Datalähteet:
    --data theoph      oikea data: Theoph (12 koehenkilöä, teofylliini, oraalinen)
    --data synthetic   simuloitu data, jonka tosi parametrit tunnetaan

Käyttö:
    python pinn_pk.py                          # kaikki 12 Theoph-henkilöä
    python pinn_pk.py --subject 3              # yksi henkilö
    python pinn_pk.py --data synthetic         # simulaatio
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

try:
    from scipy.optimize import curve_fit

    HAVE_SCIPY = True
except ImportError:  # scipy on vapaaehtoinen (NLS-vertailu)
    HAVE_SCIPY = False

_HERE = Path(__file__).resolve().parent
# Etsitään data kansiosta data/ tai suoraan skriptin vierestä (jos tiedostot ladattu samaan kansioon)
DATA_PATH = next((q for q in (_HERE / "data" / "Theoph.csv", _HERE / "Theoph.csv") if q.exists()),
                 _HERE / "data" / "Theoph.csv")


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    name: str
    t: np.ndarray  # h
    c: np.ndarray  # mg/L
    dose: float  # mg
    t_end: float  # h
    truth: dict | None = None  # vain synteettiselle datalle
    wt: float | None = None


def bateman(t, ka, ke, V, dose):
    """Suljettu ratkaisu yhden osaston oraaliselle mallille."""
    return dose * ka / (V * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def load_theoph(path: Path = DATA_PATH) -> list[Dataset]:
    """
    Theoph: 12 henkilöä, oraalinen teofylliini. Sarakkeet: Subject, Wt (kg),
    Dose (mg/kg), Time (h), conc (mg/L). Kokonaisannos = Dose * Wt.
    Rivit t=0 jätetään pois: malli olettaa C(0)=0, mutta osalla henkilöistä
    t=0-näyte on nollasta poikkeava (jäämä/mittausvirhe).
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} puuttuu. Aja ensin: python download_data.py")
    rows: dict[int, list] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(int(r["Subject"]), []).append(r)
    out = []
    for sid, rs in sorted(rows.items()):
        wt = float(rs[0]["Wt"])
        dose = float(rs[0]["Dose"]) * wt
        t = np.array([float(r["Time"]) for r in rs])
        c = np.array([float(r["conc"]) for r in rs])
        m = (t > 0) & (c > 0)
        t, c = t[m], c[m]
        out.append(Dataset(f"Subject {sid}", t, c, dose, float(np.ceil(t.max())), wt=wt))
    return out


def make_synthetic(n_obs: int, noise: float, seed: int) -> Dataset:
    truth = {"ka": 1.2, "ke": 0.25, "V": 40.0}
    dose, t_end = 500.0, 24.0
    rng = np.random.default_rng(seed)
    t = np.sort(
        np.concatenate([rng.uniform(0.25, 4.0, n_obs // 2), rng.uniform(4.0, t_end, n_obs - n_obs // 2)])
    )
    c = bateman(t, **truth, dose=dose) * np.exp(rng.normal(0.0, noise, t.shape))
    return Dataset("Synthetic", t, c, dose, t_end, truth=truth)


def initial_guess(ds: Dataset) -> dict:
    """
    Alkuarvaus datasta ("curve peeling"): terminaalivaiheen log-lineaarinen
    regressio antaa ke:n ja leikkauspisteen B; V = D*ka / (B*(ka-ke)).
    ka valitaan nopeaksi (1.5 1/h) ja pidetään aina > ke (ei flip-flopia).
    """
    k = max(3, len(ds.t) // 3)
    slope, intercept = np.polyfit(ds.t[-k:], np.log(ds.c[-k:]), 1)
    ke = float(np.clip(-slope, 0.02, 1.0))
    ka = max(1.5, 3 * ke)
    B = float(np.exp(intercept))
    V = float(np.clip(ds.dose * ka / (B * (ka - ke)), 1.0, 500.0))
    return {"ka": ka, "ke": ke, "V": V}


# --------------------------------------------------------------------------
# 2. PINN
# --------------------------------------------------------------------------
class PKPINN(nn.Module):
    """
    Verkko f(t) -> (a, c); syöte log1p(t) skaalattuna.  Ag = dose*a,  C = c_scale*c.
    Kovat alkuehdot:  a = 1 + s*N_a (a(0)=1),  c = s*N_c (c(0)=0),  s = 1 - exp(-t).
    ka, ke, V opitaan log-avaruudessa (positiivisuus, hyvä skaalaus).
    """

    def __init__(self, ds: Dataset, hidden=48, layers=4, init=None):
        super().__init__()
        self.dose, self.t_end = ds.dose, ds.t_end
        self.c_scale = float(ds.c.max())
        init = init or initial_guess(ds)
        dims = [1] + [hidden] * layers + [2]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.Tanh())
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # Alkuarvaus ka > ke estää flip-flop-ratkaisun
        self.log_ka = nn.Parameter(torch.log(torch.tensor(float(init["ka"]))))
        self.log_ke = nn.Parameter(torch.log(torch.tensor(float(init["ke"]))))
        self.log_V = nn.Parameter(torch.log(torch.tensor(float(init["V"]))))

    @property
    def params(self):
        return self.log_ka.exp(), self.log_ke.exp(), self.log_V.exp()

    def forward(self, t):
        """t: aika tunteina (N,1). Verkon syöte log-skaalattu: nopea alkudynamiikka erottuu."""
        x = torch.log1p(t) / np.log1p(self.t_end)
        out = self.net(x)
        s = 1.0 - torch.exp(-t)  # s(0)=0, kyllästyy ~tunnin skaalassa -> pehmeä alkuehto
        return 1.0 + s * out[:, 0:1], s * out[:, 1:2]

    def residuals(self, t):
        t = t.clone().requires_grad_(True)
        a, c = self(t)
        da = torch.autograd.grad(a, t, torch.ones_like(a), create_graph=True)[0]
        dc = torch.autograd.grad(c, t, torch.ones_like(c), create_graph=True)[0]
        ka, ke, V = self.params
        r_a = da + ka * a
        r_c = dc - (ka * self.dose * a / (V * self.c_scale) - ke * c)
        return r_a, r_c


def fit_pinn(ds: Dataset, args, device):
    torch.manual_seed(args.seed)
    t_obs = torch.tensor(ds.t, dtype=torch.float32, device=device).view(-1, 1)
    model = PKPINN(ds, args.hidden, args.layers).to(device)
    c_obs_n = torch.tensor(ds.c / model.c_scale, dtype=torch.float32, device=device).view(-1, 1)
    # Kollokaatiopisteet tasaisesti log-ajassa -> tiheämmin alkuun
    t_col = torch.expm1(torch.linspace(0, float(np.log1p(ds.t_end)), args.n_colloc, device=device)).view(-1, 1)

    opt = torch.optim.Adam(
        [
            {"params": model.net.parameters(), "lr": args.lr},
            {"params": [model.log_ka, model.log_ke, model.log_V], "lr": args.lr_params},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    hist = {k: [] for k in ("loss", "data", "phys", "ka", "ke", "V")}
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        _, c_pred = model(t_obs)
        loss_data = torch.mean((torch.log(c_pred.clamp_min(1e-6)) - torch.log(c_obs_n)) ** 2)
        r_a, r_c = model.residuals(t_col)
        loss_phys = torch.mean(r_a**2) + torch.mean(r_c**2)
        # Warm-up: ensin vain data (0-10 %), sitten fysiikkapaino nousee lineaarisesti (10-40 %)
        w_phys = args.w_phys * float(np.clip((ep / args.epochs - 0.1) / 0.3, 0.0, 1.0))
        loss = args.w_data * loss_data + w_phys * loss_phys
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        ka, ke, V = (p.item() for p in model.params)
        for k, v in zip(hist, (loss.item(), loss_data.item(), loss_phys.item(), ka, ke, V)):
            hist[k].append(v)
        if ep % args.log_every == 0 or ep == 1:
            print(f"  ep {ep:6d} | loss {loss.item():.2e} | data {loss_data.item():.2e} "
                  f"| phys {loss_phys.item():.2e} | ka {ka:.3f} ke {ke:.3f} V {V:.2f}")
    return model, hist


def fit_nls(ds: Dataset):
    """Klassinen epälineaarinen pienimmän neliösumman sovitus (vertailukohta)."""
    if not HAVE_SCIPY:
        return None
    f = lambda t, ka, ke, V: np.log(np.clip(bateman(t, ka, ke, V, ds.dose), 1e-9, None))
    try:
        p, _ = curve_fit(f, ds.t, np.log(ds.c), p0=list(initial_guess(ds).values()),
                         bounds=([1e-3, 1e-3, 1.0], [50.0, 5.0, 500.0]), maxfev=20000)
    except Exception:
        return None
    return dict(zip(("ka", "ke", "V"), map(float, p)))


# --------------------------------------------------------------------------
# 3. Arviointi
# --------------------------------------------------------------------------
def derived(p, dose):
    ka, ke, V = p["ka"], p["ke"], p["V"]
    return {**p, "t_half_h": float(np.log(2) / ke), "CL_L_per_h": ke * V,
            "tmax_h": float(np.log(ka / ke) / (ka - ke)) if ka != ke else float("nan"),
            "AUC_inf_mg_h_per_L": dose / (ke * V)}


def evaluate(ds: Dataset, model, hist, device):
    tg = np.linspace(0, ds.t_end, 400)
    tt = torch.tensor(tg, dtype=torch.float32, device=device).view(-1, 1)
    with torch.no_grad():
        a, c = model(tt)
        to = torch.tensor(ds.t, dtype=torch.float32, device=device).view(-1, 1)
        c_fit = model(to)[1].cpu().numpy().ravel() * model.c_scale
    c_pinn = c.cpu().numpy().ravel() * model.c_scale
    a_pinn = a.cpu().numpy().ravel() * ds.dose
    est = dict(zip(("ka", "ke", "V"), (p.item() for p in model.params)))
    nls = fit_nls(ds)
    res = {
        "subject": ds.name, "dose_mg": ds.dose, "n_obs": int(len(ds.t)),
        "pinn": derived(est, ds.dose),
        "rmse_obs_mg_per_L": float(np.sqrt(np.mean((c_fit - ds.c) ** 2))),
        "r2_obs": float(1 - np.sum((ds.c - c_fit) ** 2) / np.sum((ds.c - ds.c.mean()) ** 2)),
    }
    if nls:
        res["nls"] = derived(nls, ds.dose)
        res["nls_rmse_obs_mg_per_L"] = float(np.sqrt(np.mean((bateman(ds.t, **nls, dose=ds.dose) - ds.c) ** 2)))
    if ds.truth:
        res["truth"] = derived(ds.truth, ds.dose)
        res["rel_error_percent"] = {k: abs(est[k] - ds.truth[k]) / ds.truth[k] * 100 for k in est}
    return res, (tg, c_pinn, a_pinn, nls)


def plot_fit(ax, ds, curves, res):
    tg, c_pinn, _, nls = curves
    ax.scatter(ds.t, ds.c, c="C0", zorder=5, label="Data")
    ax.plot(tg, c_pinn, "C3", lw=2, label="PINN")
    if nls:
        ax.plot(tg, bateman(tg, **nls, dose=ds.dose), "k--", lw=1.2, label="NLS")
    if ds.truth:
        ax.plot(tg, bateman(tg, **ds.truth, dose=ds.dose), "g:", lw=1.5, label="Tosi")
    p = res["pinn"]
    ax.set_title(f"{ds.name}  (ka={p['ka']:.2f}, ke={p['ke']:.3f}, V={p['V']:.1f})", fontsize=9)
    ax.set(xlabel="Aika (h)", ylabel="C (mg/L)")
    ax.grid(alpha=0.3)


def plot_training(hist, ds, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(hist["loss"], label="Yhteensä")
    ax[0].semilogy(hist["data"], label="Data")
    ax[0].semilogy(hist["phys"], label="ODE")
    ax[0].set(xlabel="Epookki", ylabel="Loss", title=f"{ds.name}: häviö")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    for k in ("ka", "ke", "V"):
        ax[1].plot(hist[k], label=k)
    ax[1].set_yscale("log")
    ax[1].set(xlabel="Epookki", title="Parametrien konvergenssi")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
# 4. Pääohjelma
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="PINN-farmakokinetiikka")
    p.add_argument("--data", choices=["theoph", "synthetic"], default="theoph")
    p.add_argument("--subject", type=int, default=None, help="Theoph: vain tämä henkilö (1-12)")
    p.add_argument("--epochs", type=int, default=6000)
    p.add_argument("--n-obs", type=int, default=10, help="synthetic: havaintojen määrä")
    p.add_argument("--noise", type=float, default=0.05, help="synthetic: lognormaali sigma")
    p.add_argument("--n-colloc", type=int, default=200)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-params", type=float, default=1e-2)
    p.add_argument("--w-data", type=float, default=1.0)
    p.add_argument("--w-phys", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--outdir", type=str, default="results")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(__file__).resolve().parent / args.outdir / args.data
    out.mkdir(parents=True, exist_ok=True)

    if args.data == "theoph":
        datasets = load_theoph()
        if args.subject:
            datasets = [d for d in datasets if d.name == f"Subject {args.subject}"]
    else:
        datasets = [make_synthetic(args.n_obs, args.noise, args.seed)]

    results, panels = [], []
    for ds in datasets:
        print(f"\n== {ds.name}: {len(ds.t)} havaintoa, annos {ds.dose:.1f} mg ==")
        model, hist = fit_pinn(ds, args, device)
        res, curves = evaluate(ds, model, hist, device)
        results.append(res)
        panels.append((ds, curves, res))
        tag = ds.name.replace(" ", "_").lower()
        plot_training(hist, ds, out / f"{tag}_training.png")

    # Yhteenvetokuva
    n = len(panels)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    for ax, (ds, cv, res) in zip(axes.ravel(), panels):
        plot_fit(ax, ds, cv, res)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fits.png", dpi=140); plt.close(fig)

    # Tallennus: JSON + CSV
    (out / "results.json").write_text(json.dumps(results, indent=2))
    with open(out / "parameters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "method", "ka", "ke", "V", "t_half_h", "CL_L_per_h", "tmax_h", "AUC_inf", "rmse"])
        for r in results:
            for m, rm in (("pinn", r["pinn"]), ("nls", r.get("nls"))):
                if rm:
                    rmse = r["rmse_obs_mg_per_L"] if m == "pinn" else r["nls_rmse_obs_mg_per_L"]
                    w.writerow([r["subject"], m] + [f"{rm[k]:.4g}" for k in
                               ("ka", "ke", "V", "t_half_h", "CL_L_per_h", "tmax_h", "AUC_inf_mg_h_per_L")]
                               + [f"{rmse:.4g}"])
    print("\nYhteenveto (PINN):")
    for r in results:
        p = r["pinn"]
        s = f"  {r['subject']:11s} ka={p['ka']:.2f} ke={p['ke']:.3f} V={p['V']:.1f} t1/2={p['t_half_h']:.1f}h RMSE={r['rmse_obs_mg_per_L']:.2f}"
        if "nls" in r:
            s += f" | NLS ka={r['nls']['ka']:.2f} ke={r['nls']['ke']:.3f} V={r['nls']['V']:.1f}"
        print(s)
    print(f"\nTulokset: {out.resolve()}")


if __name__ == "__main__":
    main()