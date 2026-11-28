"""
Lisäkuvat valmiista tuloksista (results/theoph/results.json) ilman uudelleenkoulutusta.
Käyrät lasketaan Bateman-ratkaisulla PINN:n opituilla parametreilla (ODE-yhteensopiva käyrä).

    python pinn_pk.py            # ensin tulokset
    python extra_plots.py        # sitten lisäkuvat -> results/theoph/extra/
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pinn_pk import bateman, load_theoph

HERE = Path(__file__).resolve().parent  # polut skriptin kansiosta, ei ajokansiosta
OUT = HERE / "results" / "theoph"
EX = OUT / "extra"
if not (OUT / "results.json").exists():
    raise SystemExit(
        f"Ei löydy {OUT / 'results.json'}.\n"
        f"Aja ensin koulutus samassa kansiossa:  python pinn_pk.py"
    )
EX.mkdir(parents=True, exist_ok=True)
res = json.loads((OUT / "results.json").read_text())
data = {d.name: d for d in load_theoph()}
names = [r["subject"] for r in res]
ids = [n.split()[1] for n in names]
cmap = plt.get_cmap("tab20")
col = {n: cmap(i) for i, n in enumerate(names)}


def curve(r, t):
    p = r["pinn"]
    return bateman(t, p["ka"], p["ke"], p["V"], r["dose_mg"])


# 1. Annoksella normalisoitu populaatiokuva (lineaarinen + logaritminen)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5)) # 12, 4.6
tg = np.linspace(0.01, 25, 400)
for r in res:
    ds = data[r["subject"]]
    for a in ax:
        a.plot(tg, curve(r, tg) / ds.dose * 1000, color=col[r["subject"]], lw=1.5)
        # a.scatter(ds.t, ds.c / ds.dose * 1000, color=col[r["subject"]], s=14)
ax[1].set_yscale("log")
for a, t in zip(ax, ("lineaarinen", "puolilogaritminen (terminaalivaiheen suora = ke)")):
    a.set(xlabel="Aika (h)", ylabel="C / annos (mg/L per g)", title=f"Kaikki henkilöt, {t}")
    # a.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(EX / "population_overlay.png", dpi=300); plt.close(fig)

# 2. PINN vs NLS -parametrit
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, k, lab in zip(ax, ("ka", "ke", "V"), ("ka (1/h)", "ke (1/h)", "V (L)")):
    x = np.array([r["nls"][k] for r in res]); y = np.array([r["pinn"][k] for r in res])
    a.scatter(x, y, c=[col[n] for n in names], s=45, zorder=3)
    for xi, yi, i in zip(x, y, ids):
        a.annotate(i, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=8)
    lo, hi = min(x.min(), y.min()) * 0.8, max(x.max(), y.max()) * 1.2
    a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set(xscale="log", yscale="log", xlabel=f"NLS {lab}", ylabel=f"PINN {lab}", title=k)
    a.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(EX / "param_comparison.png", dpi=140); plt.close(fig)

# 3. Johdannaissuureet henkilöittäin
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
x = np.arange(len(res)); w = 0.4
for a, k, lab in zip(ax, ("t_half_h", "CL_L_per_h", "tmax_h", "AUC_inf_mg_h_per_L"),
                     ("t½ (h)", "CL (L/h)", "tmax (h)", "AUC∞ (mg·h/L)")):
    a.bar(x - w / 2, [r["pinn"][k] for r in res], w, label="PINN", color="C3")
    a.bar(x + w / 2, [r["nls"][k] for r in res], w, label="NLS", color="0.5")
    a.set(xticks=x, xticklabels=ids, xlabel="Henkilö", title=lab)
    a.grid(alpha=0.3, axis="y")
ax[0].legend()
fig.tight_layout(); fig.savefig(EX / "derived_metrics.png", dpi=140); plt.close(fig)

# 4. Residuaalit ja havaittu vs. ennustettu
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
allo, allp = [], []
for r in res:
    ds = data[r["subject"]]; pred = curve(r, ds.t)
    ax[0].scatter(ds.t, ds.c - pred, color=col[r["subject"]], s=18)
    ax[1].scatter(pred, ds.c, color=col[r["subject"]], s=18)
    allo += list(ds.c); allp += list(pred)
ax[0].axhline(0, color="k", lw=1)
ax[0].set(xlabel="Aika (h)", ylabel="Residuaali (mg/L)", title="Residuaalit ajan funktiona")
m = max(max(allo), max(allp)) * 1.05
ax[1].plot([0, m], [0, m], "k--", lw=1)
ax[1].set(xlabel="Ennustettu (mg/L)", ylabel="Havaittu (mg/L)", title="Havaittu vs. ennustettu")
resid = np.array(allo) - np.array(allp)
ax[2].hist(resid, bins=20, color="C0", edgecolor="w")
ax[2].set(xlabel="Residuaali (mg/L)", ylabel="Lukumäärä",
          title=f"Jakauma (keskiarvo {resid.mean():.2f}, SD {resid.std():.2f})")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(EX / "residuals.png", dpi=140); plt.close(fig)

# 5. Piilotila: annos suolistossa vs. pitoisuus plasmassa (henkilö 1) + kaikkien imeytymisosuus
r0 = res[0]; ds0 = data[r0["subject"]]; p = r0["pinn"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].plot(tg, ds0.dose * np.exp(-p["ka"] * tg), "C2", lw=2, label="Ag(t) suolistossa (mg)")
ax[0].set(xlabel="Aika (h)", ylabel="Ag (mg)", title=f"{r0['subject']}: havaitsematon tila")
ax0b = ax[0].twinx()
ax0b.plot(tg, curve(r0, tg), "C3", lw=2, label="C(t) plasmassa (mg/L)")
ax0b.scatter(ds0.t, ds0.c, c="C0", zorder=5, label="Data")
ax0b.set_ylabel("C (mg/L)")
h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax0b.get_legend_handles_labels()
ax[0].legend(h1 + h2, l1 + l2, loc="center right", fontsize=8); ax[0].grid(alpha=0.3)
for r in res:
    ax[1].plot(tg, 100 * (1 - np.exp(-r["pinn"]["ka"] * tg)), color=col[r["subject"]], lw=1.4)
ax[1].set(xlabel="Aika (h)", ylabel="Imeytynyt osuus (%)", title="Imeytymisnopeus henkilöittäin (ka)", xlim=(0, 8))
ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(EX / "absorption.png", dpi=140); plt.close(fig)

# 6. Parametrien jakaumat (laatikkokuvat) + painon yhteys
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, k, lab in zip(ax[:3], ("ka", "ke", "V"), ("ka (1/h)", "ke (1/h)", "V (L)")):
    bp = a.boxplot([[r["pinn"][k] for r in res], [r["nls"][k] for r in res]])
    a.set_xticklabels(["PINN", "NLS"])
    a.set_title(lab); a.grid(alpha=0.3, axis="y")
wt = [data[r["subject"]].wt for r in res]
ax[3].scatter(wt, [r["pinn"]["V"] for r in res], c="C3", label="PINN")
ax[3].scatter(wt, [r["nls"]["V"] for r in res], c="0.5", marker="s", label="NLS")
ax[3].set(xlabel="Paino (kg)", ylabel="V (L)", title="V vs. paino"); ax[3].legend(); ax[3].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(EX / "distributions.png", dpi=140); plt.close(fig)

print("Tallennettu:", *sorted(p.name for p in EX.glob("*.png")), sep="\n  ")