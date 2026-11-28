# PINN Pharmacokinetics

**Lääkeaineen pitoisuus kehossa ODE-pohjaisella syväoppimismallilla** · 9/2026

Projekti soveltaa *Physics-Informed Neural Networks* (PINN) -menetelmää farmakokinetiikkaan.
PINN-verkot (Raissi, Perdikaris & Karniadakis, 2019) upottavat tunnetut differentiaaliyhtälöt
suoraan koulutuksen tavoitefunktioon, jolloin ennusteet pysyvät fysikaalisesti johdonmukaisina
myös silloin, kun data on harvaa tai kohinaista. Tausta:
[MathWorks – PINN](https://www.mathworks.com/discovery/physics-informed-neural-networks.html).

## Data

**Theoph** – oikea kliininen aineisto: 12 koehenkilöä, kerta-annos oraalista teofylliiniä,
noin 11 plasmapitoisuusmittausta / henkilö 25 tunnin ajalta. Alkuperä: R:n `datasets`-paketti
(Boeckmann, Sheiner & Beal, 1994), ladattu
[Rdatasets](https://github.com/vincentarelbundock/Rdatasets)-arkistosta. Tiedosto on mukana
(`data/Theoph.csv`); uudelleenlataus: `python download_data.py`.

| Sarake | Merkitys |
|--------|----------|
| `Subject` | koehenkilö 1–12 |
| `Wt` | paino (kg) |
| `Dose` | annos (mg/kg), kokonaisannos = `Dose · Wt` |
| `Time` | aika annoksesta (h) |
| `conc` | teofylliinipitoisuus plasmassa (mg/L) |

Esikäsittely: rivit `t = 0` poistetaan, koska malli olettaa `C(0) = 0`, mutta osalla henkilöistä
nollahetken näyte on nollasta poikkeava.

Lisäksi `--data synthetic` generoi simuloitua dataa, jonka tosi parametrit tunnetaan.

## Malli

Yhden osaston (one-compartment) malli oraaliselle annokselle:

```
dAg/dt = -ka · Ag                  Ag(0) = D    (annos suolistossa, mg)
dC/dt  =  ka · Ag / V  -  ke · C   C(0)  = 0    (pitoisuus plasmassa, mg/L)
```

`ka` = absorptiovakio (1/h), `ke` = eliminaatiovakio (1/h), `V` = jakautumistilavuus (L).
Jokaiselle koehenkilölle koulutetaan oma PINN, joka oppii `C(t)`:n, piilotilan `Ag(t)` ja
henkilökohtaiset `ka`, `ke`, `V` (käänteisongelma). Johdannaisina lasketaan `t½`, puhdistuma
`CL = ke·V`, `tmax` ja `AUC∞`.

### Tavoitefunktio

```
L = w_data · MSE( log C_pred , log C_obs )  +  w_phys(ep) · ( ‖r_Ag‖² + ‖r_C‖² )
```

ODE-residuaalit `r_Ag`, `r_C` lasketaan kollokaatiopisteissä `torch.autograd`illa.

### Toteutuksen ratkaisuja (kokeilujen kautta löydetyt)

- **Log-skaalattu aikasyöte** `log(1+t)` ja log-tasaiset kollokaatiopisteet: imeytyminen on
  nopeaa (alle tunti) verrattuna 25 h havaintoikkunaan.
- **Pehmeä alkuehto:** `a = 1 + s·N_a`, `c = s·N_c`, `s = 1 − e^(−t)` takaa `Ag(0)=D`, `C(0)=0`.
  Aiempi muoto `s = t/t_end` pakotti verkon tuottamaan hyvin suuria arvoja ja sovitus juuttui.
- **Alkuarvaus datasta** (curve peeling): `ke` ja `V` päätellään terminaalivaiheen
  log-lineaarisesta regressiosta, `ka` aloitetaan nopeana (> `ke`), mikä estää flip-flop-ratkaisun
  (`ka` ↔ `ke`).
- **Warm-up:** ensin vain data (10 % epookeista), sitten fysiikkapaino nousee lineaarisesti.
- **Log-parametrit:** `ka, ke, V` pysyvät positiivisina.
- **Lognormaali data-loss:** sopii PK-datan kohinarakenteeseen.

## Asennus ja ajo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python pinn_pk.py                       # kaikki 12 Theoph-henkilöä (~5 min CPU:lla)
python pinn_pk.py --subject 3           # yksi henkilö
python pinn_pk.py --data synthetic      # simuloitu data
python pinn_pk.py --epochs 10000 --w-phys 30
```

Tulokset kansioon `results/<data>/`:

| Tiedosto | Sisältö |
|----------|---------|
| `fits.png` | kaikkien henkilöiden sovitukset: data, PINN, NLS (ja tosi käyrä synteettisessä) |
| `<subject>_training.png` | häviö ja parametrien konvergenssi |
| `parameters.csv` | parametrit ja johdannaissuureet, PINN vs. NLS |
| `results.json` | täydet tulokset |

NLS = klassinen epälineaarinen pienimmän neliösumman sovitus (scipy), vertailukohtana.

## Tulokset (Theoph, oletusasetukset, seed 42)

![fits](results/theoph/fits.png)

| Hlö | Annos (mg) | PINN ka | PINN ke | PINN V | t½ (h) | CL (L/h) | NLS ka | NLS ke | NLS V | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 320 | 1.31 | 0.070 | 26.9 | 9.9 | 1.89 | 1.49 | 0.052 | 29.5 | 0.927 |
| 2 | 319 | 1.08 | 0.136 | 27.4 | 5.1 | 3.74 | 1.27 | 0.105 | 31.0 | 0.797 |
| 3 | 319 | 2.16 | 0.090 | 32.7 | 7.7 | 2.94 | 2.20 | 0.092 | 32.4 | 0.989 |
| 4 | 320 | 0.72 | 0.121 | 26.3 | 5.7 | 3.18 | 0.83 | 0.096 | 29.3 | 0.876 |
| 5 | 320 | 0.82 | 0.128 | 22.4 | 5.4 | 2.87 | 1.02 | 0.089 | 26.6 | 0.799 |
| 6 | 320 | 0.72 | 0.140 | 34.2 | 5.0 | 4.79 | 0.92 | 0.094 | 41.8 | 0.913 |
| 7 | 320 | 0.34 | 0.182 | 21.6 | 3.8 | 3.93 | 0.54 | 0.098 | 32.9 | 0.967 |
| 8 | 319 | 1.27 | 0.099 | 34.6 | 7.0 | 3.44 | 1.44 | 0.083 | 37.6 | 0.911 |
| 9 | 268 | 3.12 | 0.143 | 26.9 | 4.8 | 3.85 | 9.84 | 0.081 | 33.4 | 0.860 |
| 10 | 320 | 0.75 | 0.068 | 26.5 | 10.2 | 1.81 | 0.72 | 0.073 | 25.7 | 0.977 |
| 11 | 320 | 2.61 | 0.132 | 33.2 | 5.3 | 4.37 | 3.79 | 0.096 | 38.3 | 0.970 |
| 12 | 321 | 0.43 | 0.176 | 17.1 | 3.9 | 3.01 | 0.59 | 0.112 | 22.9 | 0.946 |

Havainnot:
- PINN-käyrät seuraavat dataa ja NLS-sovitusta tiiviisti (R² havaintopisteissä ks. taulukko).
- `V` on keskimäärin ~14 % ja `ke` ~39 % NLS-estimaatista poikkeava. PINN päätyy systemaattisesti
  hieman nopeampaan eliminaatioon ja pienempään `V`:hen kuin NLS.
- `ka` on huonosti identifioituva, kun havaintoja absorptiovaiheessa on vähän: henkilö 9 saa
  NLS:llä `ka ≈ 9.8` (käytännössä välitön imeytyminen), PINN `≈ 3.1`.
- Synteettisellä datalla (10 pistettä, 5 % kohina) PINN-parametrien virheet olivat 12–19 %,
  kun NLS:llä ne olivat n. 5 %. Tarkkuudessa PINN ei siis ole NLS:ää parempi tässä pienessä
  yhden osaston ongelmassa; sen edut näkyvät monimutkaisemmissa malleissa (puuttuvat tilat,
  epälineaarinen kinetiikka, PDE:t).

## Rajoitukset

- Yksilökohtainen sovitus ~10 pisteellä on heikosti määrätty; parametrien välillä on korrelaatiota.
- Vain yksi siemen ajettu; tuloksissa on satunnaisvaihtelua.
- Hyperparametrit (`--w-phys`, `--lr-params`, `--epochs`) vaikuttavat tuloksiin; L-BFGS-viimeistely
  todennäköisesti tarkentaisi estimaatteja.
- Opetus- ja tutkimuskäyttöön. **Ei kliiniseen annostukseen.**

## Laajennusideat

- Populaatio-PK (hierarkkinen malli kaikille 12 henkilölle yhdessä, painon kovariaatti)
- Kahden osaston malli, usean annoksen ohjelmat
- Michaelis–Menten-eliminaatio
- Epävarmuuden arviointi (ensemble, Bayes-PINN)
- L-BFGS-hienosäätö Adam-vaiheen jälkeen

## Viitteet

- Raissi, Perdikaris, Karniadakis (2019). *Physics-informed neural networks.* J. Comput. Phys. 378, 686–707.
- Boeckmann, Sheiner, Beal (1994). *NONMEM Users Guide Part V.* (Theoph-aineisto)
- [MathWorks: Physics-Informed Neural Networks](https://www.mathworks.com/discovery/physics-informed-neural-networks.html)
