# Dashboard

Streamlit-dashboard for project result files. It reads `results.json` and `Theoph.csv` from the project root by default; both can be uploaded in the sidebar section.

From the project root, install dashboard dependencies and launch it:

```bash
pip install -r Dashboard/requirements.txt
streamlit run Dashboard/app.py
```

The dashboard shows subject-level PINN/NLS concentration-time curves, parameter and derived-quantity comparisons, RMSE and R², and a cross-subject parameter plot. Curves use the one-compartment oral-dose Bateman function and the fitted parameters stored in `results.json`.