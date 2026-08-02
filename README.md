# Cracking the Pit Wall II: Tyre Degradation & Race-Pace Modeling
### 2024 São Paulo GP — Lap Time Analysis with a Weather Confound Check

A leakage-safe machine learning pipeline that predicts F1 lap times from tyre age, recent pace, and weather — and then stress-tests its own feature importances to catch a weather variable quietly acting as a disguised race clock.

---

## 🔑 Key Finding

While validating the model's feature importances, `pressure_hpa` turned up as the 2nd most predictive feature — ahead of track temperature. Checking it against lap number told a different story:

> **`pressure_hpa` correlates −0.97 with lap number.** It isn't capturing a real atmospheric effect on lap time — it's a near-perfect stand-in for "how far into the race are we," letting the model infer race progression by the back door even with `lap_number` explicitly excluded from the feature set.

This confound is the headline result of the project, not a footnote — most of the analysis is structured around diagnosing it and scoping out how to resolve it (see [Limitations & Next Steps](#limitations--next-steps)).

## 📊 Results

| Model | MAE (s) | RMSE (s) |
|---|---|---|
| Baseline A — pooled `tyre_age_laps` only | 2.47 | 4.12 |
| Baseline B — + driver fixed effects | 2.48 | 4.19 |
| **Main model — GBM, leakage-safe features** | **1.16** | **2.45** |
| Comparison — GBM without lag/rolling-pace features | 1.38 | 2.74 |

The leakage-safe gradient boosting model cuts prediction error by **~53%** versus a tyre-age-only baseline. Adding driver fixed effects to the baseline doesn't help — once tyre age is known, which driver it is adds almost nothing.

## 📈 Visualizations

**Lap time vs. tyre age** — a sharp drop in the first ~10 laps (tyres reaching working temperature), then a shallow long-run decline.
![Lap time vs tyre age](plots/01_laptime_vs_tyreage.png)

**Rolling pace by stint, split by rainfall** — rain costs ~3–5s/lap, a bigger effect than tyre age alone.
![Rolling pace by stint](plots/02_rolling_pace_by_stint.png)

**Track conditions over the race** — temperature and a prolonged rain window, with mass pit-stop waves marked.
![Weather over race](plots/03_weather_over_race.png)

**Diagnostic: weather feature vs. lap number** — the check that surfaced the `pressure_hpa` confound.
![Weather time-proxy check](plots/weather_time_proxy_check.png)

**Predicted vs. actual lap time, held-out stint tails** — baseline vs. main model.
![Predicted vs actual](plots/04_predicted_vs_actual.png)

## 🛠️ Methodology (PACE Framework)

**Plan** — Quantify tyre degradation's effect on lap time, controlling for weather and race-progression confounds; test whether a leakage-safe model beats a tyre-age-only baseline.

**Analyze** — EDA on lap time vs. tyre age, rolling pace by stint (with a rain split), and session weather trends; a targeted diagnostic check for time-proxy confounds in the weather features.

**Construct** — Time-aware train/test split (last 20% of laps per driver-stint held out, not a random split, to avoid leaking future laps into training); `HistGradientBoostingRegressor` on a leakage-safe feature set (`lap_number` excluded); a comparison model with autoregressive pace features removed to isolate tyre age's standalone signal.

**Execute** — Permutation importance on both model variants, predicted-vs-actual evaluation on held-out stint tails, and a confound diagnostic that reframes one of the model's top features as an artifact rather than a genuine effect.

## 🧰 Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (`HistGradientBoostingRegressor`, permutation importance) · `matplotlib` · `FastF1` (data source)

> **Note:** LightGBM/XGBoost weren't installable in the analysis environment (no internet access), so `HistGradientBoostingRegressor` was used instead — same histogram-based gradient-boosting family, with native NaN/categorical handling that avoids an imputation step for the 41 first-of-stint laps with no lag/rolling-pace value yet.

## 📁 Repo Structure

```
├── F1_SaoPaulo2024_Tyre_Degradation_Analysis.ipynb   # full analysis notebook (EDA + modeling)
├── 01_eda.py                                          # EDA script
├── 02_modeling.py                                     # modeling script
├── plots/
│   ├── 01_laptime_vs_tyreage.png
│   ├── 02_rolling_pace_by_stint.png
│   ├── 03_weather_over_race.png
│   ├── 04_predicted_vs_actual.png
│   └── weather_time_proxy_check.png
├── feature_importance.csv                             # permutation importance, main model
├── feature_importance_noAR.csv                        # permutation importance, no-AR model
├── model_summary.csv                                  # MAE/RMSE comparison table
└── README.md
```

## ▶️ Running This Project

```bash
pip install pandas numpy scikit-learn matplotlib fastf1
```

Pull lap and weather data for 2024 Round 21 (São Paulo GP) via `FastF1`, save as `laps_features.csv` and `2024_Round21_R_weather.csv` in the repo root, then run:

```bash
python 01_eda.py
python 02_modeling.py
```

or open `F1_SaoPaulo2024_Tyre_Degradation_Analysis.ipynb` directly.

## ⚠️ Limitations & Next Steps

This is a **single-race analysis** — tyre age and race elapsed time are structurally entangled within one race, which is exactly what the weather-diagnostic surfaced. Priority next steps:

1. **Break the single-race confound** — pull 2–3 more races (including a dry, high-degradation one) so tyre age can vary independently of any one race's time clock.
2. **Dry-vs-wet compound comparison** — test whether degradation rate differs by compound, once a dry race is available.
3. **Use unused telemetry** — cornering-speed/throttle decay as a physical proxy for tyre grip loss, decoupled from race clock.
4. **De-trend against session time** — add `lap_number` as an explicit control and look at tyre age's residual importance.
5. **Fix circular encoding** — convert `wind_direction_deg` to sin/cos components.
6. **Cross-race validation** — train on 2–3 races, test on a fully held-out race.
7. **Sequence modeling** — an LSTM or per-stint ARIMA becomes viable with more data volume.
8. **Package for reproducibility** — `requirements.txt`, clean commit history, headline confound finding up front.

---

*Part of an ongoing data science portfolio. Feedback welcome via issues or pull requests.*
