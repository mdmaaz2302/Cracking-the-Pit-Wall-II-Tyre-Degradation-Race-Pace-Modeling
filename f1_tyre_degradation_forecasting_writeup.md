# F1 Race Pace Forecasting: Tyre Age, Weather, and the Limits of a Single Race

**2024 São Paulo GP (Round 21) — PACE Framework**

---

## Plan

**Goal:** forecast a driver's next-lap pace during a race using tyre age, recent form, and weather — filling a time-series forecasting gap in a portfolio previously built on classification models (churn, claim detection, DNF prediction).

**Question:** how much of race-pace variation can be explained by tyre degradation specifically, versus other factors that change over the course of a race?

**Data:** FastF1 exports for the 2024 São Paulo GP — lap times, sector times, tyre compound/age, stint structure, weather (air/track temp, rainfall, pressure, wind), and per-lap telemetry aggregates. 943 clean racing laps across 18 drivers after removing pit laps, Safety Car/VSC laps, and the red-flag-affected opening lap (this race was red-flagged on lap 1 after Stroll's crash).

**Context that shapes everything below:** this was a fully wet race. 942 of 943 clean laps were on Intermediates; only one lap survived cleaning on Wets. That rules out any compound-comparison analysis (Soft vs Medium vs Hard degradation) — the entire dataset is effectively a single-compound, rain-affected race.

---

## Analyze

**Lap time vs. tyre age** shows a clear downward trend — median pace drops from ~87s to ~82s as tyre age increases from 2 to 40 laps. At face value this looks like textbook tyre degradation (tyres improve, not degrade, in this case — more on why below).

**Splitting by rainfall** shows the trend holds *within* both raining and non-raining laps, which is reassuring — it's not purely a "the track dried out" artifact. But it doesn't fully rule out confounding either, because rain intensity itself varies continuously rather than being a clean binary.

**The core finding, and the one that shaped the rest of the analysis:** in a single race, everything that happens over time is entangled. Track temperature, atmospheric pressure, and tyre age all move together because they're all functions of "how far into the race are we." A diagnostic check found `pressure_hpa` correlates **-0.97** with lap number — it's a near-perfect race-progression clock, not a standalone weather signal. That means any model trained on this one race will struggle to credit "tyre wear" separately from "everything else that happens to trend with time in this specific race."

---

## Construct

Two models were built, deliberately compared against each other to isolate this confound:

1. **Full model** (lag pace + rolling pace + tyre age + compound + weather) — `HistGradientBoostingRegressor` (LightGBM/XGBoost were unavailable in the build environment; this is a comparable histogram-based gradient boosting method with native NaN/categorical support).
2. **No-autoregression model** (tyre age + compound + weather only, no recent-lap-time features) — built specifically to see how much standalone signal tyre age carries once it isn't competing with recent-pace features that already encode most of the same trend.

Both used a **time-aware split**: the last 20% of laps within each driver-stint held out as test data, rather than a random split — a random split would leak future laps into training and inflate performance.

Baseline: pooled linear regression, `lap_time ~ tyre_age`, plus a driver-fixed-effects variant.

---

## Execute

| Model | MAE (s) | RMSE (s) |
|---|---|---|
| Baseline: pooled tyre age | 2.47 | 4.12 |
| Baseline + driver fixed effects | 2.48 | 4.19 |
| **Full GBM (lag + rolling + tyre age + weather)** | **1.16** | **2.45** |
| No-AR GBM (tyre age + weather only) | 1.38 | 2.74 |

**Both GBM models comfortably beat the baseline** (1.16–1.38s vs 2.47s MAE), showing the feature set is genuinely informative for next-lap pace forecasting.

**Feature importance tells the more interesting story.** In the full model, `tyre_age_laps` and `compound` carry ~zero standalone importance — `lap_time_lag1_s` and `rolling_pace_3_s` dominate, because recent pace already encodes most of what tyre age would predict. When those autoregressive features are removed, `tyre_age_laps` importance rises to 0.18 (3rd overall) — confirming tyre age *does* carry real signal, it was just being outcompeted by a stronger correlated predictor.

But even that 0.18 is likely an underestimate: `pressure_hpa` (0.37) and to a lesser extent `track_temp_c` (0.17) are themselves acting as race-progression proxies in this single-race dataset, silently absorbing variance that "tyre age" would otherwise get credit for.

### Honest conclusion

This project delivers a working next-lap pace forecasting model (1.16s MAE, a 53% improvement over a naive tyre-age-only baseline) that is genuinely useful for race strategy purposes. It does **not** cleanly isolate "tyre degradation" as a standalone physical effect — and no single-race dataset can, since tyre age is structurally confounded with every other time-trending factor in one race (track drying, rubbering-in, weather drift).

### Limitations & future work

- Single wet race — no compound comparison possible, no dry-tyre degradation data
- Tyre age is confounded with session time; disentangling requires multiple races/sessions where tyre age resets independently of the clock (via undercuts, safety cars, multi-stop strategies)
- `wind_direction_deg`'s importance (0.32 in the no-AR model) should be treated cautiously — it's a 0-360° circular variable used without sin/cos encoding, which can produce spurious importance at the wrap boundary
- Extending to 3-4 races across different degradation profiles (high-deg dry tracks like Bahrain vs. low-deg tracks like Monaco) would let tyre age vary independently of any single race's time trend, and is the natural next step

---

**Tools:** Python, pandas, scikit-learn (`HistGradientBoostingRegressor`), FastF1, matplotlib
