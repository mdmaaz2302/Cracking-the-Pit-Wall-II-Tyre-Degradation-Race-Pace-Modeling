"""
2024 Round 21 (São Paulo GP) — Afternoon Modeling
4. Baseline: lap_time_s ~ tyre_age_laps (pooled AND with driver fixed effects)
5. Main model: gradient boosting on the leakage-safe feature set
6. Time-aware split: hold out the tail of each stint (not random)
7. Evaluate: MAE / RMSE, compare to baseline

NOTE ON TOOLING: this sandbox has no internet access, so LightGBM/XGBoost can't be
pip-installed. Using sklearn's HistGradientBoostingRegressor instead — same family
(histogram-based gradient boosting) and, usefully here, it handles NaNs and
categoricals natively, so no imputation step is needed for the 41 first-of-stint
laps that have no lag/rolling features yet.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option('display.width', 200)
rng = np.random.RandomState(42)

df = pd.read_csv('laps_features.csv')

# =========================================================
# STEP 6 — time-aware split: hold out the LAST 20% of laps of each
# (driver, stint), not a random split. Stints shorter than 5 clean laps
# go entirely to train (too short to safely carve off a tail).
# =========================================================
def split_group(g):
    g = g.sort_values('lap_in_stint')
    n = len(g)
    if n < 5:
        return pd.Series('train', index=g.index)
    n_test = max(1, round(n * 0.2))
    labels = ['train'] * (n - n_test) + ['test'] * n_test
    return pd.Series(labels, index=g.index)

df['split'] = df.groupby(['driver', 'stint'], group_keys=False).apply(split_group)
print(df['split'].value_counts())
print(f"driver-stints contributing a test tail: "
      f"{df.loc[df['split']=='test', ['driver','stint']].drop_duplicates().shape[0]} of "
      f"{df[['driver','stint']].drop_duplicates().shape[0]}")

train, test = df[df['split'] == 'train'].copy(), df[df['split'] == 'test'].copy()

# =========================================================
# STEP 4 — baseline linear regression: lap_time_s ~ tyre_age_laps
# =========================================================
def eval_preds(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    print(f"{label:45s} MAE={mae:6.3f}s   RMSE={rmse:6.3f}s")
    return mae, rmse

print("\n--- Baseline A: pooled, lap_time_s ~ tyre_age_laps ---")
lr_pooled = LinearRegression().fit(train[['tyre_age_laps']], train['lap_time_s'])
print(f"coef={lr_pooled.coef_[0]:.4f} s/lap, intercept={lr_pooled.intercept_:.2f}s, "
      f"R2(train)={lr_pooled.score(train[['tyre_age_laps']], train['lap_time_s']):.3f}")
pred_pooled = lr_pooled.predict(test[['tyre_age_laps']])
mae_a, rmse_a = eval_preds(test['lap_time_s'], pred_pooled, "Baseline A (pooled)")

print("\n--- Baseline B: + driver fixed effects, lap_time_s ~ tyre_age_laps + C(driver) ---")
driver_dummies_train = pd.get_dummies(train['driver'], prefix='drv', drop_first=True)
driver_dummies_test = pd.get_dummies(test['driver'], prefix='drv', drop_first=True)
driver_dummies_test = driver_dummies_test.reindex(columns=driver_dummies_train.columns, fill_value=0)
X_train_fe = pd.concat([train[['tyre_age_laps']], driver_dummies_train], axis=1)
X_test_fe = pd.concat([test[['tyre_age_laps']], driver_dummies_test], axis=1)
lr_fe = LinearRegression().fit(X_train_fe, train['lap_time_s'])
print(f"tyre_age_laps coef={lr_fe.coef_[0]:.4f} s/lap, "
      f"R2(train)={lr_fe.score(X_train_fe, train['lap_time_s']):.3f}")
pred_fe = lr_fe.predict(X_test_fe)
mae_b, rmse_b = eval_preds(test['lap_time_s'], pred_fe, "Baseline B (+ driver fixed effects)")

# =========================================================
# STEP 5 — main model: HistGradientBoostingRegressor on the leakage-safe
# feature set from laps_features_notes.md
# =========================================================
feature_cols = [
    'lap_time_lag1_s', 'rolling_pace_3_s', 'tyre_age_laps', 'lap_in_stint', 'compound',
    'air_temp_c', 'humidity_pct', 'pressure_hpa', 'rainfall', 'track_temp_c',
    'wind_direction_deg', 'wind_speed_ms',
]
X_train = train[feature_cols].copy()
X_test = test[feature_cols].copy()
for X in (X_train, X_test):
    X['compound'] = X['compound'].astype('category')
    X['rainfall'] = X['rainfall'].astype(int)

gbm = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.05, max_depth=4,
    categorical_features='from_dtype', random_state=42,
)
gbm.fit(X_train, train['lap_time_s'])
pred_gbm = gbm.predict(X_test)
print("\n--- Main model: HistGradientBoostingRegressor ---")
mae_c, rmse_c = eval_preds(test['lap_time_s'], pred_gbm, "Main model (GBM)")

# =========================================================
# STEP 5b — same GBM, WITHOUT lap_time_lag1_s / rolling_pace_3_s. These two
# autoregressive features encode "how fast has this driver been going
# recently", which already captures most of what tyre degradation would
# predict. Dropping them isolates how much standalone signal tyre_age_laps
# actually carries once it isn't competing with a much stronger, correlated
# predictor for the same variance.
# =========================================================
feature_cols_noAR = ['tyre_age_laps', 'lap_in_stint', 'compound',
                      'air_temp_c', 'humidity_pct', 'pressure_hpa', 'rainfall',
                      'track_temp_c', 'wind_direction_deg', 'wind_speed_ms']
X_train_noAR = train[feature_cols_noAR].copy()
X_test_noAR = test[feature_cols_noAR].copy()
for X in (X_train_noAR, X_test_noAR):
    X['compound'] = X['compound'].astype('category')
    X['rainfall'] = X['rainfall'].astype(int)

gbm_noAR = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.05, max_depth=4,
    categorical_features='from_dtype', random_state=42,
)
gbm_noAR.fit(X_train_noAR, train['lap_time_s'])
pred_noAR = gbm_noAR.predict(X_test_noAR)
print("\n--- Comparison model: GBM WITHOUT lag1/rolling_pace (tyre_age + weather only) ---")
mae_d, rmse_d = eval_preds(test['lap_time_s'], pred_noAR, "No-AR model (tyre_age + weather)")

# =========================================================
# STEP 7 — comparison table + feature importance (permutation)
# =========================================================
print("\n=== Summary: test-set MAE / RMSE ===")
summary = pd.DataFrame({
    'model': ['Baseline A: pooled tyre_age', 'Baseline B: + driver FE', 'Main model: GBM',
              'Comparison: GBM w/o lag1+rolling_pace'],
    'MAE_s': [mae_a, mae_b, mae_c, mae_d],
    'RMSE_s': [rmse_a, rmse_b, rmse_c, rmse_d],
})
print(summary.to_string(index=False))

from sklearn.inspection import permutation_importance

pi_noAR = permutation_importance(gbm_noAR, X_test_noAR, test['lap_time_s'], n_repeats=20,
                                   random_state=42, scoring='neg_mean_absolute_error')
imp_noAR = pd.Series(pi_noAR.importances_mean, index=feature_cols_noAR).sort_values(ascending=False)
imp_noAR.to_csv('feature_importance_noAR.csv', header=['importance_mae_increase_s'])
print("\n=== Permutation importance, no-AR model (tyre_age_laps freed from competing with lag/rolling pace) ===")
print(imp_noAR.to_string())
pi = permutation_importance(gbm, X_test, test['lap_time_s'], n_repeats=20,
                              random_state=42, scoring='neg_mean_absolute_error')
imp = pd.Series(pi.importances_mean, index=feature_cols).sort_values(ascending=False)
print("\n=== Permutation importance (mean increase in MAE when shuffled, seconds) ===")
print(imp.to_string())

summary.to_csv('model_summary.csv', index=False)
imp.to_csv('feature_importance.csv', header=['importance_mae_increase_s'])

# =========================================================
# results plot: predicted vs actual on the held-out tails
# =========================================================
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
lims = (test['lap_time_s'].min() - 1, min(test['lap_time_s'].max() + 1, 100))

for ax, pred, mae, rmse, title in [
    (axes[0], pred_pooled, mae_a, rmse_a, 'Baseline A: pooled tyre_age_laps'),
    (axes[1], pred_gbm, mae_c, rmse_c, 'Main model: GBM (leakage-safe features)'),
]:
    ax.scatter(test['lap_time_s'], pred, s=14, alpha=0.5, color='steelblue')
    ax.plot(lims, lims, 'k--', linewidth=1, label='y = x')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel('Actual lap time (s)')
    ax.set_title(f'{title}\nMAE={mae:.2f}s, RMSE={rmse:.2f}s (test tails, n={len(test)})')
axes[0].set_ylabel('Predicted lap time (s)')
plt.tight_layout()
plt.savefig('plots/04_predicted_vs_actual.png', dpi=130, bbox_inches='tight')
plt.close()
print("\nSaved: plots/04_predicted_vs_actual.png")
