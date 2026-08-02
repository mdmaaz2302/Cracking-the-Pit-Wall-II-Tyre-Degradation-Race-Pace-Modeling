"""
2024 Round 21 (São Paulo GP) — Morning EDA
1. lap_time_s vs tyre_age_laps, colored by driver/stint
2. rolling_pace_3_s trend across stints (lap_in_stint)
3. track_temp_c / rainfall over the race
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

pd.set_option('display.width', 200)
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10

df = pd.read_csv('laps_features.csv')
weather = pd.read_csv('2024_Round21_R_weather.csv')
weather['session_s'] = pd.to_timedelta(weather['Time']).dt.total_seconds()

# a couple of derived flags used purely for *visual* de-emphasis in EDA
# (NOT used in modeling — see 02_modeling.py for the actual feature set)
df['first_lap_of_stint'] = df['lap_in_stint'] == 1
df['normal_lap'] = ~(df['first_lap_of_stint'] | df['has_yellow_flag'])

# team -> hex color lookup (one color per team, from the merged team_color col)
team_colors = df.drop_duplicates('team').set_index('team')['team_color'].to_dict()
team_colors = {k: f'#{v}' if not str(v).startswith('#') else v for k, v in team_colors.items()}

# =========================================================
# PLOT 1 — lap_time_s vs tyre_age_laps, colored by driver/stint
# =========================================================
fig, ax = plt.subplots(figsize=(13, 7))

for (drv, stint), g in df.groupby(['driver', 'stint']):
    g = g.sort_values('tyre_age_laps')
    team = g['team'].iloc[0]
    color = team_colors.get(team, '#888888')
    normal = g[g['normal_lap']]
    flagged = g[~g['normal_lap']]
    ax.plot(normal['tyre_age_laps'], normal['lap_time_s'], '-', color=color,
             alpha=0.35, linewidth=1)
    ax.scatter(normal['tyre_age_laps'], normal['lap_time_s'], color=color,
                s=10, alpha=0.5, zorder=3)
    # yellow-flag / first-lap-of-stint points shown hollow/faint so they don't
    # visually masquerade as tyre-wear signal
    ax.scatter(flagged['tyre_age_laps'], flagged['lap_time_s'], facecolors='none',
                edgecolors=color, s=18, alpha=0.4, linewidths=0.8, zorder=2)

# aggregate degradation trend (median lap time per tyre-age bucket), normal laps only
clean = df[df['normal_lap']]
trend_n = clean.groupby('tyre_age_laps')['lap_time_s'].size()
trend = clean.groupby('tyre_age_laps')['lap_time_s'].median()
# same n>=5 support rule already used in Plot 2 below — without it, a single-lap
# bucket (tyre_age_laps==4 is one lap: ZHO, lap 35, stint 5/lap_in_stint 2, 95.0s,
# caught up in the lap-34/35 mass-pitstop traffic) makes the median line spike to
# ~95s purely from n=1 noise, not a degradation signal
trend_valid = trend_n[trend_n >= 5].index
trend = trend.loc[trend_valid]
ax.plot(trend.index, trend.values, color='black', linewidth=2.5, label='Median (clean laps, n≥5)', zorder=5)

ax.set_ylim(80, 95)  # clip the y-axis so yellow-flag/out-lap spikes don't crush the scale
ax.set_xlabel('Tyre age (laps)')
ax.set_ylabel('Lap time (s)')
ax.set_title('Lap time vs tyre age — colored by team, one line per driver-stint\n'
              'Hollow markers = yellow-flag or first-lap-of-stint laps (excluded from the black trend line, which also requires n≥5 laps/bucket)')
handles = [mpatches.Patch(color=c, label=t) for t, c in sorted(team_colors.items())]
ax.legend(handles=handles + [plt.Line2D([0], [0], color='black', linewidth=2.5, label='Median (clean laps)')],
           bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8, ncol=1)
plt.tight_layout()
plt.savefig('plots/01_laptime_vs_tyreage.png', dpi=130, bbox_inches='tight')
plt.close()

# =========================================================
# PLOT 2 — rolling_pace_3_s trend across stints (by lap_in_stint)
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (a) overall trend, clean laps only
clean_rp = df[df['normal_lap'] & df['rolling_pace_3_s'].notna()]
grp = clean_rp.groupby('lap_in_stint')['rolling_pace_3_s']
med = grp.median()
q25 = grp.quantile(0.25)
q75 = grp.quantile(0.75)
n = grp.size()
valid = n[n >= 5].index  # only plot buckets with enough support
axes[0].fill_between(q25.loc[valid].index, q25.loc[valid], q75.loc[valid], color='steelblue', alpha=0.25)
axes[0].plot(med.loc[valid].index, med.loc[valid], color='steelblue', linewidth=2)
axes[0].set_xlabel('Lap in stint')
axes[0].set_ylabel('Rolling 3-lap pace (s)')
axes[0].set_title('Field median rolling pace vs lap-in-stint\n(shaded = IQR, buckets with n≥5 driver-stints only)')

# (b) same, split by rainfall to see whether the trend is really tyre-age or rain-driven
for rain_val, color, label in [(True, 'navy', 'Raining'), (False, 'orange', 'Not raining')]:
    sub = clean_rp[clean_rp['rainfall'] == rain_val]
    g2 = sub.groupby('lap_in_stint')['rolling_pace_3_s']
    m2 = g2.median()
    n2 = g2.size()
    v2 = n2[n2 >= 5].index
    axes[1].plot(m2.loc[v2].index, m2.loc[v2], color=color, linewidth=2, label=f'{label} (n={n2.loc[v2].sum()} laps)')
axes[1].set_xlabel('Lap in stint')
axes[1].set_ylabel('Rolling 3-lap pace (s)')
axes[1].set_title('Same, split by rainfall')
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig('plots/02_rolling_pace_by_stint.png', dpi=130, bbox_inches='tight')
plt.close()

# correlation for the writeup
corr_tyreage = clean['tyre_age_laps'].corr(clean['lap_time_s'])
corr_lapinstint_rp = clean_rp['lap_in_stint'].corr(clean_rp['rolling_pace_3_s'])
print(f"[clean laps only] corr(tyre_age_laps, lap_time_s)        = {corr_tyreage:.3f}")
print(f"[clean laps only] corr(lap_in_stint, rolling_pace_3_s)   = {corr_lapinstint_rp:.3f}")

# =========================================================
# PLOT 3 — track_temp_c / rainfall over the race
# =========================================================
fig, ax1 = plt.subplots(figsize=(13, 5))

ax1.plot(weather['session_s'] / 60, weather['TrackTemp'], color='firebrick', linewidth=1.8, label='Track temp (°C)')
ax1.set_xlabel('Session time (minutes)')
ax1.set_ylabel('Track temperature (°C)', color='firebrick')
ax1.tick_params(axis='y', labelcolor='firebrick')

# shade rain periods
rain = weather['Rainfall'].astype(bool).values
t = (weather['session_s'] / 60).values
in_rain = False
start = None
for i in range(len(rain)):
    if rain[i] and not in_rain:
        start = t[i]
        in_rain = True
    if in_rain and (not rain[i] or i == len(rain) - 1):
        end = t[i]
        ax1.axvspan(start, end, color='steelblue', alpha=0.15)
        in_rain = False

# mark the mass-pit-stop laps found in EDA (lap 2 restart, lap 29 & 34 stops)
for ln, lbl in [(29, 'lap 29 pit wave'), (34, 'lap 34 pit wave')]:
    row = df.loc[df['lap_number'] == ln, 'lap_completion_session_s']
    if len(row):
        xm = row.median() / 60
        ax1.axvline(xm, color='gray', linestyle='--', linewidth=1)
        ax1.text(xm, ax1.get_ylim()[1] * 0.98, lbl, rotation=90, va='top', ha='right', fontsize=8, color='gray')

ax1.set_title('Track temperature over the race (blue shading = rain reported)\ndashed lines = mass pit-stop laps identified in EDA')
plt.tight_layout()
plt.savefig('plots/03_weather_over_race.png', dpi=130, bbox_inches='tight')
plt.close()

# =========================================================
# PLOT 4 — diagnostic: is pressure_hpa / wind_direction_deg secretly a
# proxy for "how far into the race are we", rather than a real weather effect?
# Motivated by 02_modeling.py's permutation importance: pressure_hpa and
# wind_direction_deg rank 2nd/4th, ahead of track_temp_c, which is suspicious
# since lap_number itself is deliberately excluded from the feature set.
# =========================================================
by_lap = df.groupby('lap_number')[['pressure_hpa', 'wind_direction_deg']].median()
corr_p = df['lap_number'].corr(df['pressure_hpa'])
corr_w = df['lap_number'].corr(df['wind_direction_deg'])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(by_lap.index, by_lap['pressure_hpa'], color='darkslategray', linewidth=1.8)
axes[0].set_xlabel('Lap number')
axes[0].set_ylabel('Pressure (hPa)')
axes[0].set_title(f'pressure_hpa vs lap_number  (corr = {corr_p:.2f})\n'
                    'near-monotonic decline ⇒ acts as a race-progression clock')

axes[1].scatter(df['lap_number'], df['wind_direction_deg'], s=8, alpha=0.3, color='teal')
axes[1].set_xlabel('Lap number')
axes[1].set_ylabel('Wind direction (deg)')
axes[1].set_title(f'wind_direction_deg vs lap_number  (corr = {corr_w:.2f})\n'
                    'no monotonic trend — importance likely NOT a time-proxy effect\n'
                    '(circular 0-360° encoding is a more likely cause; consider sin/cos)')

plt.tight_layout()
plt.savefig('plots/weather_time_proxy_check.png', dpi=130, bbox_inches='tight')
plt.close()

print(f"\n[diagnostic] corr(lap_number, pressure_hpa)       = {corr_p:.3f}")
print(f"[diagnostic] corr(lap_number, wind_direction_deg) = {corr_w:.3f}")
print("Saved: plots/weather_time_proxy_check.png")

print("Saved: plots/01_laptime_vs_tyreage.png, plots/02_rolling_pace_by_stint.png, plots/03_weather_over_race.png")
