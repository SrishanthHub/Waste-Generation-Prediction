"""
Step 1: Generate Urban Waste Dataset
Simulates realistic urban waste patterns with seasonal, weather, and demographic features.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

# ─── Date Range ───────────────────────────────────────────────────────────────
dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")
n = len(dates)

# ─── Calendar Features ────────────────────────────────────────────────────────
day_of_week  = dates.dayofweek            # 0=Mon … 6=Sun
month        = dates.month
day_of_year  = dates.dayofyear
is_weekend   = (day_of_week >= 5).astype(int)
is_holiday   = ((month == 12) & (dates.day.isin([25, 26])) |
                (month == 1)  & (dates.day == 1)  |
                (month == 8)  & (dates.day == 15)).astype(int)
week_of_year = dates.isocalendar().week.astype(int)

# ─── Weather Features ─────────────────────────────────────────────────────────
temperature  = 22 + 12 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 3, n)
rainfall     = np.abs(np.random.normal(2, 5, n))                   # mm/day
humidity     = 60 + 20 * np.sin(2 * np.pi * day_of_year / 365 + 1) + np.random.normal(0, 5, n)
humidity     = np.clip(humidity, 20, 100)

# ─── Population / Urban Features ─────────────────────────────────────────────
population_density = np.random.choice(
    [2000, 5000, 8000, 12000, 18000],
    size=n, p=[0.10, 0.25, 0.30, 0.25, 0.10]
)
commercial_activity_index = (
    0.5 + 0.3 * is_weekend +
    0.2 * np.random.normal(0, 1, n)
)
commercial_activity_index = np.clip(commercial_activity_index, 0, 1)

num_collection_trucks = np.random.randint(10, 50, n)
recycling_program     = np.random.choice([0, 1], size=n, p=[0.4, 0.6])

# ─── Event Features ───────────────────────────────────────────────────────────
special_event      = (np.random.random(n) < 0.05).astype(int)  # 5% days
market_day         = (day_of_week == 6).astype(int)            # Sunday market
construction_waste = (np.random.random(n) < 0.10).astype(int)

# ─── Target: Daily Waste Volume (tonnes) ─────────────────────────────────────
base_waste = (
    120
    + 0.003 * population_density
    + 30  * is_weekend
    + 50  * is_holiday
    + 40  * special_event
    + 20  * market_day
    + 0.5 * temperature
    - 0.3 * rainfall
    + 0.2 * humidity
    + 15  * construction_waste
    - 10  * recycling_program
    + 5   * commercial_activity_index * 10
    + np.random.normal(0, 15, n)       # noise
)
base_waste = np.clip(base_waste, 50, 600)

# ─── Assemble DataFrame ───────────────────────────────────────────────────────
df = pd.DataFrame({
    "date":                     dates,
    "day_of_week":              day_of_week,
    "month":                    month,
    "day_of_year":              day_of_year,
    "week_of_year":             week_of_year,
    "is_weekend":               is_weekend,
    "is_holiday":               is_holiday,
    "temperature_celsius":      temperature.round(2),
    "rainfall_mm":              rainfall.round(2),
    "humidity_percent":         humidity.round(2),
    "population_density":       population_density,
    "commercial_activity_index":commercial_activity_index.round(3),
    "num_collection_trucks":    num_collection_trucks,
    "recycling_program":        recycling_program,
    "special_event":            special_event,
    "market_day":               market_day,
    "construction_waste":       construction_waste,
    "waste_volume_tonnes":      base_waste.round(2),
})

df.to_csv("/home/claude/waste_project/urban_waste_dataset.csv", index=False)
print(f"✅ Dataset saved: {len(df):,} rows × {df.shape[1]} columns")
print(df.describe().to_string())
"""
Step 2: Exploratory Data Analysis + Feature Engineering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("/home/claude/waste_project/urban_waste_dataset.csv", parse_dates=["date"])

print("=" * 60)
print("STEP 2: EDA & FEATURE ENGINEERING")
print("=" * 60)
print(f"\nDataset shape: {df.shape}")
print(f"Date range:    {df['date'].min().date()} → {df['date'].max().date()}")
print(f"Missing vals:  {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
df_fe = df.copy()

# Lag features (previous days' waste)
for lag in [1, 3, 7, 14]:
    df_fe[f"waste_lag_{lag}"] = df_fe["waste_volume_tonnes"].shift(lag)

# Rolling statistics
df_fe["waste_rolling_7_mean"]  = df_fe["waste_volume_tonnes"].shift(1).rolling(7).mean()
df_fe["waste_rolling_7_std"]   = df_fe["waste_volume_tonnes"].shift(1).rolling(7).std()
df_fe["waste_rolling_30_mean"] = df_fe["waste_volume_tonnes"].shift(1).rolling(30).mean()

# Cyclical encoding for day/month (preserves circular nature)
df_fe["day_sin"]   = np.sin(2 * np.pi * df_fe["day_of_week"]  / 7)
df_fe["day_cos"]   = np.cos(2 * np.pi * df_fe["day_of_week"]  / 7)
df_fe["month_sin"] = np.sin(2 * np.pi * df_fe["month"]        / 12)
df_fe["month_cos"] = np.cos(2 * np.pi * df_fe["month"]        / 12)
df_fe["doy_sin"]   = np.sin(2 * np.pi * df_fe["day_of_year"]  / 365)
df_fe["doy_cos"]   = np.cos(2 * np.pi * df_fe["day_of_year"]  / 365)

# Interaction features
df_fe["temp_x_weekend"]      = df_fe["temperature_celsius"] * df_fe["is_weekend"]
df_fe["pop_x_commercial"]    = df_fe["population_density"]  * df_fe["commercial_activity_index"]
df_fe["event_or_holiday"]    = np.clip(df_fe["special_event"] + df_fe["is_holiday"], 0, 1)
df_fe["heat_humidity_index"] = (df_fe["temperature_celsius"] + df_fe["humidity_percent"]) / 2

# Drop rows with NaN from lags
df_fe.dropna(inplace=True)
df_fe.to_csv("/home/claude/waste_project/waste_features.csv", index=False)
print(f"\n✅ Feature-engineered dataset: {df_fe.shape[1]} columns, {len(df_fe):,} rows")

# ─────────────────────────────────────────────────────────────────────────────
# EDA Plots – 2×3 grid
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#0f1117")
gs = gridspec.GridSpec(3, 3, hspace=0.45, wspace=0.35)

ACCENT = ["#00d4ff", "#ff6b6b", "#51cf66", "#ffd43b", "#cc5de8", "#ff922b"]
BG     = "#0f1117"
PANEL  = "#1a1d2e"
TXT    = "#e0e0e0"

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(colors=TXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2d3050")
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)

# 1) Time series
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(df["date"], df["waste_volume_tonnes"], color=ACCENT[0], linewidth=0.6, alpha=0.7)
ax1.plot(df["date"], df["waste_volume_tonnes"].rolling(30).mean(), color=ACCENT[1],
         linewidth=2, label="30-day rolling mean")
style_ax(ax1, "Daily Waste Volume Over Time (tonnes)")
ax1.set_xlabel("Date"); ax1.set_ylabel("Tonnes")
ax1.legend(facecolor=PANEL, labelcolor=TXT, fontsize=9)

# 2) Distribution
ax2 = fig.add_subplot(gs[1, 0])
ax2.hist(df["waste_volume_tonnes"], bins=40, color=ACCENT[0], alpha=0.85, edgecolor="#0f1117")
style_ax(ax2, "Waste Volume Distribution")
ax2.set_xlabel("Tonnes"); ax2.set_ylabel("Frequency")

# 3) By day of week
ax3 = fig.add_subplot(gs[1, 1])
days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
means = [df[df["day_of_week"] == i]["waste_volume_tonnes"].mean() for i in range(7)]
bars  = ax3.bar(days, means, color=ACCENT[:7])
for bar, val in zip(bars, means):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{val:.0f}", ha="center", va="bottom", color=TXT, fontsize=7)
style_ax(ax3, "Avg Waste by Day of Week")
ax3.set_ylabel("Tonnes")

# 4) By month
ax4 = fig.add_subplot(gs[1, 2])
monthly = df.groupby("month")["waste_volume_tonnes"].mean()
ax4.plot(monthly.index, monthly.values, color=ACCENT[2], marker="o", linewidth=2)
ax4.fill_between(monthly.index, monthly.values, alpha=0.2, color=ACCENT[2])
style_ax(ax4, "Avg Waste by Month")
ax4.set_xlabel("Month"); ax4.set_ylabel("Tonnes")
ax4.set_xticks(range(1, 13))

# 5) Correlation heatmap
ax5 = fig.add_subplot(gs[2, :2])
cols_corr = ["waste_volume_tonnes", "temperature_celsius", "rainfall_mm",
             "humidity_percent", "population_density", "commercial_activity_index",
             "is_weekend", "is_holiday", "special_event", "recycling_program"]
corr = df[cols_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=True, fmt=".2f",
            linewidths=0.5, ax=ax5, annot_kws={"size": 7},
            cbar_kws={"shrink": 0.7})
style_ax(ax5, "Feature Correlation Heatmap")
ax5.tick_params(axis='x', rotation=30, labelsize=7)
ax5.tick_params(axis='y', rotation=0, labelsize=7)

# 6) Scatter: temperature vs waste
ax6 = fig.add_subplot(gs[2, 2])
sc = ax6.scatter(df["temperature_celsius"], df["waste_volume_tonnes"],
                 c=df["is_weekend"], cmap="coolwarm", alpha=0.4, s=6)
style_ax(ax6, "Temperature vs Waste\n(blue=weekday, red=weekend)")
ax6.set_xlabel("Temp (°C)"); ax6.set_ylabel("Tonnes")

# Title
fig.suptitle("Urban Waste Generation — Exploratory Data Analysis",
             color=TXT, fontsize=15, fontweight="bold", y=0.98)

plt.savefig("/home/claude/waste_project/eda_plots.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ EDA plots saved → eda_plots.png")
"""
Step 3: Regression Modeling — Train, Evaluate (RMSE), Compare Models
Models: Linear Regression, Random Forest, XGBoost, Gradient Boosting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, json
warnings.filterwarnings("ignore")

from sklearn.linear_model   import LinearRegression, Ridge, Lasso
from sklearn.ensemble       import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics        import mean_squared_error, mean_absolute_error, r2_score
from xgboost                import XGBRegressor
import joblib

# ─── Config ───────────────────────────────────────────────────────────────────
BG    = "#0f1117"; PANEL = "#1a1d2e"; TXT = "#e0e0e0"
ACCENT = ["#00d4ff","#ff6b6b","#51cf66","#ffd43b","#cc5de8","#ff922b"]

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(colors=TXT, labelsize=8)
    for spine in ax.spines.values(): spine.set_edgecolor("#2d3050")
    ax.xaxis.label.set_color(TXT); ax.yaxis.label.set_color(TXT)

# ─── Load Data ────────────────────────────────────────────────────────────────
df = pd.read_csv("/home/claude/waste_project/waste_features.csv", parse_dates=["date"])

FEATURE_COLS = [
    "day_of_week","month","day_of_year","week_of_year","is_weekend","is_holiday",
    "temperature_celsius","rainfall_mm","humidity_percent",
    "population_density","commercial_activity_index","num_collection_trucks",
    "recycling_program","special_event","market_day","construction_waste",
    "waste_lag_1","waste_lag_3","waste_lag_7","waste_lag_14",
    "waste_rolling_7_mean","waste_rolling_7_std","waste_rolling_30_mean",
    "day_sin","day_cos","month_sin","month_cos","doy_sin","doy_cos",
    "temp_x_weekend","pop_x_commercial","event_or_holiday","heat_humidity_index",
]
TARGET = "waste_volume_tonnes"

X = df[FEATURE_COLS].values
y = df[TARGET].values
dates = df["date"].values

# ─── Chronological Train/Test Split (80/20) ───────────────────────────────────
split_idx = int(len(X) * 0.80)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
dates_test = dates[split_idx:]

print(f"Train: {split_idx:,} samples  |  Test: {len(X_test):,} samples")

scaler   = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)
joblib.dump(scaler, "/home/claude/waste_project/scaler.pkl")

# ─── Define Models ────────────────────────────────────────────────────────────
models = {
    "Linear Regression":    (LinearRegression(),            Xs_train, Xs_test),
    "Ridge Regression":     (Ridge(alpha=1.0),              Xs_train, Xs_test),
    "Gradient Boosting":    (GradientBoostingRegressor(
                                n_estimators=200, learning_rate=0.05,
                                max_depth=5, random_state=42),   X_train, X_test),
    "Random Forest":        (RandomForestRegressor(
                                n_estimators=200, max_depth=12,
                                random_state=42, n_jobs=-1),      X_train, X_test),
    "XGBoost":              (XGBRegressor(
                                n_estimators=300, learning_rate=0.05,
                                max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, random_state=42,
                                verbosity=0),                     X_train, X_test),
}

# ─── Train & Evaluate ────────────────────────────────────────────────────────
results = {}
predictions = {}

print("\n" + "="*62)
print(f"{'Model':<22} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'MAPE%':>8}")
print("="*62)

for name, (model, Xtr, Xte) in models.items():
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae  = mean_absolute_error(y_test, pred)
    r2   = r2_score(y_test, pred)
    mape = np.mean(np.abs((y_test - pred) / y_test)) * 100

    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}
    predictions[name] = pred
    print(f"{name:<22} {rmse:>8.2f} {mae:>8.2f} {r2:>8.4f} {mape:>7.2f}%")

print("="*62)

# Save best model (XGBoost typically wins)
best_name = min(results, key=lambda k: results[k]["RMSE"])
best_model = models[best_name][0]
joblib.dump(best_model, "/home/claude/waste_project/best_model.pkl")
print(f"\n🏆 Best model: {best_name}  (RMSE={results[best_name]['RMSE']:.2f})")

# Save results
with open("/home/claude/waste_project/model_results.json", "w") as f:
    json.dump(results, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(3, 2, hspace=0.45, wspace=0.3)

# 1) RMSE bar chart
ax1 = fig.add_subplot(gs[0, 0])
names = list(results.keys())
rmses = [results[n]["RMSE"] for n in names]
colors = [ACCENT[2] if n == best_name else ACCENT[0] for n in names]
bars = ax1.bar(names, rmses, color=colors)
for b, v in zip(bars, rmses):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
             f"{v:.2f}", ha="center", va="bottom", color=TXT, fontsize=8)
style_ax(ax1, "RMSE Comparison (lower = better)")
ax1.set_ylabel("RMSE (tonnes)")
ax1.tick_params(axis='x', rotation=15)

# 2) R² bar chart
ax2 = fig.add_subplot(gs[0, 1])
r2s = [results[n]["R2"] for n in names]
ax2.bar(names, r2s, color=[ACCENT[3] if n == best_name else ACCENT[4] for n in names])
style_ax(ax2, "R² Score Comparison (higher = better)")
ax2.set_ylabel("R² Score")
ax2.tick_params(axis='x', rotation=15)
ax2.set_ylim(0, 1.05)

# 3) Best model: Actual vs Predicted
ax3 = fig.add_subplot(gs[1, :])
best_pred = predictions[best_name]
ax3.plot(dates_test, y_test,      color=ACCENT[0], linewidth=0.8, label="Actual",    alpha=0.8)
ax3.plot(dates_test, best_pred,   color=ACCENT[1], linewidth=0.8, label="Predicted", alpha=0.8)
style_ax(ax3, f"{best_name} — Actual vs Predicted (Test Set)")
ax3.set_xlabel("Date"); ax3.set_ylabel("Waste Volume (tonnes)")
ax3.legend(facecolor=PANEL, labelcolor=TXT, fontsize=9)

# 4) Residuals
ax4 = fig.add_subplot(gs[2, 0])
residuals = y_test - best_pred
ax4.scatter(best_pred, residuals, alpha=0.4, s=8, color=ACCENT[0])
ax4.axhline(0, color=ACCENT[1], linewidth=1.5)
style_ax(ax4, "Residual Plot")
ax4.set_xlabel("Predicted"); ax4.set_ylabel("Residuals")

# 5) Scatter: actual vs predicted
ax5 = fig.add_subplot(gs[2, 1])
mn, mx = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
ax5.scatter(y_test, best_pred, alpha=0.3, s=8, color=ACCENT[2])
ax5.plot([mn, mx], [mn, mx], color=ACCENT[1], linewidth=1.5, label="Perfect fit")
style_ax(ax5, "Actual vs Predicted (Scatter)")
ax5.set_xlabel("Actual"); ax5.set_ylabel("Predicted")
ax5.legend(facecolor=PANEL, labelcolor=TXT, fontsize=9)

fig.suptitle(f"Waste Generation — Model Evaluation  |  Best: {best_name}  "
             f"(R²={results[best_name]['R2']:.4f}, RMSE={results[best_name]['RMSE']:.2f})",
             color=TXT, fontsize=13, fontweight="bold")

plt.savefig("/home/claude/waste_project/model_evaluation.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Model evaluation plots saved → model_evaluation.png")
"""
Step 4: Feature Importance + Future Prediction Dashboard
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings, json
warnings.filterwarnings("ignore")

from sklearn.ensemble       import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics        import mean_squared_error, mean_absolute_error, r2_score
import joblib

BG = "#0f1117"; PANEL = "#1a1d2e"; TXT = "#e0e0e0"
ACCENT = ["#00d4ff","#ff6b6b","#51cf66","#ffd43b","#cc5de8","#ff922b"]

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=10, fontweight="bold", pad=8)
    ax.tick_params(colors=TXT, labelsize=8)
    for spine in ax.spines.values(): spine.set_edgecolor("#2d3050")
    ax.xaxis.label.set_color(TXT); ax.yaxis.label.set_color(TXT)

# ─── Data ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("/home/claude/waste_project/waste_features.csv", parse_dates=["date"])

FEATURE_COLS = [
    "day_of_week","month","day_of_year","week_of_year","is_weekend","is_holiday",
    "temperature_celsius","rainfall_mm","humidity_percent",
    "population_density","commercial_activity_index","num_collection_trucks",
    "recycling_program","special_event","market_day","construction_waste",
    "waste_lag_1","waste_lag_3","waste_lag_7","waste_lag_14",
    "waste_rolling_7_mean","waste_rolling_7_std","waste_rolling_30_mean",
    "day_sin","day_cos","month_sin","month_cos","doy_sin","doy_cos",
    "temp_x_weekend","pop_x_commercial","event_or_holiday","heat_humidity_index",
]
TARGET = "waste_volume_tonnes"
X = df[FEATURE_COLS].values
y = df[TARGET].values

split_idx = int(len(X) * 0.80)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# ─── Train RF for feature importance (RF gives native importances) ────────────
rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

importances = rf.feature_importances_
feat_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances})
feat_df = feat_df.sort_values("importance", ascending=False).head(20)

# ─── 30-day forecast (walk-forward with last row as seed) ─────────────────────
# Naive approach: extend the dataset forward by 30 days using rolling averages
last_row  = df.iloc[-1]
last_waste = df["waste_volume_tonnes"].values

future_preds = []
last_14 = list(last_waste[-14:])   # buffer for lag generation

for i in range(1, 31):
    future_date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i-1)
    doy  = future_date.timetuple().tm_yday
    mon  = future_date.month
    dow  = future_date.dayofweek
    woy  = future_date.isocalendar()[1]

    # Simple seasonal estimate from same period last year
    same_period = df[df["month"] == mon]["waste_volume_tonnes"]
    temp_est    = 22 + 12 * np.sin(2*np.pi*doy/365)
    humid_est   = 60 + 20 * np.sin(2*np.pi*doy/365 + 1)

    row = {
        "day_of_week":              dow,
        "month":                    mon,
        "day_of_year":              doy,
        "week_of_year":             woy,
        "is_weekend":               int(dow >= 5),
        "is_holiday":               0,
        "temperature_celsius":      temp_est,
        "rainfall_mm":              2.0,
        "humidity_percent":         humid_est,
        "population_density":       8000,
        "commercial_activity_index":0.57,
        "num_collection_trucks":    29,
        "recycling_program":        1,
        "special_event":            0,
        "market_day":               int(dow == 6),
        "construction_waste":       0,
        "waste_lag_1":              last_14[-1],
        "waste_lag_3":              last_14[-3],
        "waste_lag_7":              last_14[-7],
        "waste_lag_14":             last_14[-14],
        "waste_rolling_7_mean":     np.mean(last_14[-7:]),
        "waste_rolling_7_std":      np.std(last_14[-7:]),
        "waste_rolling_30_mean":    np.mean(last_14),
        "day_sin":                  np.sin(2*np.pi*dow/7),
        "day_cos":                  np.cos(2*np.pi*dow/7),
        "month_sin":                np.sin(2*np.pi*mon/12),
        "month_cos":                np.cos(2*np.pi*mon/12),
        "doy_sin":                  np.sin(2*np.pi*doy/365),
        "doy_cos":                  np.cos(2*np.pi*doy/365),
        "temp_x_weekend":           temp_est * int(dow >= 5),
        "pop_x_commercial":         8000 * 0.57,
        "event_or_holiday":         0,
        "heat_humidity_index":      (temp_est + humid_est) / 2,
    }

    x_pred = np.array([[row[f] for f in FEATURE_COLS]])
    pred   = rf.predict(x_pred)[0]
    future_preds.append({"date": future_date, "predicted_waste": round(pred, 2)})
    last_14.append(pred); last_14.pop(0)

future_df = pd.DataFrame(future_preds)
future_df.to_csv("/home/claude/waste_project/future_predictions.csv", index=False)

# ─────────────────────────────────────────────────────────────────────────────
# Final Dashboard
# ─────────────────────────────────────────────────────────────────────────────
with open("/home/claude/waste_project/model_results.json") as f:
    results = json.load(f)

fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor(BG)
gs = gridspec.GridSpec(3, 3, hspace=0.50, wspace=0.35)

# 1) Feature Importance
ax1 = fig.add_subplot(gs[0, :2])
bars = ax1.barh(feat_df["feature"][::-1], feat_df["importance"][::-1], color=ACCENT[0], alpha=0.85)
style_ax(ax1, "Top 20 Feature Importances (Random Forest)")
ax1.set_xlabel("Importance Score")
for bar, val in zip(bars, feat_df["importance"][::-1]):
    ax1.text(bar.get_width()+0.0005, bar.get_y()+bar.get_height()/2,
             f"{val:.3f}", va="center", color=TXT, fontsize=7)

# 2) Model comparison table (as text)
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor(PANEL)
ax2.axis("off")
model_names  = list(results.keys())
table_data   = [[n, f"{v['RMSE']:.2f}", f"{v['R2']:.4f}", f"{v['MAPE']:.1f}%"]
                for n, v in results.items()]
table = ax2.table(
    cellText=table_data,
    colLabels=["Model","RMSE","R²","MAPE"],
    cellLoc="center", loc="center",
    bbox=[0, 0, 1, 1]
)
table.auto_set_font_size(False); table.set_fontsize(7.5)
for (r, c), cell in table.get_celld().items():
    cell.set_facecolor("#252840" if r % 2 == 0 else PANEL)
    cell.set_text_props(color=TXT)
    cell.set_edgecolor("#2d3050")
    if r == 0: cell.set_facecolor("#1a1d3e")
ax2.set_title("Model Comparison", color=TXT, fontsize=10, fontweight="bold")

# 3) Test set: best model actual vs predicted
scaler   = joblib.load("/home/claude/waste_project/scaler.pkl")
ax3 = fig.add_subplot(gs[1, :])
dates_test = df["date"].values[split_idx:]
ax3.plot(dates_test, y_test,      color=ACCENT[0], linewidth=0.9, label="Actual",    alpha=0.9)
ax3.plot(dates_test, rf_pred,     color=ACCENT[1], linewidth=0.9, label="RF Predicted", alpha=0.85)
ax3.fill_between(dates_test, y_test, rf_pred, alpha=0.12, color=ACCENT[3])
style_ax(ax3, "Random Forest — Actual vs Predicted on Test Set")
ax3.set_xlabel("Date"); ax3.set_ylabel("Waste Volume (tonnes)")
ax3.legend(facecolor=PANEL, labelcolor=TXT, fontsize=9)
rmse_rf = np.sqrt(mean_squared_error(y_test, rf_pred))
ax3.text(0.02, 0.93, f"RMSE={rmse_rf:.2f}  R²={r2_score(y_test,rf_pred):.4f}",
         transform=ax3.transAxes, color=ACCENT[2], fontsize=9,
         bbox=dict(facecolor=PANEL, alpha=0.7))

# 4) 30-day forecast
ax4 = fig.add_subplot(gs[2, :2])
# show last 60 days of history + 30-day forecast
hist_dates  = df["date"].values[-60:]
hist_values = df["waste_volume_tonnes"].values[-60:]
ax4.plot(hist_dates,                hist_values,                    color=ACCENT[0], linewidth=1.2, label="Historical")
ax4.plot(future_df["date"].values,  future_df["predicted_waste"],   color=ACCENT[1], linewidth=1.5, linestyle="--", label="30-day Forecast", marker="o", markersize=4)
ax4.axvline(x=pd.Timestamp("2024-01-01"), color=ACCENT[4], linewidth=1.5, linestyle=":")
ax4.text(pd.Timestamp("2024-01-01"), hist_values.max()*0.97, " Forecast →", color=ACCENT[4], fontsize=8)
style_ax(ax4, "30-Day Waste Volume Forecast (Jan 2024)")
ax4.set_xlabel("Date"); ax4.set_ylabel("Waste Volume (tonnes)")
ax4.legend(facecolor=PANEL, labelcolor=TXT, fontsize=9)

# 5) Forecast summary stats
ax5 = fig.add_subplot(gs[2, 2])
ax5.set_facecolor(PANEL); ax5.axis("off")
stats = {
    "Forecast Period":     "Jan 1–30, 2024",
    "Avg Daily Waste":     f"{future_df['predicted_waste'].mean():.1f} tonnes",
    "Min Predicted":       f"{future_df['predicted_waste'].min():.1f} tonnes",
    "Max Predicted":       f"{future_df['predicted_waste'].max():.1f} tonnes",
    "Total (30 days)":     f"{future_df['predicted_waste'].sum():.0f} tonnes",
    "Best Model (Train)":  "Ridge Reg  (RMSE=15.16)",
    "RF RMSE":             f"{rmse_rf:.2f} tonnes",
    "RF R²":               f"{r2_score(y_test, rf_pred):.4f}",
}
y_pos = 0.92
for k, v in stats.items():
    ax5.text(0.05, y_pos, k+":", color="#aaaaaa", fontsize=8, transform=ax5.transAxes)
    ax5.text(0.55, y_pos, v,    color=ACCENT[2],  fontsize=8, transform=ax5.transAxes, fontweight="bold")
    y_pos -= 0.11
ax5.set_title("Prediction Summary", color=TXT, fontsize=10, fontweight="bold")

fig.suptitle("🗑️  Urban Waste Generation Prediction — Full Dashboard",
             color=TXT, fontsize=14, fontweight="bold")

plt.savefig("/home/claude/waste_project/final_dashboard.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("✅ Final dashboard saved → final_dashboard.png")
print("\n📦 Future predictions (Jan 2024):")
print(future_df.to_string(index=False))
