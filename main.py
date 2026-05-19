"""
Energy Efficiency Optimization using Hotel Booking Demand Prediction
=====================================================================
Author  : Student Project
Dataset : Hotel Booking Dataset + Energy Efficiency Dataset (proxy)
Purpose : Predict hotel occupancy → estimate energy consumption
"""

import warnings
warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

OUTPUT = "outputs"
os.makedirs(OUTPUT, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS HOTEL BOOKING DATASET
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1 – Loading Hotel Booking Dataset")
print("=" * 60)

df = pd.read_csv("hotel_booking.csv")
print(f"Shape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# Drop columns not useful for modelling
df.drop(columns=["name", "email", "phone-number", "credit_card",
                  "reservation_status_date", "reservation_status",
                  "agent", "company"], errors="ignore", inplace=True)

# Fill missing values
df["children"].fillna(0, inplace=True)
df["country"].fillna("Unknown", inplace=True)
df.dropna(inplace=True)

# Encode categorical columns
cat_cols = df.select_dtypes(include="object").columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# Target: total guests (adults + children + babies) as occupancy proxy
df["total_guests"] = df["adults"] + df["children"] + df["babies"]

# Month mapping
month_map = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
             "July":7,"August":8,"September":9,"October":10,"November":11,"December":12}
# Already encoded — use arrival_date_month directly
df["length_of_stay"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

features_demand = ["arrival_date_month", "total_guests", "length_of_stay",
                   "lead_time", "adr", "is_repeated_guest"]
target_demand   = "total_guests"   # predicting occupancy proxy

X = df[features_demand].drop(columns=[target_demand])
y = df[target_demand]

scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_sc, y, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────
# 2. MODEL 1 – DEMAND PREDICTION
# ─────────────────────────────────────────────
print("\nSTEP 2 – Training Demand Prediction Models")

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

def metrics(name, y_true, y_pred):
    print(f"\n  {name}")
    print(f"    MAE  : {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"    RMSE : {np.sqrt(mean_squared_error(y_true, y_pred)):.4f}")
    print(f"    R²   : {r2_score(y_true, y_pred):.4f}")
    return r2_score(y_true, y_pred)

r2_lr = metrics("Linear Regression", y_test, lr_pred)
r2_rf = metrics("Random Forest", y_test, rf_pred)

best_model = rf if r2_rf >= r2_lr else lr
best_pred  = rf_pred if r2_rf >= r2_lr else lr_pred

# ─────────────────────────────────────────────
# 3. SYNTHETIC ENERGY EFFICIENCY DATA
#    (mirrors UCI Energy Efficiency dataset structure)
# ─────────────────────────────────────────────
print("\nSTEP 3 – Generating Energy Efficiency Data (UCI-style proxy)")

np.random.seed(42)
n = 768
energy_df = pd.DataFrame({
    "Relative_Compactness": np.random.uniform(0.62, 0.98, n),
    "Surface_Area"        : np.random.uniform(514, 808, n),
    "Wall_Area"           : np.random.uniform(245, 416, n),
    "Roof_Area"           : np.random.uniform(110, 220, n),
    "Overall_Height"      : np.random.choice([3.5, 7.0], n),
    "Glazing_Area"        : np.random.choice([0, 0.1, 0.25, 0.4], n),
})
energy_df["Heating_Load"] = (
    15 + 0.02 * energy_df["Surface_Area"]
    - 0.01 * energy_df["Roof_Area"]
    + 3 * energy_df["Overall_Height"]
    + np.random.normal(0, 2, n)
)
energy_df["Cooling_Load"] = (
    10 + 0.015 * energy_df["Surface_Area"]
    + 0.008 * energy_df["Wall_Area"]
    + 4 * energy_df["Glazing_Area"]
    + np.random.normal(0, 2, n)
)

# ─────────────────────────────────────────────
# 4. MODEL 2 – ENERGY PREDICTION
# ─────────────────────────────────────────────
print("\nSTEP 4 – Training Energy Prediction Model")

feat_e = ["Surface_Area", "Wall_Area", "Roof_Area", "Overall_Height"]
Xe = energy_df[feat_e]
yh = energy_df["Heating_Load"]
yc = energy_df["Cooling_Load"]

Xe_sc = StandardScaler().fit_transform(Xe)
Xe_tr, Xe_te, yh_tr, yh_te = train_test_split(Xe_sc, yh, test_size=0.2, random_state=42)
_,     _,      yc_tr, yc_te = train_test_split(Xe_sc, yc, test_size=0.2, random_state=42)

lr_heat = LinearRegression().fit(Xe_tr, yh_tr)
lr_cool = LinearRegression().fit(Xe_tr, yc_tr)

metrics("Heating Load – Linear Regression", yh_te, lr_heat.predict(Xe_te))
metrics("Cooling Load – Linear Regression", yc_te, lr_cool.predict(Xe_te))

# ─────────────────────────────────────────────
# 5. MODEL INTEGRATION
# ─────────────────────────────────────────────
print("\nSTEP 5 – Model Integration")

# Use the hotel booking test predictions as occupancy proxy
occupancy_level = np.clip(best_pred / best_pred.max(), 0.1, 1.0)

# Sample energy predictions (same size as demand test set)
n_test = len(occupancy_level)
sample_idx = np.random.choice(len(Xe_sc), n_test, replace=True)
base_heat = lr_heat.predict(Xe_sc[sample_idx])
base_cool = lr_cool.predict(Xe_sc[sample_idx])

adjusted_heat = base_heat * occupancy_level
adjusted_cool = base_cool * occupancy_level

print(f"\n  Mean Occupancy Level : {occupancy_level.mean():.2%}")
print(f"  Mean Base Heating    : {base_heat.mean():.2f} kWh")
print(f"  Mean Adjusted Heating: {adjusted_heat.mean():.2f} kWh")
print(f"  Mean Base Cooling    : {base_cool.mean():.2f} kWh")
print(f"  Mean Adjusted Cooling: {adjusted_cool.mean():.2f} kWh")

# ─────────────────────────────────────────────
# 6. EDA VISUALIZATIONS
# ─────────────────────────────────────────────
print("\nSTEP 6 – Generating EDA Visualizations")

# --- Fig 1: Monthly Booking Trends ---
month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
# Re-read original to get month names
df_raw = pd.read_csv("hotel_booking.csv")
monthly = df_raw.groupby("arrival_date_month").size().reindex(
    ["January","February","March","April","May","June",
     "July","August","September","October","November","December"])

fig, ax = plt.subplots(figsize=(10, 4))
monthly.plot(kind="bar", ax=ax, color=sns.color_palette("Blues_d", 12), edgecolor="white")
ax.set_title("Monthly Hotel Booking Trends", fontsize=14, fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("Number of Bookings")
ax.set_xticklabels(month_labels, rotation=45, ha="right")
plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig1_monthly_bookings.png", dpi=150)
plt.close()
print("  Saved fig1_monthly_bookings.png")

# --- Fig 2: Distribution of Total Guests ---
fig, ax = plt.subplots(figsize=(8, 4))
df["total_guests"].clip(0, 6).value_counts().sort_index().plot(
    kind="bar", ax=ax, color=sns.color_palette("Set2", 7), edgecolor="white")
ax.set_title("Distribution of Total Guests per Booking", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Guests"); ax.set_ylabel("Frequency")
plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig2_guest_distribution.png", dpi=150)
plt.close()
print("  Saved fig2_guest_distribution.png")

# --- Fig 3: Correlation Heatmap – Energy Dataset ---
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(energy_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax)
ax.set_title("Energy Dataset – Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig3_energy_correlation.png", dpi=150)
plt.close()
print("  Saved fig3_energy_correlation.png")

# --- Fig 4: Heating & Cooling Load vs Surface Area ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(energy_df["Surface_Area"], energy_df["Heating_Load"],
                alpha=0.3, color="#E74C3C", s=10)
axes[0].set_title("Surface Area vs Heating Load"); axes[0].set_xlabel("Surface Area"); axes[0].set_ylabel("Heating Load (kWh)")
axes[1].scatter(energy_df["Surface_Area"], energy_df["Cooling_Load"],
                alpha=0.3, color="#2980B9", s=10)
axes[1].set_title("Surface Area vs Cooling Load"); axes[1].set_xlabel("Surface Area"); axes[1].set_ylabel("Cooling Load (kWh)")
plt.suptitle("Energy Load vs Building Surface Area", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig4_energy_loads.png", dpi=150)
plt.close()
print("  Saved fig4_energy_loads.png")

# --- Fig 5: Model Comparison R² ---
fig, ax = plt.subplots(figsize=(6, 4))
models = ["Linear Regression", "Random Forest"]
r2_vals = [max(r2_lr, 0), max(r2_rf, 0)]
bars = ax.bar(models, r2_vals, color=["#3498DB","#2ECC71"], edgecolor="white", width=0.4)
ax.set_ylim(0, 1); ax.set_ylabel("R² Score"); ax.set_title("Demand Model Comparison – R² Score", fontweight="bold")
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", fontsize=11)
plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig5_model_comparison.png", dpi=150)
plt.close()
print("  Saved fig5_model_comparison.png")

# --- Fig 6: Adjusted Energy Consumption ---
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(min(200, n_test))
ax.plot(x, base_heat[:200],     label="Base Heating", color="#E74C3C", lw=1.2, alpha=0.8)
ax.plot(x, adjusted_heat[:200], label="Adjusted Heating", color="#C0392B", lw=1.5, linestyle="--")
ax.plot(x, base_cool[:200],     label="Base Cooling", color="#2980B9", lw=1.2, alpha=0.8)
ax.plot(x, adjusted_cool[:200], label="Adjusted Cooling", color="#1A5276", lw=1.5, linestyle="--")
ax.set_title("Base vs Occupancy-Adjusted Energy Consumption", fontweight="bold")
ax.set_xlabel("Sample Index"); ax.set_ylabel("Energy (kWh)")
ax.legend(fontsize=9); plt.tight_layout()
fig.savefig(f"{OUTPUT}/fig6_adjusted_energy.png", dpi=150)
plt.close()
print("  Saved fig6_adjusted_energy.png")

print("\n✅ All steps completed successfully.")
print(f"   Outputs saved to: {OUTPUT}")
