import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def check_files(required, raw_required=("train.csv", "test.csv", "sample_submission.csv")):
    missing = [f for f in required if not os.path.exists(f)]
    if missing:
        raw_missing = [f for f in raw_required if not os.path.exists(f)]
        present_csv = sorted(f for f in os.listdir(".") if f.lower().endswith(".csv"))
        if raw_missing:
            raise FileNotFoundError(
                f"Missing {missing} (and raw files {raw_missing}) in {os.getcwd()}.\n"
                f"CSVs currently here: {present_csv}\n"
                "Do not run in an online compiler. Upload train.csv, test.csv, and "
                "sample_submission.csv into Google Colab (or a local VS Code folder) and run Code 1 first."
            )
        raise FileNotFoundError(
            f"Missing {missing} in {os.getcwd()}.\n"
            "Raw CSVs are here — run Code 1 first to create train_clean.csv and test_clean.csv."
        )

check_files(["train_clean.csv", "test_clean.csv"])

train = pd.read_csv("train_clean.csv", low_memory=False)
test = pd.read_csv("test_clean.csv", low_memory=False)

for df in (train, test):
    df.columns = df.columns.astype(str).str.strip()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

NUM_COLS = [
    "km_driven", "active_min", "idle_min", "n_stops",
    "longest_stop_min", "avg_speed_kmh", "max_speed_kmh",
    "gps_jitter_m", "shift_total_km",
]
common_num = [c for c in NUM_COLS if c in train.columns and c in test.columns]

for c in common_num:
    train[c] = pd.to_numeric(train[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    test[c] = pd.to_numeric(test[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

# --- A. Train vs Test comparison (hunt for the lying column) ---
cmp_df = pd.DataFrame({
    "train_mean": train[common_num].mean(),
    "test_mean": test[common_num].mean(),
    "train_median": train[common_num].median(),
    "test_median": test[common_num].median(),
    "train_std": train[common_num].std(),
    "test_std": test[common_num].std(),
    "train_min": train[common_num].min(),
    "test_min": test[common_num].min(),
    "train_max": train[common_num].max(),
    "test_max": test[common_num].max(),
    "train_null_pct": train[common_num].isna().mean() * 100,
    "test_null_pct": test[common_num].isna().mean() * 100,
})
cmp_df["test_over_train_mean"] = cmp_df["test_mean"] / cmp_df["train_mean"].replace(0, np.nan)
cmp_df["test_over_train_median"] = cmp_df["test_median"] / cmp_df["train_median"].replace(0, np.nan)
cmp_df.round(3).to_csv("train_vs_test_comparison.csv")
print("=== TRAIN vs TEST COMPARISON ===")
print(cmp_df[["train_mean", "test_mean", "train_median", "test_median", "train_null_pct", "test_null_pct", "test_over_train_mean"]].round(3))

# Extra check on shift_total_km vs observed cumulative / full-shift sum
def add_shift_sums(df):
    d = df.dropna(subset=["taxi_id", "timestamp"]).sort_values(["taxi_id", "timestamp"]).copy()
    prev_t = d.groupby("taxi_id")["timestamp"].shift(1)
    is_gap = (d["timestamp"] - prev_t) != pd.Timedelta(hours=1)
    d["shift_id"] = is_gap.groupby(d["taxi_id"]).cumsum()
    d["obs_shift_cumsum_km"] = d.groupby(["taxi_id", "shift_id"])["km_driven"].transform(lambda s: s.fillna(0).cumsum())
    d["obs_shift_total_km"] = d.groupby(["taxi_id", "shift_id"])["km_driven"].transform("sum")
    return d

if "shift_total_km" in common_num:
    tr_s = add_shift_sums(train)
    te_s = add_shift_sums(test)
    print("\n=== SHIFT_TOTAL_KM DIAGNOSTIC ===")
    for lbl, d in [("TRAIN", tr_s), ("TEST", te_s)]:
        diff_cum = (d["shift_total_km"] - d["obs_shift_cumsum_km"]).abs().median()
        diff_tot = (d["shift_total_km"] - d["obs_shift_total_km"]).abs().median()
        print(f"{lbl}: median |shift_total_km - obs_cumsum| = {diff_cum:.3f} | median |shift_total_km - obs_full_sum| = {diff_tot:.3f}")

# Calendar columns (EDA only — never used to fit a model on test)
train_ts = train.dropna(subset=["timestamp"]).copy()
train_ts["hour"] = train_ts["timestamp"].dt.hour
train_ts["dow"] = train_ts["timestamp"].dt.day_name()
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# PLOT 1: Hourly Rhythm (Train)
hr = train_ts.groupby("hour").agg(rows=("km_driven", "size"), mean_km=("km_driven", "mean")).reindex(range(24))
fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(hr.index, hr["rows"].fillna(0), alpha=0.65)
ax1.set_xlabel("Hour of day (Paris local time)")
ax1.set_ylabel("Taxi-hour records")
ax2 = ax1.twinx()
ax2.plot(hr.index, hr["mean_km"].values, color="crimson", marker="o")
ax2.set_ylabel("Mean km driven")
ax1.set_title("Fleet Hourly Rhythm (Train)")
ax1.set_xticks(range(24))
fig.tight_layout()
plt.savefig("fig1_hourly_rhythm.png", dpi=150)
plt.close()

# PLOT 2: Daily Trend across Train + Test (spot the unusual day)
tr_d = train_ts.groupby(train_ts["timestamp"].dt.floor("D")).agg(rows=("km_driven", "size"), mean_km=("km_driven", "mean"))
test_ts = test.dropna(subset=["timestamp"]).copy()
te_d = test_ts.groupby(test_ts["timestamp"].dt.floor("D")).agg(rows=("km_driven", "size"), mean_km=("km_driven", "mean"))
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
axes[0].plot(tr_d.index, tr_d["rows"], marker="o", label="Train rows/day")
axes[0].plot(te_d.index, te_d["rows"], marker="s", linestyle="--", label="Test rows/day (cut-off shifts)")
axes[0].set_ylabel("Records per day")
axes[0].legend()
axes[0].set_title("Daily Volume & Mean km_driven (check for unusual day)")
axes[1].plot(tr_d.index, tr_d["mean_km"], marker="o", color="teal", label="Train mean km")
axes[1].plot(te_d.index, te_d["mean_km"], marker="s", linestyle="--", color="darkorange", label="Test mean km")
axes[1].set_ylabel("Mean km_driven")
axes[1].legend()
fig.autofmt_xdate()
fig.tight_layout()
plt.savefig("fig2_daily_trend.png", dpi=150)
plt.close()

# Most anomalous days in train by z-score
row_std = tr_d["rows"].std() or np.nan
km_std = tr_d["mean_km"].std() or np.nan
anom_days = pd.DataFrame({
    "rows": tr_d["rows"],
    "z_rows": (tr_d["rows"] - tr_d["rows"].mean()) / row_std,
    "mean_km": tr_d["mean_km"],
    "z_km": (tr_d["mean_km"] - tr_d["mean_km"].mean()) / km_std,
})
print("\n=== TOP UNUSUAL TRAIN DAYS ===")
print(anom_days.reindex(anom_days["z_km"].abs().sort_values(ascending=False).index).head(5).round(2))

# PLOT 3: Weekly Rhythm (Train)
wk = train_ts.groupby("dow").agg(rows=("km_driven", "size"), mean_km=("km_driven", "mean")).reindex(dow_order)
x_wk = np.arange(len(dow_order))
fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(x_wk, wk["rows"].fillna(0), alpha=0.65)
ax1.set_xticks(x_wk)
ax1.set_xticklabels(dow_order, rotation=20)
ax1.set_ylabel("Taxi-hour records")
ax2 = ax1.twinx()
ax2.plot(x_wk, wk["mean_km"].values, color="darkorange", marker="o")
ax2.set_ylabel("Mean km_driven")
ax1.set_title("Fleet Weekly Rhythm (Train)")
fig.tight_layout()
plt.savefig("fig3_weekday_pattern.png", dpi=150)
plt.close()

# PLOT 4: Zone Volume & Mean km_driven (Train)
zn = train.dropna(subset=["zone"]).groupby("zone").agg(rows=("km_driven", "size"), mean_km=("km_driven", "mean")).sort_values("rows", ascending=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
axes[0].barh(zn.index.astype(str), zn["rows"])
axes[0].set_title("Zone Activity (Taxi-hours)")
axes[0].set_xlabel("Records")
axes[1].barh(zn.index.astype(str), zn["mean_km"], color="seagreen")
axes[1].set_title("Mean km_driven by Zone")
axes[1].set_xlabel("km")
fig.tight_layout()
plt.savefig("fig4_zone_comparison.png", dpi=150)
plt.close()

# PLOT 5: Zone x Hour Heatmap (Train)
piv = train_ts.dropna(subset=["zone"]).pivot_table(index="zone", columns="hour", values="km_driven", aggfunc="size", fill_value=0)
if not piv.empty:
    piv = piv.reindex(zn.index[::-1]).reindex(columns=range(24), fill_value=0).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index.astype(str))
    ax.set_xticks(range(24))
    ax.set_xticklabels(range(24))
    ax.set_xlabel("Hour of day")
    ax.set_title("Taxi Activity Heatmap: Zone x Hour (Train)")
    fig.colorbar(im, ax=ax, label="Taxi-hours")
    fig.tight_layout()
    plt.savefig("fig5_zone_hour_heatmap.png", dpi=150)
    plt.close()

# PLOT 6: Train vs Test Feature Shift (Lying Column Proof)
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(common_num))
w = 0.35
ax.bar(x - w/2, cmp_df["test_over_train_mean"].fillna(0), w, label="Test / Train Mean")
ax.bar(x + w/2, cmp_df["test_over_train_median"].fillna(0), w, label="Test / Train Median")
ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(common_num, rotation=30, ha="right")
ax.set_ylabel("Ratio (1.0 = identical distribution)")
ax.set_title("Train vs Test Distribution Ratio (Lying Column Check)")
ax.legend()
fig.tight_layout()
plt.savefig("fig6_train_vs_test_lying_column.png", dpi=150)
plt.close()

# PLOT 7: Extra Distributions (GPS jitter, speeds, longest stop)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["gps_jitter_m", "avg_speed_kmh", "longest_stop_min"]):
    if col in train.columns:
        vals = train[col].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=40, alpha=0.8)
        ax.set_title(f"{col} (Train)")
        ax.set_xlabel(col)
axes[0].set_ylabel("Frequency")
fig.tight_layout()
plt.savefig("fig7_distributions_surprises.png", dpi=150)
plt.close()

print("\nSaved 7 EDA plots (fig1_*.png ... fig7_*.png) and train_vs_test_comparison.csv")