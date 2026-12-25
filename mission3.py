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
    for c in ("longest_stop_min", "gps_jitter_m"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

def find_meetings(df, label="TRAIN"):
    d = df.dropna(subset=["taxi_id", "timestamp", "zone", "longest_stop_min"]).copy()
    d["taxi_id"] = d["taxi_id"].astype("string").str.strip()
    d["zone"] = d["zone"].astype("string").str.strip()

    multi_zone = d.groupby(["taxi_id", "timestamp"])["zone"].nunique()
    if (multi_zone > 1).any():
        print(f"WARNING ({label}): {int((multi_zone > 1).sum())} (taxi_id, timestamp) keys have conflicting zones!")

    keep_cols = [c for c in ["taxi_id", "timestamp", "zone", "longest_stop_min", "gps_jitter_m"] if c in d.columns]
    stops = d[d["longest_stop_min"] >= 10][keep_cols].drop_duplicates(subset=["taxi_id", "timestamp"])

    pairs = stops.merge(stops, on=["zone", "timestamp"], suffixes=("_a", "_b"))
    pairs = pairs[pairs["taxi_id_a"] < pairs["taxi_id_b"]].copy()
    pairs["date"] = pairs["timestamp"].dt.date
    pairs["hour"] = pairs["timestamp"].dt.hour
    return stops, pairs

stops_tr, pairs_tr = find_meetings(train, "TRAIN")
print(f"Train stop rows (longest_stop_min >= 10): {len(stops_tr)} | Total pair-meetings: {len(pairs_tr)}")

if pairs_tr.empty:
    raise RuntimeError("No meetings found in train_clean.csv — verify Mission 1 cleaning!")

zone_hour_density = stops_tr.groupby(["zone", "hour"]).size().to_dict() if "hour" in stops_tr.columns else stops_tr.assign(hour=stops_tr["timestamp"].dt.hour).groupby(["zone", "hour"]).size().to_dict()

records = []
for (a, b), g in pairs_tr.groupby(["taxi_id_a", "taxi_id_b"]):
    g = g.sort_values("timestamp")
    z_vc = g["zone"].value_counts()
    h_vc = g["hour"].value_counts()
    gaps = g["timestamp"].diff().dropna().dt.total_seconds() / 86400.0
    top_z, top_zc = str(z_vc.index[0]), int(z_vc.iloc[0])
    top_h, top_hc = int(h_vc.index[0]), int(h_vc.iloc[0])
    records.append({
        "taxi_id_a": str(a),
        "taxi_id_b": str(b),
        "meetings": len(g),
        "n_unique_zones": int(g["zone"].nunique()),
        "top_zone": top_z,
        "top_zone_share": top_zc / len(g),
        "n_unique_hours": int(g["hour"].nunique()),
        "top_hour": top_h,
        "top_hour_share": top_hc / len(g),
        "median_gap_days": float(gaps.median()) if len(gaps) else np.nan,
        "std_gap_days": float(gaps.std()) if len(gaps) > 1 else np.nan,
        "mean_stop_diff_min": float((g["longest_stop_min_a"] - g["longest_stop_min_b"]).abs().mean()),
        "top_zh_total_stops": int(zone_hour_density.get((top_z, top_h), 0)),
        "first_meeting": g["timestamp"].min(),
        "last_meeting": g["timestamp"].max(),
    })

pair_stats = pd.DataFrame(records).sort_values("meetings", ascending=False).reset_index(drop=True)

all_edges = pd.concat([
    pairs_tr[["taxi_id_a", "taxi_id_b"]].astype(str).rename(columns={"taxi_id_a": "taxi", "taxi_id_b": "partner"}),
    pairs_tr[["taxi_id_b", "taxi_id_a"]].astype(str).rename(columns={"taxi_id_b": "taxi", "taxi_id_a": "partner"}),
], ignore_index=True)
taxi_partner_counts = all_edges.groupby("taxi")["partner"].nunique().to_dict()
taxi_total_meetings = all_edges.groupby("taxi").size().to_dict()

pair_stats["a_unique_partners"] = pair_stats["taxi_id_a"].map(taxi_partner_counts)
pair_stats["b_unique_partners"] = pair_stats["taxi_id_b"].map(taxi_partner_counts)
pair_stats["a_share_with_b"] = pair_stats["meetings"] / pair_stats["taxi_id_a"].map(taxi_total_meetings)
pair_stats["b_share_with_a"] = pair_stats["meetings"] / pair_stats["taxi_id_b"].map(taxi_total_meetings)

pair_stats.to_csv("mission3_top_pairs.csv", index=False)
print("\n=== TOP 20 CANDIDATE PAIRS (TRAIN) ===")
cols_show = [
    "taxi_id_a", "taxi_id_b", "meetings", "top_zone", "top_zone_share",
    "top_hour", "top_hour_share", "median_gap_days", "top_zh_total_stops",
    "a_unique_partners", "b_unique_partners", "a_share_with_b", "b_share_with_a",
]
print(pair_stats[cols_show].head(20).round(3).to_string(index=False))

top15 = pair_stats.head(15)
print("\nTaxis appearing more than once in top 15 pairs:")
print(pd.Series(list(top15["taxi_id_a"]) + list(top15["taxi_id_b"])).value_counts().loc[lambda s: s > 1])

# Timeline plot of top 10 repeated pairs in TRAIN
plot_pairs = pair_stats.head(10)
fig, ax = plt.subplots(figsize=(12, 5.5))
for idx, row in plot_pairs.iterrows():
    sub_m = pairs_tr[
        (pairs_tr["taxi_id_a"].astype(str) == row["taxi_id_a"]) &
        (pairs_tr["taxi_id_b"].astype(str) == row["taxi_id_b"])
    ]
    label = f"{row['taxi_id_a']} + {row['taxi_id_b']} (n={row['meetings']}, {row['top_zone']} @{row['top_hour']}h)"
    ax.scatter(sub_m["timestamp"], [idx] * len(sub_m), s=45, label=label)

ax.set_yticks(range(len(plot_pairs)))
ax.set_yticklabels([f"{r['taxi_id_a']}-{r['taxi_id_b']}" for _, r in plot_pairs.iterrows()])
ax.invert_yaxis()
ax.set_xlabel("Meeting timestamp (Paris local time)")
ax.set_title("Timeline of Top 10 Repeated Taxi Pairs (Train Period)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
fig.autofmt_xdate()
fig.tight_layout()
plt.savefig("fig_mission3_meetings_timeline.png", dpi=150)
plt.close()
print("\nSaved mission3_top_pairs.csv and fig_mission3_meetings_timeline.png")

# Optional bonus inspection (test history ONLY — never used to fit any ML model)
stops_te, pairs_te = find_meetings(test, "TEST (BONUS INSPECTION ONLY)")
if not pairs_te.empty:
    print("\n=== BONUS CHECK: REPEATED PAIRS IN TEST PERIOD (OBSERVED HISTORY) ===")
    print(pairs_te.groupby(["taxi_id_a", "taxi_id_b"]).size().sort_values(ascending=False).head(10))
    pairs_te.to_csv("bonus_test_observed_meetings.csv", index=False)