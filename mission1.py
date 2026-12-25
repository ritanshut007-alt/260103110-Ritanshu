import os
import pandas as pd
import numpy as np

REQUIRED_FILES = ["train.csv", "test.csv", "sample_submission.csv"]
missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
if missing:
    raise FileNotFoundError(f"Missing file(s) in {os.getcwd()}: {missing}")

# Read as raw strings first so nothing is silently coerced before inspection
train_raw = pd.read_csv("train.csv", dtype=str, keep_default_na=False, low_memory=False)
test_raw = pd.read_csv("test.csv", dtype=str, keep_default_na=False, low_memory=False)
sub_raw = pd.read_csv("sample_submission.csv", dtype=str, keep_default_na=False, low_memory=False)

for df in (train_raw, test_raw, sub_raw):
    df.columns = df.columns.astype(str).str.strip()

NUM_COLS = [
    "km_driven", "active_min", "idle_min", "n_stops",
    "longest_stop_min", "avg_speed_kmh", "max_speed_kmh",
    "gps_jitter_m", "shift_total_km",
]
NULL_TOKENS = {
    "", "nan", "null", "none", "n/a", "na", "?", "-", "--",
    "missing", "inf", "-inf", "infinity", "-infinity",
}

# After inspecting the printed unique zones below, add typo/variant mappings here!
# Example: ZONE_FIX_MAP = {"gare du nord ": "Gare du Nord", "cdg": "Charles de Gaulle Airport"}
ZONE_FIX_MAP = {}

def clean_text(series, upper=False):
    s = series.astype("string").str.strip()
    is_null = s.str.lower().isin(NULL_TOKENS)
    s = s.mask(is_null, pd.NA)
    if upper:
        s = s.str.upper()
    return s

def parse_numeric_safe(series):
    s = series.astype("string").str.strip()
    is_empty = s == ""
    s_lower = s.str.lower()
    is_null_token = (~is_empty) & s_lower.isin(NULL_TOKENS)
    s_clean = s.mask(is_empty | is_null_token, pd.NA)

    # Fix European decimal commas like "12,5" -> "12.5" only when unambiguous
    dec_comma = s_clean.str.match(r"^[+-]?\d+,\d+$", na=False)
    s_clean = s_clean.where(~dec_comma, s_clean.str.replace(",", ".", regex=False))

    num = pd.to_numeric(s_clean, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad_mask = (~is_empty) & (~is_null_token) & num.isna()
    return num, {
        "null_tokens": int(is_null_token.sum()),
        "decimal_comma_fixed": int(dec_comma.sum()),
        "unparseable_non_numeric": int(bad_mask.sum()),
        "sample_bad": s[bad_mask].value_counts().head(5).to_dict(),
    }

def parse_timestamp_safe(series):
    s = series.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    raw_notna = (s != "") & (~s.str.lower().isin(NULL_TOKENS))

    # 1. Explicit timezone-aware timestamps -> convert to Europe/Paris, strip tz
    tz_mask = raw_notna & s.str.contains(r"(?:Z|UTC|[+-]\d{2}:?\d{2})$", case=False, regex=True, na=False)
    if tz_mask.any():
        parsed_tz = pd.to_datetime(s[tz_mask], format="mixed", utc=True, errors="coerce")
        result.loc[tz_mask] = parsed_tz.dt.tz_convert("Europe/Paris").dt.tz_localize(None)

    # 2. Unix epoch seconds (10 digits) or milliseconds (13 digits)
    rem = raw_notna & (~tz_mask)
    epoch_s = rem & s.str.match(r"^\d{10}(?:\.\d+)?$", na=False)
    if epoch_s.any():
        vals = pd.to_numeric(s[epoch_s], errors="coerce")
        result.loc[epoch_s] = pd.to_datetime(vals, unit="s", utc=True, errors="coerce").dt.tz_convert("Europe/Paris").dt.tz_localize(None)

    epoch_ms = rem & (~epoch_s) & s.str.match(r"^\d{13}$", na=False)
    if epoch_ms.any():
        vals = pd.to_numeric(s[epoch_ms], errors="coerce")
        result.loc[epoch_ms] = pd.to_datetime(vals, unit="ms", utc=True, errors="coerce").dt.tz_convert("Europe/Paris").dt.tz_localize(None)

    # 3. ISO year-first naive timestamps (already Paris local time)
    iso_mask = rem & (~epoch_s) & (~epoch_ms) & s.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", na=False)
    if iso_mask.any():
        result.loc[iso_mask] = pd.to_datetime(s[iso_mask], format="mixed", dayfirst=False, errors="coerce")

    # 4. Non-ISO naive strings (dayfirst=True for Paris — inspect printed samples!)
    other_mask = rem & (~epoch_s) & (~epoch_ms) & (~iso_mask)
    if other_mask.any():
        result.loc[other_mask] = pd.to_datetime(s[other_mask], format="mixed", dayfirst=True, errors="coerce")

    unparsed = raw_notna & result.isna()
    return result, {
        "tz_aware": int(tz_mask.sum()),
        "epoch_s": int(epoch_s.sum()),
        "epoch_ms": int(epoch_ms.sum()),
        "iso_naive": int(iso_mask.sum()),
        "other_naive_dayfirst": int(other_mask.sum()),
        "unparseable": int(unparsed.sum()),
        "sample_other": s[other_mask].head(5).tolist(),
        "sample_unparseable": s[unparsed].head(5).tolist(),
    }

print("Raw shapes:", train_raw.shape, test_raw.shape, sub_raw.shape)
print("Train-only cols:", sorted(set(train_raw.columns) - set(test_raw.columns)))
print("Test-only cols:", sorted(set(test_raw.columns) - set(train_raw.columns)))
print("Raw unique zones (TRAIN):", sorted(train_raw["zone"].unique().tolist()))
print("Raw unique zones (TEST):", sorted(test_raw["zone"].unique().tolist()))
if "to_predict" in test_raw.columns:
    print("Raw to_predict values:", test_raw["to_predict"].value_counts().to_dict())

cleaning_log = []

def log_issue(dataset_name, issue, how_found, rows_affected, action):
    if rows_affected > 0:
        cleaning_log.append({
            "dataset": dataset_name,
            "issue": issue,
            "how_found": how_found,
            "rows_affected": int(rows_affected),
            "action": action,
        })

def clean_dataset(df, name, is_train=True):
    out = df.copy()
    print(f"\n=== CLEANING {name} (start rows: {len(out)}) ===")

    # 1. Clean ID & categorical text
    if "row_id" in out.columns:
        raw_rid = out["row_id"]
        out["row_id"] = raw_rid.astype("string").str.strip()
        log_issue(name, "row_id whitespace", "compare raw vs stripped", (raw_rid != out["row_id"]).sum(), "stripped whitespace")

    if "taxi_id" in out.columns:
        raw_tid = out["taxi_id"]
        out["taxi_id"] = clean_text(raw_tid, upper=True)
        changed = (raw_tid.astype("string") != out["taxi_id"].fillna(raw_tid.astype("string"))).sum()
        log_issue(name, "taxi_id whitespace/casing/null tokens", "regex & string standardization", changed, "trimmed, uppercased, null-tokenized")

    if "zone" in out.columns:
        raw_z = out["zone"]
        out["zone"] = clean_text(raw_z, upper=False)
        if ZONE_FIX_MAP:
            out["zone"] = out["zone"].replace(ZONE_FIX_MAP)
        # Inspect remaining variants before finalizing ZONE_FIX_MAP
        changed = (raw_z.astype("string") != out["zone"].fillna(raw_z.astype("string"))).sum()
        log_issue(name, "zone whitespace/null tokens/mapping", "unique values inspection", changed, "trimmed, mapped via ZONE_FIX_MAP")
        print(f"Unique cleaned zones ({out['zone'].nunique()}):", sorted(out["zone"].dropna().unique().tolist()))

    # 2. Parse to_predict safely (test only)
    if not is_train and "to_predict" in out.columns:
        tp_map = {"1": 1, "1.0": 1, "true": 1, "0": 0, "0.0": 0, "false": 0}
        out["to_predict"] = out["to_predict"].astype("string").str.strip().str.lower().map(tp_map)
        print("Cleaned to_predict counts:", out["to_predict"].value_counts(dropna=False).to_dict())

    # 3. Parse timestamps safely (no UTC shift on naive Paris strings)
    if "timestamp" in out.columns:
        ts, ts_stats = parse_timestamp_safe(out["timestamp"])
        print("Timestamp parse stats:", ts_stats)
        for k in ("tz_aware", "epoch_s", "epoch_ms", "other_naive_dayfirst", "unparseable"):
            if ts_stats[k] > 0:
                log_issue(name, f"timestamp format: {k}", "regex format audit", ts_stats[k], "converted to naive Europe/Paris" if k != "unparseable" else "set to NaT (review raw samples)")
        # Flag non-hour-aligned timestamps
        off_hour = ts.notna() & ((ts.dt.minute != 0) | (ts.dt.second != 0))
        if off_hour.any():
            print("Sample off-hour timestamps:", ts[off_hour].head(5).tolist())
            log_issue(name, "off-hour timestamps", "minute/second != 0", off_hour.sum(), "floored to clock hour start")
            ts = ts.dt.floor("h")
        out["timestamp"] = ts

    # 4. Safe numeric parsing
    num_present = [c for c in NUM_COLS + (["next_hour_km"] if is_train else []) if c in out.columns]
    for c in num_present:
        num, st = parse_numeric_safe(out[c])
        if st["null_tokens"] > 0:
            log_issue(name, f"{c}: textual null/inf tokens", "token check", st["null_tokens"], "converted to NaN")
        if st["decimal_comma_fixed"] > 0:
            log_issue(name, f"{c}: decimal commas", "regex ^\\d+,\\d+$", st["decimal_comma_fixed"], "replaced comma with dot")
        if st["unparseable_non_numeric"] > 0:
            print(f"  WARNING {c} unparseable ({st['unparseable_non_numeric']}): {st['sample_bad']}")
            log_issue(name, f"{c}: non-numeric strings", "pd.to_numeric audit", st["unparseable_non_numeric"], "set to NaN (inspect samples for unit suffixes!)")
        out[c] = num

    # 5. Domain checks (set clearly impossible negatives/over-60-min to NaN; PRINT extremes for unit review!)
    non_neg_cols = [c for c in num_present if c in out.columns]
    for c in non_neg_cols:
        neg = out[c] < 0
        if neg.any():
            log_issue(name, f"{c}: negative values", "value < 0", neg.sum(), "set to NaN")
            out.loc[neg, c] = np.nan

    for c in ("active_min", "idle_min", "longest_stop_min"):
        if c in out.columns:
            gt60 = out[c] > 60
            if gt60.any():
                print(f"  CHECK {c} > 60 (possible unit issue like seconds?): count={int(gt60.sum())}, max={out[c].max()}")
                log_issue(name, f"{c}: > 60 minutes", "value > 60", gt60.sum(), "FLAGGED ONLY — inspect units before capping/converting")

    if {"active_min", "idle_min"}.issubset(out.columns):
        over_sum = (out["active_min"] + out["idle_min"]) > 60.5
        if over_sum.any():
            log_issue(name, "active_min + idle_min > 60", "time-budget check", over_sum.sum(), "FLAGGED ONLY — inspect")

    if {"avg_speed_kmh", "max_speed_kmh"}.issubset(out.columns):
        bad_spd = out["avg_speed_kmh"] > (out["max_speed_kmh"] + 0.1)
        if bad_spd.any():
            log_issue(name, "avg_speed_kmh > max_speed_kmh", "speed consistency check", bad_spd.sum(), "FLAGGED ONLY — inspect")

    # Summary quantiles to spot unit errors (e.g., miles vs km, m/s vs km/h)
    print(f"\nNumeric quantiles ({name}):")
    print(out[num_present].quantile([0, 0.01, 0.5, 0.99, 1]).T.round(2))

    # 6. Deduplication (NEVER drop a test row with to_predict == 1)
    exact_dup = out.duplicated(keep="first")
    if exact_dup.any():
        log_issue(name, "exact duplicate rows", "df.duplicated()", exact_dup.sum(), "dropped exact duplicates keeping first")
        out = out.loc[~exact_dup].copy()

    if {"taxi_id", "timestamp"}.issubset(out.columns):
        check_cols = [c for c in out.columns if c not in ("row_id",)]
        out["_non_null"] = out[check_cols].notna().sum(axis=1)
        if is_train:
            out = out.sort_values(["_non_null"], ascending=False)
            dup_key = out.duplicated(subset=["taxi_id", "timestamp"], keep="first") & out["taxi_id"].notna() & out["timestamp"].notna()
            log_issue(name, "duplicate (taxi_id, timestamp)", "duplicated(subset=['taxi_id','timestamp'])", dup_key.sum(), "kept row with most non-null fields")
            out = out.loc[~dup_key].drop(columns=["_non_null"])
        else:
            is_target = (out["to_predict"] == 1).astype(int) if "to_predict" in out.columns else 0
            out["_is_target"] = is_target
            out = out.sort_values(["_is_target", "_non_null"], ascending=[False, False])
            dup_key = (
                out.duplicated(subset=["taxi_id", "timestamp"], keep="first")
                & (out["_is_target"] == 0)
                & out["taxi_id"].notna()
                & out["timestamp"].notna()
            )
            log_issue(name, "duplicate (taxi_id, timestamp) [context only]", "duplicated key, preserving all to_predict=1", dup_key.sum(), "dropped duplicate context rows only")
            out = out.loc[~dup_key].drop(columns=["_is_target", "_non_null"])

    # 7. Train-only target consistency diagnostic
    if is_train and {"taxi_id", "timestamp", "km_driven", "next_hour_km"}.issubset(out.columns):
        chk = out.dropna(subset=["taxi_id", "timestamp"]).sort_values(["taxi_id", "timestamp"])
        next_ts = chk.groupby("taxi_id")["timestamp"].shift(-1)
        next_km = chk.groupby("taxi_id")["km_driven"].shift(-1)
        consec = (next_ts - chk["timestamp"]) == pd.Timedelta(hours=1)
        mismatch = consec & chk["next_hour_km"].notna() & next_km.notna() & ((chk["next_hour_km"] - next_km).abs() > 0.05)
        if mismatch.any():
            log_issue(name, "next_hour_km != next hour km_driven", "lead consistency check", mismatch.sum(), "FLAGGED ONLY — inspect")

    out = out.sort_values([c for c in ["taxi_id", "timestamp"] if c in out.columns]).reset_index(drop=True)
    print(f"End rows ({name}): {len(out)}")
    return out

train_clean = clean_dataset(train_raw, "TRAIN", is_train=True)
test_clean = clean_dataset(test_raw, "TEST", is_train=False)

# Safety check: verify every sample_submission row_id survived cleaning
sub_ids = set(sub_raw["row_id"].astype("string").str.strip())
target_ids = set(test_clean.loc[test_clean["to_predict"] == 1, "row_id"].astype("string").str.strip())
missing_target_ids = sub_ids - target_ids
print(f"\nSubmission IDs expected: {len(sub_ids)} | Found in cleaned test (to_predict=1): {len(target_ids)} | Missing: {len(missing_target_ids)}")
if missing_target_ids:
    raise ValueError(f"CRITICAL: Missing to_predict row_ids: {list(missing_target_ids)[:10]}")

train_clean.to_csv("train_clean.csv", index=False)
test_clean.to_csv("test_clean.csv", index=False)
log_df = pd.DataFrame(cleaning_log)
log_df.to_csv("cleaning_log.csv", index=False)
print("\n=== CLEANING LOG SAVED (cleaning_log.csv) ===")
print(log_df.to_string(index=False))