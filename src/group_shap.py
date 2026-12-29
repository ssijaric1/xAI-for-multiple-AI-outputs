import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import OUTPUT_COLUMNS, get_feature_columns, load_cohort
from train import input_groups

VITAL_PRIORITY = {
    "heart_rate": ["heart_rate_median", "heart_rate_p5", "heart_rate_p95", "heart_rate_iqr", "heart_rate_trend"],
    "respiratory_rate": ["respiratory_rate_median", "respiratory_rate_p5", "respiratory_rate_p95", "respiratory_rate_trend"],
    "spo2": ["spo2_median", "spo2_p5", "spo2_p95", "spo2_trend"],
    "systolic_bp": ["systolic_bp_median", "systolic_bp_p5", "systolic_bp_p95", "systolic_bp_iqr", "systolic_bp_trend"],
    "temperature": ["temperature_median", "temperature_p5", "temperature_p95"],
}


def normalize_groups(raw):
    # normalizing input_groups return into name to columns mapping:
    if isinstance(raw, dict):
        return {str(k): [str(c) for c in v] for k, v in raw.items()}
    if isinstance(raw, (list, tuple)):
        out = {}
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                name = item.get("name") or item.get("input") or item.get("group") or f"group_{i}"
                cols = item.get("columns") or item.get("features") or item.get("cols") or []
                out[str(name)] = [str(c) for c in cols]
            elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], (list, tuple, set)):
                name, cols = item
                out[str(name)] = [str(c) for c in cols]
            elif isinstance(item, (list, tuple, set)):
                cols = [str(c) for c in item]
                name = cols[0] if len(cols) == 1 else f"group_{i}"
                out[name] = cols
            elif isinstance(item, str):
                out[item] = [item]
        return out
    raise TypeError(f"unsupported input_groups type: {type(raw)}")


def original_column_from_transformed(name):
    # mapping transformed feature name back to original column:
    if name.startswith("num__missingindicator_"):
        return name.split("num__missingindicator_", 1)[1]
    if name.startswith("num__"):
        return name.split("num__", 1)[1]
    if name.startswith("cat__"):
        rest = name.split("cat__", 1)[1]
        if rest.startswith("admission_group_"):
            return "admission_group"
        return rest
    return name


def priority_for_group(group_name, columns):
    # choosing a readable representative column for multi-column vitals:
    lower = group_name.lower()
    for key, prio in VITAL_PRIORITY.items():
        if key in lower or any(c.startswith(key) for c in columns):
            return [c for c in prio if c in columns] + [c for c in columns if c not in prio]
    return list(columns)


def format_value(value):
    # formatting original input values for display:
    if pd.isna(value):
        return "missing"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.6g}"
    return str(value)


def choose_input_value(row, group_name, columns):
    # selecting one input value per stay and group:
    if "admission_group" in columns:
        value = row.get("admission_group")
        if pd.isna(value):
            return "missing", "admission_group"
        return str(value), "admission_group"

    priority = priority_for_group(group_name, columns)
    for col in priority:
        if col in row.index and not pd.isna(row[col]):
            return format_value(row[col]), col

    for col in columns:
        if col in row.index and not pd.isna(row[col]):
            return format_value(row[col]), col

    return "missing", priority[0] if priority else columns[0]


def display_prediction(output, raw_value):
    # converting raw model scale to probability or days:
    if output in ("y_hosp_mortality", "y_prolonged_icu_stay"):
        return float(1 / (1 + np.exp(-raw_value)))
    if output == "y_icu_los_days":
        return float(np.clip(np.expm1(raw_value), 0, None))
    raise ValueError(f"unknown output: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap", default="outputs/shap_transformed.csv")
    parser.add_argument("--cohort", default="data/cohort.csv")
    parser.add_argument("--out", default="outputs/shap_grouped.csv")
    parser.add_argument("--example-stay", type=int, default=None)
    args = parser.parse_args()

    # loading transformed shap rows and original cohort:
    shap = pd.read_csv(args.shap)
    cohort = load_cohort(args.cohort)
    cohort_indexed = cohort.set_index("patientunitstayid", drop=False)

    # loading and normalizing input group mapping:
    try:
        raw_groups = input_groups()
    except TypeError:
        raw_groups = input_groups(cohort)
    groups = normalize_groups(raw_groups)
        # filtering groups to model feature columns only:
    feature_cols = set(get_feature_columns(cohort))
    groups = {
        name: [c for c in cols if c in feature_cols]
        for name, cols in groups.items()
    }
    groups = {name: cols for name, cols in groups.items() if cols}
    if len(groups) != 17:
        raise ValueError(f"expected 17 feature groups, got {len(groups)}: {list(groups.keys())}")
    group_names = list(groups.keys())
    input_order = {name: i for i, name in enumerate(group_names)}

    # mapping original columns to input group names:
    original_to_group = {}
    for group_name, columns in groups.items():
        for col in columns:
            if col in original_to_group:
                raise ValueError(f"column {col} in multiple groups")
            original_to_group[col] = group_name

    # mapping each transformed feature to an input group:
    def transformed_to_group(name):
        original = original_column_from_transformed(name)
        if original not in original_to_group:
            raise KeyError(f"transformed feature {name} maps to unknown original column {original}")
        return original_to_group[original]

    shap["input"] = shap["feature"].map(transformed_to_group)
    if shap["input"].isna().any():
        raise ValueError("some transformed features did not map to an input group")

    # computing base and raw prediction per stay and output:
    meta = shap.groupby(["patientunitstayid", "fold_id", "output"], as_index=False).agg(
        base_value=("base_value", "first"),
        raw_prediction=("raw_prediction", "first"),
    )

    # summing transformed-feature SHAP values into input groups:
    grouped_shap = shap.groupby(
        ["patientunitstayid", "fold_id", "output", "input"], as_index=False
    ).agg(shap_value=("shap_value", "sum"))

    # building full grid so every stay-output has all input groups:
    full = meta.merge(pd.DataFrame({"input": group_names}), how="cross")
    full = full.merge(
        grouped_shap,
        on=["patientunitstayid", "fold_id", "output", "input"],
        how="left",
    )
    full["shap_value"] = full["shap_value"].fillna(0.0)

    # selecting one readable original input value per stay and group:
    input_rows = []
    for stay_id in shap["patientunitstayid"].unique():
        row = cohort_indexed.loc[stay_id]
        for group_name, columns in groups.items():
            value, source = choose_input_value(row, group_name, columns)
            input_rows.append({
                "patientunitstayid": int(stay_id),
                "input": group_name,
                "input_value": value,
                "input_value_source": source,
            })
    input_values = pd.DataFrame(input_rows)

    full = full.merge(input_values, on=["patientunitstayid", "input"], how="left")
    full["input_order"] = full["input"].map(input_order)

    # adding display values on probability or days scale:
    full["base_value_display"] = [
        display_prediction(output, base)
        for output, base in zip(full["output"], full["base_value"])
    ]
    full["prediction"] = [
        display_prediction(output, raw)
        for output, raw in zip(full["output"], full["raw_prediction"])
    ]

    out_cols = [
        "patientunitstayid", "fold_id", "output", "input", "input_order",
        "input_value", "input_value_source", "shap_value",
        "base_value", "base_value_display", "raw_prediction", "prediction",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full[out_cols].sort_values(
        ["patientunitstayid", "output", "input_order"]
    ).to_csv(out_path, index=False)

    # validating grouped additive equality:
    check = full.groupby(["patientunitstayid", "output"], as_index=False).agg(
        sum_shap=("shap_value", "sum"),
        base_value=("base_value", "first"),
        raw_prediction=("raw_prediction", "first"),
    )
    check["diff"] = check["base_value"] + check["sum_shap"] - check["raw_prediction"]
    print(f"rows: {len(full)} expected: {len(meta) * len(group_names)}")
    print(f"unique stays: {full['patientunitstayid'].nunique()}")
    print(f"input groups: {len(group_names)}")
    print(f"max grouped additive diff: {check['diff'].abs().max():.8f}")

    # reproducing the exploratory opposite-direction screen:
    total_abs = (
        full.groupby(["patientunitstayid", "output"])["shap_value"]
        .apply(lambda s: s.abs().sum())
        .groupby("output")
        .mean()
    )
    th_m = 0.05 * total_abs["y_hosp_mortality"]
    th_l = 0.05 * total_abs["y_icu_los_days"]
    pivot = full.pivot_table(
        index=["patientunitstayid", "input"],
        columns="output",
        values="shap_value",
        aggfunc="sum",
    ).reset_index()
    mask = (
        (pivot["y_hosp_mortality"] * pivot["y_icu_los_days"] < 0)
        & (pivot["y_hosp_mortality"].abs() > th_m)
        & (pivot["y_icu_los_days"].abs() > th_l)
    )
    opposite = pivot[mask]
    print(f"mean total abs mortality: {total_abs['y_hosp_mortality']:.6f} threshold 5%: {th_m:.6f}")
    print(f"mean total abs los: {total_abs['y_icu_los_days']:.6f} threshold 5%: {th_l:.6f}")
    print(f"stays with at least one opposite input above 5%: {opposite['patientunitstayid'].nunique()} of {full['patientunitstayid'].nunique()}")
    print(f"opposite stay-input pairs: {len(opposite)}")

    if args.example_stay is not None:
        ex = full[full["patientunitstayid"] == args.example_stay]
        print(ex[out_cols].sort_values(["output", "input_order"]).to_string(index=False))


if __name__ == "__main__":
    main()