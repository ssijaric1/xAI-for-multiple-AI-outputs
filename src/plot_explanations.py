import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

OUTPUTS = ["y_hosp_mortality", "y_prolonged_icu_stay", "y_icu_los_days"]
OUTPUT_LABELS = {
    "y_hosp_mortality": "Hospital mortality risk",
    "y_prolonged_icu_stay": "Prolonged ICU stay risk",
    "y_icu_los_days": "Length of stay",
}
OUTPUT_SHORT_LABELS = {
    "y_hosp_mortality": "Mortality",
    "y_prolonged_icu_stay": "Prolonged stay",
    "y_icu_los_days": "Length of stay",
}
BINARY_INPUTS = {
    "surgery",
    "lactate_measured",
    "mechanical_ventilation",
    "vasopressors",
    "dialysis",
}
INPUT_LABELS = {
    "age": "Age",
    "bmi": "BMI",
    "surgery": "Surgery",
    "admission_group": "Admission group",
    "heart_rate": "Heart rate",
    "respiratory_rate": "Respiratory rate",
    "spo2": "SpO2",
    "systolic_bp": "Systolic blood pressure",
    "temperature": "Temperature",
    "gcs": "GCS",
    "creatinine": "Creatinine",
    "sodium": "Sodium",
    "glucose": "Glucose",
    "lactate_measured": "Lactate measured",
    "mechanical_ventilation": "Mechanical ventilation",
    "vasopressors": "Vasopressors",
    "dialysis": "Dialysis",
}


def format_scaled_value(value):
    # formatting small scaled values without negative zero:
    if abs(value) < 0.005:
        return "0.00"
    return f"{value:+.2f}"


def format_binary_value(value):
    # converting binary model inputs to yes or no:
    text = str(value).strip().lower()
    if text in ("1", "1.0", "true", "yes"):
        return "yes"
    if text in ("0", "0.0", "false", "no"):
        return "no"
    return str(value)


def format_input_label(name, value, source):
    # building one readable row label from input, value and source column:
    pretty = INPUT_LABELS.get(name, name.replace("_", " ").capitalize())
    shown = format_binary_value(value) if name in BINARY_INPUTS else value
    suffix = ""
    if source != name:
        if source.endswith("_median"):
            suffix = " (median)"
        elif source.endswith("_p5"):
            suffix = " (p5)"
        elif source.endswith("_p95"):
            suffix = " (p95)"
        elif source.endswith("_iqr"):
            suffix = " (iqr)"
        elif source.endswith("_trend"):
            suffix = " (trend)"
        else:
            suffix = f" ({source})"
    return f"{pretty}{suffix} = {shown}"


def format_base_prediction(output, base_display, prediction):
    # formatting baseline and this-stay values in probability or days:
    if output == "y_icu_los_days":
        return f"baseline (avg features): {base_display:.2f} days -> this stay: {prediction:.2f} days"
    return f"baseline (avg features): {base_display * 100:.2f}% -> this stay: {prediction * 100:.2f}%"


def format_short_prediction(output, base_display, prediction):
    # formatting compact baseline to this-stay text:
    if output == "y_icu_los_days":
        return f"Length of stay: {base_display:.2f} -> {prediction:.2f} days"
    return f"{OUTPUT_SHORT_LABELS[output]}: {base_display * 100:.2f}% -> {prediction * 100:.2f}%"


def compute_output_scales(df):
    # computing per-output mean total absolute shap as display scale:
    stay_totals = (
        df.groupby(["patientunitstayid", "output"])["shap_value"]
        .apply(lambda s: np.abs(s).sum())
        .groupby("output")
        .mean()
    )
    return stay_totals


def find_conflict_stay(df, scales, threshold=0.05):
    # finding a test stay with strong opposite mortality and los pushes:
    pivot = df.pivot_table(
        index=["patientunitstayid", "input"],
        columns="output",
        values="shap_value",
        aggfunc="sum",
    ).reset_index()
    th_m = threshold * scales["y_hosp_mortality"]
    th_l = threshold * scales["y_icu_los_days"]
    mask = (
        (pivot["y_hosp_mortality"] * pivot["y_icu_los_days"] < 0)
        & (pivot["y_hosp_mortality"].abs() >= th_m)
        & (pivot["y_icu_los_days"].abs() >= th_l)
    )
    opp = pivot[mask].copy()
    if opp.empty:
        raise ValueError("no mortality vs los conflict stay found")
    opp["score"] = np.minimum(
        opp["y_hosp_mortality"].abs() / scales["y_hosp_mortality"],
        opp["y_icu_los_days"].abs() / scales["y_icu_los_days"],
    )
    best = opp.loc[opp["score"].idxmax()]
    stay_id = int(best["patientunitstayid"])
    stay_opp = opp[opp["patientunitstayid"] == stay_id].sort_values("score", ascending=False)
    return stay_id, stay_opp


def prepare_stay_data(df, stay_id, scales):
    # selecting one stay and checking identical inputs across outputs:
    stay = df[df["patientunitstayid"] == stay_id].copy()
    if stay.empty:
        raise ValueError(f"stay {stay_id} not found in {len(df)} rows")

    first_output = OUTPUTS[0]
    order_rows = stay[stay["output"] == first_output].sort_values("input_order")
    input_names = order_rows["input"].tolist()
    input_values = order_rows["input_value"].astype(str).tolist()
    sources = order_rows["input_value_source"].astype(str).tolist()
    labels = [
        format_input_label(n, v, s)
        for n, v, s in zip(input_names, input_values, sources)
    ]

    for out in OUTPUTS:
        out_rows = stay[stay["output"] == out].sort_values("input_order")
        if out_rows["input"].tolist() != input_names:
            raise ValueError(f"input order differs for output {out}")
        if out_rows["input_value"].astype(str).tolist() != input_values:
            raise ValueError(f"input values differ for output {out}")
        if out_rows["input_value_source"].astype(str).tolist() != sources:
            raise ValueError(f"input value sources differ for output {out}")

    scaled = stay.copy()
    scaled["scaled_shap"] = scaled["shap_value"] / scaled["output"].map(scales)

    max_abs = float(scaled["scaled_shap"].abs().max())
    xlim = max_abs * 1.35 if max_abs > 0 else 1.0

    text_parts = {}
    for out in OUTPUTS:
        row = stay[stay["output"] == out].iloc[0]
        base_disp = float(row["base_value_display"])
        pred = float(row["prediction"])
        text_parts[out] = format_base_prediction(out, base_disp, pred)

    return scaled, input_names, labels, max_abs, xlim, text_parts


def draw_separate_charts(scaled, labels, xlim, text_parts, stay_id, out_dir):
    # drawing one separate bar chart per output with shared scale:
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-xlim, vmax=xlim)
    paths = []
    footer = (
        "Baseline = model output at average feature values. 1 = average total push for that output.\n"
        "Bars sum all model columns per input (incl. missing indicators); shown value is the median where available."
    )

    for out in OUTPUTS:
        rows = scaled[scaled["output"] == out].sort_values("input_order")
        vals = rows["scaled_shap"].to_numpy()
        y = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(8, 7.5))
        ax.barh(y, vals, color=cmap(norm(vals)))
        offset = 0.01 * xlim
        for yi, v in zip(y, vals):
            # adding same numeric labels as joint chart:
            ax.text(
                v + (offset if v >= 0 else -offset),
                yi,
                format_scaled_value(v),
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=8,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlim(-xlim, xlim)
        ax.set_xlabel("Relative push (1 = typical total push)")
        ax.set_title(f"{OUTPUT_LABELS[out]}\n{text_parts[out]}")
        fig.text(0.02, 0.01, footer, fontsize=8, linespacing=1.25)
        plt.tight_layout(rect=(0, 0.07, 1, 1))

        path = Path(out_dir) / f"separate_{stay_id}_{out}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


def draw_joint_chart(scaled, labels, xlim, text_parts, stay_id, out_dir):
    # drawing three bar panels side by side sharing input rows:
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-xlim, vmax=xlim)
    footer = (
        "Baseline = model output at average feature values. 1 = average total push for that output.\n"
        "Bars sum all model columns per input (incl. missing indicators); shown value is the median where available."
    )

    fig, axes = plt.subplots(1, len(OUTPUTS), figsize=(18, 7.5), sharey=True)
    y = np.arange(len(labels))
    offset = 0.01 * xlim

    for idx, (out, ax) in enumerate(zip(OUTPUTS, axes)):
        rows = scaled[scaled["output"] == out].sort_values("input_order")
        vals = rows["scaled_shap"].to_numpy()
        ax.barh(y, vals, color=cmap(norm(vals)))
        for yi, v in zip(y, vals):
            # adding same numeric labels as separate chart:
            ax.text(
                v + (offset if v >= 0 else -offset),
                yi,
                format_scaled_value(v),
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=8,
            )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlim(-xlim, xlim)
        ax.set_xlabel("Relative push (1 = typical total push)")
        ax.set_title(f"{OUTPUT_LABELS[out]}\n{text_parts[out]}")
        if idx == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=9)
            ax.invert_yaxis()

    fig.text(0.02, 0.01, footer, fontsize=8, linespacing=1.25)
    plt.tight_layout(rect=(0, 0.07, 1, 1))

    path = Path(out_dir) / f"joint_{stay_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_for_stay(df, stay_id, scales, out_dir):
    # drawing separate and joint charts for one stay:
    scaled, input_names, labels, max_abs, xlim, text_parts = prepare_stay_data(
        df, stay_id, scales
    )
    print(f"stay {stay_id}: {len(input_names)} inputs, max abs scaled {max_abs:.4f}")
    for out in OUTPUTS:
        print(f"{out}: {text_parts[out]}")
    sep_paths = draw_separate_charts(scaled, labels, xlim, text_parts, stay_id, out_dir)
    joint_path = draw_joint_chart(scaled, labels, xlim, text_parts, stay_id, out_dir)
    print("wrote separate charts:")
    for p in sep_paths:
        print(str(p))
    print(f"wrote joint chart: {joint_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap", default="outputs/shap_grouped.csv")
    parser.add_argument("--stay", type=int, default=152954)
    parser.add_argument("--out-dir", default="outputs/charts")
    parser.add_argument("--skip-conflict-test", action="store_true")
    args = parser.parse_args()

    # loading grouped shap file only:
    df = pd.read_csv(args.shap)

    # computing per-output display scales from all stays:
    scales = compute_output_scales(df)
    print("per-output display scales (mean total absolute SHAP):")
    print(scales.to_string())

    # drawing requested example stay:
    draw_for_stay(df, args.stay, scales, args.out_dir)

    # drawing one conflict test stay unless skipped:
    if not args.skip_conflict_test:
        conflict_id, conflict_pairs = find_conflict_stay(df, scales)
        print(f"conflict test stay (testing only, not a final study patient): {conflict_id}")
        print(
            conflict_pairs[["input", "y_hosp_mortality", "y_icu_los_days", "score"]]
            .head(5)
            .to_string(index=False)
        )
        draw_for_stay(df, conflict_id, scales, args.out_dir)


if __name__ == "__main__":
    main()