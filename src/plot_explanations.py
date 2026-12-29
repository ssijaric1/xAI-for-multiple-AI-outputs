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
    "y_icu_los_days": "ICU length of stay",
}
OUTPUT_SHORT_LABELS = {
    "y_hosp_mortality": "Mortality",
    "y_prolonged_icu_stay": "Prolonged stay",
    "y_icu_los_days": "LOS (days)",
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


def format_input_label(name, value):
    # building one readable row label from input name and value:
    pretty = INPUT_LABELS.get(name, name.replace("_", " ").capitalize())
    return f"{pretty} = {value}"


def format_base_prediction(output, base_display, prediction):
    # formatting base and predicted values in probability or days:
    if output == "y_icu_los_days":
        return f"base {base_display:.2f} days -> predicted {prediction:.2f} days"
    return f"base risk {base_display * 100:.2f}% -> predicted risk {prediction * 100:.2f}%"


def format_short_prediction(output, base_display, prediction):
    # formatting compact base to prediction text for footer:
    if output == "y_icu_los_days":
        return f"LOS: {base_display:.2f} -> {prediction:.2f} days"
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


def prepare_stay_data(df, stay_id, scales):
    # selecting one stay and checking identical inputs across outputs:
    stay = df[df["patientunitstayid"] == stay_id].copy()
    if stay.empty:
        raise ValueError(f"stay {stay_id} not found in {len(df)} rows")

    first_output = OUTPUTS[0]
    order_rows = stay[stay["output"] == first_output].sort_values("input_order")
    input_names = order_rows["input"].tolist()
    input_values = order_rows["input_value"].astype(str).tolist()
    labels = [format_input_label(n, v) for n, v in zip(input_names, input_values)]

    for out in OUTPUTS:
        out_rows = stay[stay["output"] == out].sort_values("input_order")
        if out_rows["input"].tolist() != input_names:
            raise ValueError(f"input order differs for output {out}")
        if out_rows["input_value"].astype(str).tolist() != input_values:
            raise ValueError(f"input values differ for output {out}")

    scaled = stay.copy()
    scaled["scaled_shap"] = scaled["shap_value"] / scaled["output"].map(scales)

    max_abs = float(scaled["scaled_shap"].abs().max())
    xlim = max_abs * 1.35 if max_abs > 0 else 1.0

    text_parts = {}
    short_parts = {}
    for out in OUTPUTS:
        row = stay[stay["output"] == out].iloc[0]
        base_disp = float(row["base_value_display"])
        pred = float(row["prediction"])
        text_parts[out] = format_base_prediction(out, base_disp, pred)
        short_parts[out] = format_short_prediction(out, base_disp, pred)

    return scaled, input_names, labels, max_abs, xlim, text_parts, short_parts


def draw_separate_charts(scaled, labels, xlim, text_parts, stay_id, out_dir):
    # drawing one separate bar chart per output with shared scale:
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-xlim, vmax=xlim)
    paths = []

    for out in OUTPUTS:
        rows = scaled[scaled["output"] == out].sort_values("input_order")
        vals = rows["scaled_shap"].to_numpy()
        y = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(8, 7))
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
        fig.text(
            0.02,
            0.01,
            "1 = average total push for this output. Base and predicted values are in real units.",
            fontsize=8,
        )
        plt.tight_layout(rect=(0, 0.04, 1, 1))

        path = Path(out_dir) / f"separate_{stay_id}_{out}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    return paths


def draw_joint_chart(scaled, labels, xlim, text_parts, short_parts, stay_id, out_dir):
    # drawing one heatmap with inputs as rows and outputs side by side:
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-xlim, vmax=xlim)

    matrix = np.zeros((len(labels), len(OUTPUTS)))
    for j, out in enumerate(OUTPUTS):
        rows = scaled[scaled["output"] == out].sort_values("input_order")
        matrix[:, j] = rows["scaled_shap"].to_numpy()

    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xticks(np.arange(len(OUTPUTS)))
    ax.set_xticklabels([OUTPUT_SHORT_LABELS[o] for o in OUTPUTS], fontsize=9)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            # using same rounded numeric labels as separate charts:
            ax.text(
                j, i, format_scaled_value(matrix[i, j]),
                ha="center", va="center", fontsize=8,
                color="black",
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Relative push (1 = typical total push)")
    ax.set_title(f"Joint explanation for stay {stay_id}")

    footer = "\n".join(
        f"{short_parts[o]}" for o in OUTPUTS
    ) + "\n1 = average total push for that output."
    fig.text(0.02, 0.01, footer, fontsize=8, linespacing=1.25)
    plt.tight_layout(rect=(0, 0.08, 1, 1))

    path = Path(out_dir) / f"joint_{stay_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap", default="outputs/shap_grouped.csv")
    parser.add_argument("--stay", type=int, default=152954)
    parser.add_argument("--out-dir", default="outputs/charts")
    args = parser.parse_args()

    # loading grouped shap file only:
    df = pd.read_csv(args.shap)

    # computing per-output display scales from all stays:
    scales = compute_output_scales(df)
    print("per-output display scales (mean total absolute SHAP):")
    print(scales.to_string())

    scaled, input_names, labels, max_abs, xlim, text_parts, short_parts = prepare_stay_data(
        df, args.stay, scales
    )

    # printing values that both presentations will use:
    print(f"stay {args.stay}: {len(input_names)} inputs, max abs scaled {max_abs:.4f}")
    for out in OUTPUTS:
        rows = scaled[scaled["output"] == out].sort_values("input_order")
        print(f"{out}: {text_parts[out]}")
        print(rows[["input", "input_value", "shap_value", "scaled_shap"]].to_string(index=False))

    # drawing both presentations from the same prepared data:
    sep_paths = draw_separate_charts(scaled, labels, xlim, text_parts, args.stay, args.out_dir)
    joint_path = draw_joint_chart(scaled, labels, xlim, text_parts, short_parts, args.stay, args.out_dir)

    print("wrote separate charts:")
    for p in sep_paths:
        print(str(p))
    print(f"wrote joint chart: {joint_path}")


if __name__ == "__main__":
    main()