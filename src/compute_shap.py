import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from preprocessing import OUTPUT_COLUMNS, load_cohort, split_Xy


def to_dense(matrix):
    # converting sparse output to dense for small tables:
    return matrix.toarray() if issparse(matrix) else np.asarray(matrix)


def unpack_fold_models(models_dir, fold_id, outputs):
    # loading one fold file and checking which outputs it contains:
    path = Path(models_dir) / f"fold_{fold_id}.joblib"
    obj = joblib.load(path)
    if isinstance(obj, dict):
        missing = [o for o in outputs if o not in obj]
        if missing:
            raise KeyError(f"fold {fold_id} missing outputs {missing}; keys={list(obj.keys())}")
        return {o: obj[o] for o in outputs}
    if isinstance(obj, (list, tuple)):
        if len(obj) != len(outputs):
            raise ValueError(f"fold {fold_id} has {len(obj)} models, expected {len(outputs)}")
        return dict(zip(outputs, obj))
    raise TypeError(f"fold {fold_id} file contains unsupported object: {type(obj)}")


def unwrap_pipeline(pipe):
    # unwrapping transformed target regressor to inner pipeline:
    if isinstance(pipe, TransformedTargetRegressor):
        inner = getattr(pipe, "regressor_", pipe.regressor)
        return inner
    return pipe


def linear_shap_components(pipe, X_train, X_test):
    # extracting preprocessor and estimator from the fold pipeline:
    inner = unwrap_pipeline(pipe)
    pre = inner.named_steps["pre"]
    model = inner.named_steps["model"]

    # transforming train and test with the fold-fitted preprocessor:
    Xtr = to_dense(pre.transform(X_train))
    Xte = to_dense(pre.transform(X_test))

    # computing training-fold mean in transformed space:
    mean = Xtr.mean(axis=0)

    # reading coefficients for linear models:
    if isinstance(model, LogisticRegression):
        coef = model.coef_.ravel()
        intercept = float(model.intercept_[0])
    elif isinstance(model, Ridge):
        coef = model.coef_.ravel()
        intercept = float(model.intercept_)
    else:
        raise TypeError(f"unsupported inner model type: {type(model)}")

    # computing exact linear SHAP values for each test row:
    shap_values = (Xte - mean) * coef

    # computing base value as intercept plus mean contribution:
    base_value = intercept + float(np.dot(mean, coef))

    # getting raw model prediction on the model scale:
    if hasattr(model, "decision_function"):
        raw_prediction = np.asarray(model.decision_function(Xte)).ravel()
    else:
        raw_prediction = np.asarray(model.predict(Xte)).ravel()

    return {
        "pre": pre,
        "model": model,
        "inner": inner,
        "coef": coef,
        "intercept": intercept,
        "mean": mean,
        "shap_values": shap_values,
        "base_value": base_value,
        "raw_prediction": raw_prediction,
        "Xte": Xte,
    }


def validate_components(components):
    # checking additive equality between base plus SHAP sum and raw prediction:
    reconstructed = components["base_value"] + components["shap_values"].sum(axis=1)
    max_abs_diff = float(np.max(np.abs(reconstructed - components["raw_prediction"])))
    return max_abs_diff


def walkthrough_for_stay(cohort, X, folds_map, models_dir, stay_id):
    # finding fold id for the selected stay:
    row = cohort.loc[cohort["patientunitstayid"] == stay_id]
    if row.empty:
        raise ValueError(f"stay {stay_id} not found")
    row_index = row.index[0]
    fold_id = int(folds_map.loc[row_index])
    fold_models = unpack_fold_models(models_dir, fold_id, OUTPUT_COLUMNS)

    # separating train and test rows for this fold:
    train_mask = folds_map != fold_id
    test_mask = folds_map == fold_id
    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    print(f"walkthrough for stay {stay_id}, fold {fold_id}")
    print(f"row index {row_index}")
    for output in OUTPUT_COLUMNS:
        pipe = fold_models[output]
        comp = linear_shap_components(pipe, X_train, X_test)
        pre = comp["pre"]
        model = comp["model"]
        names = pre.get_feature_names_out()

        # locating the row of this stay in the test set:
        pos = list(X_test.index).index(row_index)
        contrib = comp["shap_values"][pos]
        raw = comp["raw_prediction"][pos]
        base = comp["base_value"]
        sum_contrib = float(contrib.sum())
        reconstructed = base + sum_contrib

        print("\n" + "=" * 70)
        print(f"output: {output}")
        print(f"base value: {base:.6f}")
        print(f"raw prediction: {raw:.6f}")
        print(f"sum of contributions: {sum_contrib:.6f}")
        print(f"base + sum: {reconstructed:.6f}")
        print(f"difference: {reconstructed - raw:.8f}")

        # printing a small table of the largest contributions:
        table = pd.DataFrame({
            "feature": names,
            "transformed_value": comp["Xte"][pos],
            "training_mean": comp["mean"],
            "coef": comp["coef"],
            "shap": contrib,
        })
        table["abs_shap"] = table["shap"].abs()
        table = table.sort_values("abs_shap", ascending=False).head(10)
        print(table[["feature", "coef", "transformed_value", "training_mean", "shap"]].to_string(index=False))

        # showing one exact contribution calculation:
        top = table.iloc[0]
        calc = top["coef"] * (top["transformed_value"] - top["training_mean"])
        print(f"example: {top['feature']} -> {top['coef']:.6f} * ({top['transformed_value']:.6f} - {top['training_mean']:.6f}) = {calc:.6f}")

        if isinstance(model, LogisticRegression):
            proba = 1 / (1 + np.exp(-raw))
            model_proba = float(pipe.predict_proba(X_test.iloc[[pos]])[:, 1][0])
            print(f"probability from raw: {proba:.6f}, model predict_proba: {model_proba:.6f}")
        elif isinstance(model, Ridge):
            days = float(np.clip(np.expm1(raw), 0, None))
            model_days = float(pipe.predict(X_test.iloc[[pos]])[0])
            print(f"days from raw: {days:.6f}, model predict: {model_days:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="data/cohort.csv")
    parser.add_argument("--folds", default="data/folds.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", default="outputs/shap_transformed.csv")
    parser.add_argument("--walkthrough-stay", type=int, default=None)
    args = parser.parse_args()

    # loading cohort and fold assignments:
    cohort = load_cohort(args.cohort)
    X, y = split_Xy(cohort)
    folds = pd.read_csv(args.folds)

    # mapping each stay to its fold:
    folds_map = cohort["patientunitstayid"].map(
        folds.set_index("patientunitstayid")["fold_id"]
    )
    if folds_map.isna().any():
        missing = cohort.loc[folds_map.isna(), "patientunitstayid"].head().tolist()
        raise ValueError(f"folds missing for stays: {missing}")

    rows = []
    validation_rows = []

    # looping over folds and outputs:
    for fold_id in sorted(folds["fold_id"].unique()):
        fold_models = unpack_fold_models(args.models_dir, fold_id, OUTPUT_COLUMNS)
        train_mask = folds_map != fold_id
        test_mask = folds_map == fold_id
        X_train = X.loc[train_mask]
        X_test = X.loc[test_mask]

        for output in OUTPUT_COLUMNS:
            pipe = fold_models[output]
            comp = linear_shap_components(pipe, X_train, X_test)
            max_diff = validate_components(comp)
            validation_rows.append({
                "fold_id": fold_id,
                "output": output,
                "n_test": len(X_test),
                "max_abs_diff": max_diff,
            })

            # collecting long-format rows for this fold and output:
            names = comp["pre"].get_feature_names_out()
            shap_values = comp["shap_values"]
            Xte = comp["Xte"]
            stay_ids = cohort.loc[test_mask, "patientunitstayid"].to_numpy()
            for i, stay_id in enumerate(stay_ids):
                for j, name in enumerate(names):
                    rows.append({
                        "patientunitstayid": int(stay_id),
                        "fold_id": int(fold_id),
                        "output": output,
                        "feature": name,
                        "value_transformed": float(Xte[i, j]),
                        "shap_value": float(shap_values[i, j]),
                        "base_value": float(comp["base_value"]),
                        "raw_prediction": float(comp["raw_prediction"][i]),
                    })

    # saving the long-format transformed SHAP table:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)

    validation_df = pd.DataFrame(validation_rows)
    print(validation_df.to_string(index=False))
    print(f"max abs diff overall: {validation_df['max_abs_diff'].max():.8f}")
    print(f"wrote {len(rows)} rows to {out_path}")

    # choosing a stay for the walkthrough:
    stay_id = args.walkthrough_stay
    if stay_id is None:
        first_fold = sorted(folds["fold_id"].unique())[0]
        stay_id = int(cohort.loc[folds_map == first_fold, "patientunitstayid"].iloc[0])
    walkthrough_for_stay(cohort, X, folds_map, args.models_dir, stay_id)


if __name__ == "__main__":
    main()