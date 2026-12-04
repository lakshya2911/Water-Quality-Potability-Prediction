"""Water Potability Predictor (Random Forest & SVM) - Streamlit App.

Single-file Streamlit application ready to push to GitHub and deploy on
Streamlit Community Cloud (or run locally with: streamlit run water_potability.py).
"""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(
    page_title="HydroCheck — Water Potability Predictor",
    page_icon="💧",
    layout="wide",
)

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

FEATURE_SPECS = [
    {
        "key": "ph",
        "label": "pH Level",
        "unit": "pH",
        "min": 0.0,
        "max": 14.0,
        "step": 0.01,
        "default": 7.08,
        "help": "Range: 0 to 14 (Recommended: 6.5 - 8.5)",
    },
    {
        "key": "Hardness",
        "label": "Hardness",
        "unit": "mg/L",
        "min": 47.432,
        "max": 323.124,
        "step": 0.1,
        "default": 196.37,
        "help": "Range: 47.432 to 323.124 mg/L",
    },
    {
        "key": "Solids",
        "label": "Solids (TDS)",
        "unit": "ppm",
        "min": 320.943,
        "max": 61227.196,
        "step": 10.0,
        "default": 20927.83,
        "help": "Range: 320.943 to 61227.196 ppm",
    },
    {
        "key": "Chloramines",
        "label": "Chloramines",
        "unit": "ppm",
        "min": 0.352,
        "max": 13.127,
        "step": 0.01,
        "default": 7.12,
        "help": "Range: 0.352 to 13.127 ppm",
    },
    {
        "key": "Sulfate",
        "label": "Sulfate",
        "unit": "mg/L",
        "min": 129.0,
        "max": 481.031,
        "step": 0.1,
        "default": 333.78,
        "help": "Range: 129 to 481.031 mg/L",
    },
    {
        "key": "Conductivity",
        "label": "Conductivity",
        "unit": "μS/cm",
        "min": 181.484,
        "max": 753.343,
        "step": 0.5,
        "default": 426.21,
        "help": "Range: 181.484 to 753.343 μS/cm",
    },
    {
        "key": "Organic_carbon",
        "label": "Organic Carbon",
        "unit": "ppm",
        "min": 2.2,
        "max": 28.3,
        "step": 0.05,
        "default": 14.28,
        "help": "Range: 2.2 to 28.3 ppm",
    },
    {
        "key": "Trihalomethanes",
        "label": "Trihalomethanes",
        "unit": "μg/L",
        "min": 0.738,
        "max": 124.0,
        "step": 0.1,
        "default": 66.40,
        "help": "Range: 0.738 to 124 μg/L",
    },
    {
        "key": "Turbidity",
        "label": "Turbidity",
        "unit": "NTU",
        "min": 1.45,
        "max": 6.739,
        "step": 0.01,
        "default": 3.97,
        "help": "Range: 1.45 to 6.739 NTU",
    },
]


def generate_demo_dataset(n_rows: int = 800, seed: int = 42) -> pd.DataFrame:
    """Create a realistic fallback dataset if water_potability.csv is not provided."""
    rng = np.random.default_rng(seed)
    ph = np.clip(rng.normal(7.08, 1.45, n_rows), 0.0, 14.0)
    hardness = np.clip(rng.normal(196.4, 32.8, n_rows), 47.432, 323.124)
    solids = np.clip(rng.normal(22014.0, 8768.0, n_rows), 320.943, 61227.196)
    chloramines = np.clip(rng.normal(7.12, 1.58, n_rows), 0.352, 13.127)
    sulfate = np.clip(rng.normal(333.8, 41.4, n_rows), 129.0, 481.031)
    conductivity = np.clip(rng.normal(426.2, 80.8, n_rows), 181.484, 753.343)
    organic_carbon = np.clip(rng.normal(14.28, 3.3, n_rows), 2.2, 28.3)
    trihalomethanes = np.clip(rng.normal(66.4, 16.1, n_rows), 0.738, 124.0)
    turbidity = np.clip(rng.normal(3.97, 0.78, n_rows), 1.45, 6.739)

    score = (
        1.4 * np.exp(-((ph - 7.1) ** 2) / 1.8)
        + 0.7 * np.exp(-((chloramines - 6.8) ** 2) / 4.0)
        + 0.6 * np.exp(-((sulfate - 325.0) ** 2) / 2200.0)
        - 0.00003 * np.maximum(solids - 26000.0, 0.0)
        - 0.25 * np.maximum(turbidity - 4.5, 0.0)
        - 0.08 * np.maximum(organic_carbon - 16.5, 0.0)
        + rng.normal(0.0, 0.35, n_rows)
    )
    potability = (score >= np.quantile(score, 0.61)).astype(int)

    df = pd.DataFrame(
        {
            "ph": np.round(ph, 3),
            "Hardness": np.round(hardness, 3),
            "Solids": np.round(solids, 3),
            "Chloramines": np.round(chloramines, 3),
            "Sulfate": np.round(sulfate, 3),
            "Conductivity": np.round(conductivity, 3),
            "Organic_carbon": np.round(organic_carbon, 3),
            "Trihalomethanes": np.round(trihalomethanes, 3),
            "Turbidity": np.round(turbidity, 3),
            "Potability": potability,
        }
    )
    for col, frac in [("ph", 0.12), ("Sulfate", 0.20), ("Trihalomethanes", 0.05)]:
        df.loc[rng.random(n_rows) < frac, col] = np.nan
    return df


@st.cache_resource
def train_models(csv_bytes: bytes | None, source_label: str) -> dict:
    """Load data and train Random Forest & SVM models (cached per dataset)."""
    if csv_bytes is not None:
        df = pd.read_csv(io.BytesIO(csv_bytes))
        is_demo = False
    else:
        df = generate_demo_dataset()
        is_demo = True

    required = set(FEATURES + ["Potability"])
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing_cols))}")

    df = df.dropna(subset=["Potability"]).copy()
    df["Potability"] = df["Potability"].astype(int)

    x = df[FEATURES]
    y = df["Potability"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=42, test_size=0.2, stratify=y
    )

    # Model 1: Random Forest
    model1 = RandomForestClassifier()
    model1.fit(x_train, y_train)
    pred1 = model1.predict(x_test)

    # Model 2: SVM Pipeline
    model2 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC())
    model2.fit(x_train, y_train)
    pred2 = model2.predict(x_test)

    clean_df = df.dropna(subset=FEATURES)
    medians = {spec["key"]: round(float(df[spec["key"]].median()), 3) for spec in FEATURE_SPECS}
    potable_rows = clean_df[clean_df["Potability"] == 1]
    non_potable_rows = clean_df[clean_df["Potability"] == 0]

    potable_preset = (
        {col: round(float(potable_rows.iloc[0][col]), 3) for col in FEATURES}
        if not potable_rows.empty
        else {spec["key"]: spec["default"] for spec in FEATURE_SPECS}
    )
    non_potable_preset = (
        {col: round(float(non_potable_rows.iloc[0][col]), 3) for col in FEATURES}
        if not non_potable_rows.empty
        else {
            "ph": 4.2,
            "Hardness": 275.0,
            "Solids": 45200.0,
            "Chloramines": 10.6,
            "Sulfate": 430.0,
            "Conductivity": 640.0,
            "Organic_carbon": 23.1,
            "Trihalomethanes": 108.0,
            "Turbidity": 5.95,
        }
    )

    return {
        "df": df,
        "source_label": source_label,
        "is_demo": is_demo,
        "n_train": len(x_train),
        "n_test": len(x_test),
        "model1": model1,
        "model2": model2,
        "acc1": accuracy_score(y_test, pred1),
        "acc2": accuracy_score(y_test, pred2),
        "report1": classification_report(y_test, pred1, output_dict=True, zero_division=0),
        "report2": classification_report(y_test, pred2, output_dict=True, zero_division=0),
        "cm1": confusion_matrix(y_test, pred1, labels=[0, 1]),
        "cm2": confusion_matrix(y_test, pred2, labels=[0, 1]),
        "presets": {
            "median": medians,
            "potable": potable_preset,
            "non_potable": non_potable_preset,
        },
    }


def load_active_dataset() -> tuple[bytes | None, str]:
    """Check sidebar upload first, then local water_potability.csv, else demo."""
    uploaded = st.sidebar.file_uploader(
        "Upload water_potability.csv",
        type=["csv"],
        help="Upload your dataset to train both models live.",
    )
    if uploaded is not None:
        return uploaded.getvalue(), uploaded.name

    local_csv = Path(__file__).resolve().parent / "water_potability.csv"
    if local_csv.exists():
        return local_csv.read_bytes(), local_csv.name

    return None, "Built-in Synthetic Demo"


def set_preset_values(values: dict[str, float]) -> None:
    for spec in FEATURE_SPECS:
        key = spec["key"]
        st.session_state[f"val_{key}"] = float(values[key])


def randomize_values() -> None:
    rng = np.random.default_rng()
    for spec in FEATURE_SPECS:
        raw = float(rng.uniform(spec["min"], spec["max"]))
        decimals = 2 if spec["step"] < 1 else 1
        st.session_state[f"val_{spec['key']}"] = round(raw, decimals)


def format_report_df(report: dict) -> pd.DataFrame:
    rows = []
    labels = {
        "0": "Not Potable (0)",
        "1": "Potable (1)",
        "macro avg": "Macro Avg",
        "weighted avg": "Weighted Avg",
    }
    for key in ["0", "1", "macro avg", "weighted avg"]:
        if key in report and isinstance(report[key], dict):
            entry = report[key]
            rows.append(
                {
                    "Class / Avg": labels[key],
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support": int(entry["support"]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("💧 HydroCheck — Water Potability Predictor")
    st.caption("Dual-model water quality classification using Random Forest & SVM")

    csv_bytes, source_label = load_active_dataset()
    # Include hash in label if bytes exist so cache key changes cleanly on new uploads
    cache_label = (
        f"{source_label}:{hashlib.md5(csv_bytes).hexdigest()[:8]}"
        if csv_bytes is not None
        else source_label
    )

    try:
        bundle = train_models(csv_bytes, cache_label)
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    df = bundle["df"]

    # Sidebar summary
    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset Status")
    st.sidebar.write(f"**Source:** {source_label}")
    st.sidebar.write(f"**Total rows:** {len(df)}")
    st.sidebar.write(f"**Train / Test:** {bundle['n_train']} / {bundle['n_test']} (80/20 stratified)")
    st.sidebar.write(f"**RF Accuracy:** {bundle['acc1']:.2%}")
    st.sidebar.write(f"**SVM Accuracy:** {bundle['acc2']:.2%}")

    if bundle["is_demo"]:
        st.warning(
            "`water_potability.csv` was not found in the repository, so models are currently "
            "trained on a built-in synthetic demo dataset. Add `water_potability.csv` to your "
            "GitHub repo or upload it in the sidebar to train on your real dataset."
        )

    # Initialize widget state once
    for spec in FEATURE_SPECS:
        st.session_state.setdefault(f"val_{spec['key']}", float(bundle["presets"]["median"][spec["key"]]))

    tab_predict, tab_eval = st.tabs(["Sample Predictor", "Model Evaluation & Metrics"])

    with tab_predict:
        p1, p2, p3, p4 = st.columns(4)
        p1.button(
            "Potable Sample",
            width="stretch",
            on_click=set_preset_values,
            args=(bundle["presets"]["potable"],),
        )
        p2.button(
            "Non-Potable Sample",
            width="stretch",
            on_click=set_preset_values,
            args=(bundle["presets"]["non_potable"],),
        )
        p3.button(
            "Dataset Median",
            width="stretch",
            on_click=set_preset_values,
            args=(bundle["presets"]["median"],),
        )
        p4.button(
            "Randomize",
            width="stretch",
            on_click=randomize_values,
        )

        st.subheader("Water Quality Parameters")
        cols = st.columns(3)
        sample_values: dict[str, float] = {}
        for idx, spec in enumerate(FEATURE_SPECS):
            with cols[idx % 3]:
                sample_values[spec["key"]] = st.number_input(
                    f"{spec['label']} ({spec['unit']})",
                    min_value=float(spec["min"]),
                    max_value=float(spec["max"]),
                    step=float(spec["step"]),
                    help=spec["help"],
                    key=f"val_{spec['key']}",
                )

        sample_df = pd.DataFrame([sample_values], columns=FEATURES)
        rf_pred = int(bundle["model1"].predict(sample_df)[0])
        rf_proba = bundle["model1"].predict_proba(sample_df)[0]
        rf_potable_prob = float(rf_proba[1]) if len(rf_proba) > 1 else float(rf_pred)

        svm_pred = int(bundle["model2"].predict(sample_df)[0])
        svm_margin = float(bundle["model2"].decision_function(sample_df)[0])
        svm_score = 1.0 / (1.0 + math.exp(-svm_margin))

        st.markdown("---")
        st.subheader("Prediction Results")

        if rf_pred == svm_pred == 1:
            st.success("**Consensus: Potable Water (1)** — Both Random Forest and SVM predict this sample is safe to drink.")
        elif rf_pred == svm_pred == 0:
            st.error("**Consensus: Not Potable (0)** — Both Random Forest and SVM flag this sample as non-potable.")
        else:
            st.warning(
                f"**Models Disagree** — Random Forest predicts **{'Potable' if rf_pred == 1 else 'Not Potable'} ({rf_pred})**, "
                f"while SVM predicts **{'Potable' if svm_pred == 1 else 'Not Potable'} ({svm_pred})**."
            )

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            with st.container(border=True):
                st.markdown("#### Model 1: Random Forest")
                st.metric(
                    label="Predicted Potability",
                    value=f"{'Potable (1)' if rf_pred == 1 else 'Not Potable (0)'}",
                    delta=f"Potable probability: {rf_potable_prob:.1%}",
                )
                st.progress(min(max(rf_potable_prob, 0.0), 1.0))

        with res_col2:
            with st.container(border=True):
                st.markdown("#### Model 2: SVM Pipeline")
                st.metric(
                    label="Predicted Potability",
                    value=f"{'Potable (1)' if svm_pred == 1 else 'Not Potable (0)'}",
                    delta=f"Decision margin: {svm_margin:+.3f}",
                )
                st.progress(min(max(svm_score, 0.0), 1.0))

    with tab_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Samples", len(df))
        m2.metric("Potable (1)", int((df["Potability"] == 1).sum()))
        m3.metric("Random Forest Accuracy", f"{bundle['acc1']:.2%}")
        m4.metric("SVM Accuracy", f"{bundle['acc2']:.2%}")

        ev1, ev2 = st.columns(2)
        with ev1:
            st.markdown("#### Model 1: Random Forest")
            st.caption("Confusion Matrix")
            cm1_df = pd.DataFrame(
                bundle["cm1"],
                index=["Actual 0", "Actual 1"],
                columns=["Pred 0", "Pred 1"],
            )
            st.dataframe(cm1_df)
            st.caption("Classification Report")
            st.dataframe(format_report_df(bundle["report1"]), hide_index=True)

        with ev2:
            st.markdown("#### Model 2: SVM (`SimpleImputer → StandardScaler → SVC`)")
            st.caption("Confusion Matrix")
            cm2_df = pd.DataFrame(
                bundle["cm2"],
                index=["Actual 0", "Actual 1"],
                columns=["Pred 0", "Pred 1"],
            )
            st.dataframe(cm2_df)
            st.caption("Classification Report")
            st.dataframe(format_report_df(bundle["report2"]), hide_index=True)

        st.markdown("#### Random Forest Feature Importance")
        imp_df = (
            pd.DataFrame(
                {
                    "Feature": FEATURES,
                    "Importance": bundle["model1"].feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .set_index("Feature")
        )
        st.bar_chart(imp_df)


if __name__ == "__main__":
    main()
