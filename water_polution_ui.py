import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Water Potability Checker", page_icon="💧", layout="wide")

FEATURES = {
    "ph": ("pH", ""),
    "Hardness": ("Hardness", "mg/L"),
    "Solids": ("Solids", "ppm"),
    "Chloramines": ("Chloramines", "ppm"),
    "Sulfate": ("Sulfate", "mg/L"),
    "Conductivity": ("Conductivity", "μS/cm"),
    "Organic_carbon": ("Organic carbon", "ppm"),
    "Trihalomethanes": ("Trihalomethanes", "μg/L"),
    "Turbidity": ("Turbidity", "NTU"),
}
COLS = list(FEATURES.keys())


@st.cache_data
def load_data():
    return pd.read_csv("water_potability.csv")


@st.cache_resource
def train_models():
    df = load_data()
    x, y = df[COLS], df["Potability"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=42, test_size=0.2, stratify=y
    )

    models = {
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
        ),
        "SVM": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, random_state=42)
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "report": pd.DataFrame(classification_report(y_test, pred, output_dict=True)).T,
            "cm": pd.DataFrame(
                confusion_matrix(y_test, pred),
                index=["Actual: Not potable", "Actual: Potable"],
                columns=["Pred: Not potable", "Pred: Potable"],
            ),
        }
    return models, results


try:
    df = load_data()
except FileNotFoundError:
    st.error("`water_potability.csv` not found. Put it in the same folder as this app.")
    st.stop()

with st.spinner("Training models..."):
    models, results = train_models()

st.title("💧 Water Potability Checker")
st.caption("Enter water quality measurements and see whether two ML models predict the water is safe to drink.")

tab_predict, tab_perf, tab_data = st.tabs(["Predict", "Model performance", "Dataset"])

# ---------------- Predict ----------------
with tab_predict:
    stats = df[COLS].describe()
    values = {}
    cols = st.columns(3)
    for i, (key, (label, unit)) in enumerate(FEATURES.items()):
        lo, hi = float(stats.loc["min", key]), float(stats.loc["max", key])
        if key == "ph":
            lo, hi = 0.0, 14.0
        default = float(df[key].median())
        with cols[i % 3]:
            values[key] = st.number_input(
                f"{label} ({unit})" if unit else label,
                min_value=lo,
                max_value=hi,
                value=min(max(default, lo), hi),
                help=f"Dataset range: {lo:.3f} to {hi:.3f}",
            )

    if st.button("Check potability", type="primary", use_container_width=True):
        sample = pd.DataFrame([values], columns=COLS)
        st.subheader("Results")
        res_cols = st.columns(len(models))
        for col, (name, model) in zip(res_cols, models.items()):
            pred = int(model.predict(sample)[0])
            prob = float(model.predict_proba(sample)[0][1])
            with col:
                st.markdown(f"#### {name}")
                if pred == 1:
                    st.success("Potable (safe to drink)")
                else:
                    st.error("Not potable")
                st.metric("Probability potable", f"{prob:.1%}")
                st.progress(prob)
        st.caption("This is a demo model trained on a public dataset, not a substitute for lab testing.")

# ---------------- Performance ----------------
with tab_perf:
    perf_cols = st.columns(len(results))
    for col, (name, r) in zip(perf_cols, results.items()):
        with col:
            st.markdown(f"#### {name}")
            st.metric("Test accuracy", f"{r['accuracy']:.2%}")
            st.markdown("**Confusion matrix**")
            st.dataframe(r["cm"])
            st.markdown("**Classification report**")
            st.dataframe(r["report"].round(3))

# ---------------- Dataset ----------------
with tab_data:
    st.write(f"{len(df)} rows, {df['Potability'].mean():.1%} potable")
    st.dataframe(df.head(100))
    st.markdown("**Missing values per column**")
    st.bar_chart(df.isna().sum())