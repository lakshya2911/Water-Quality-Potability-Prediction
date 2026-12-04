# 💧 Water Potability Checker

A Streamlit web app that predicts whether water is safe to drink. Enter nine water quality measurements and two machine learning models, **Random Forest** and **SVM**, return a potable / not potable verdict with a probability score.

## Features

- Input form for pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes and turbidity
- Inputs bounded to the dataset's ranges, with median defaults
- Side-by-side predictions and probabilities from both models
- Model performance tab: accuracy, confusion matrix, classification report
- Dataset tab: data preview, class balance and missing values chart
- Missing values handled with median imputation

## Project structure

```
.
├── app.py                  # Streamlit app
├── water_potability.csv    # Dataset (you must add this)
├── requirements.txt
└── README.md
```

## Setup

1. Clone or download this folder.
2. Place `water_potability.csv` in the same folder as `app.py`. The Kaggle "Water Potability" dataset works.
3. (Optional) Create a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Run

```
streamlit run app.py
```

The app opens at http://localhost:8501.

## How it works

- Data is split 80/20 with `random_state=42`, stratified on `Potability`.
- **Random Forest:** `SimpleImputer(median)` then `RandomForestClassifier`.
- **SVM:** `SimpleImputer(median)`, `StandardScaler`, then `SVC(probability=True)`.
- Models are trained once on startup and cached.

## Input ranges

| Feature | Unit | Range |
|---|---|---|
| pH | - | 0 to 14 |
| Hardness | mg/L | 47.432 to 323.124 |
| Solids | ppm | 320.943 to 61227.196 |
| Chloramines | ppm | 0.352 to 13.127 |
| Sulfate | mg/L | 129 to 481.031 |
| Conductivity | μS/cm | 181.484 to 753.343 |
| Organic carbon | ppm | 2.2 to 28.3 |
| Trihalomethanes | μg/L | 0.738 to 124 |
| Turbidity | NTU | 1.45 to 6.739 |

## Disclaimer

This is a demo project trained on a public dataset. It is not a substitute for laboratory water testing.
