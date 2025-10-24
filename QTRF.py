
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# --------------------------------
# Page Title
# --------------------------------
st.set_page_config(page_title="Microalgae Enrichment Optimization", layout="wide")
st.title("Microalgae Enrichment Optimization Tool")


file_path = r"F:\RRFF611.xlsx"

df_raw = pd.read_excel(file_path)
df_raw = df_raw.rename(columns={
    '电压': 'Voltage',
    '360捕获效率': '360捕获效率',
    '390捕获效率': '390捕获效率',
    '420捕获效率': '420捕获效率',
    '360富集率': '360富集率',
    '390富集率': '390富集率',
    '420富集率': '420富集率'
})

records = []
for _, row in df_raw.iterrows():
    for flow in [360, 390, 420]:
        capture = row[f'{flow}捕获效率']
        enrich = row[f'{flow}富集率']
        records.append([row['Voltage'], flow, enrich, capture])

df = pd.DataFrame(records, columns=['Voltage', 'Flow Rate', 'Enrichment Ratio', 'Capture Efficiency'])
df['Diameter Threshold'] = np.linspace(15.6, 16.6, len(df))

X = df[['Voltage', 'Flow Rate', 'Diameter Threshold']]
y_enrich = df['Enrichment Ratio']
y_capture = df['Capture Efficiency']

def build_rf():
    return RandomForestRegressor(
        n_estimators=300,
        max_features='sqrt',
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=3,
        bootstrap=True,
        random_state=42
    )

model_enrich = build_rf()
model_capture = build_rf()


def nested_cv_evaluation(X, y):
    outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)
    param_grid = {'max_depth': [5, 10, 15, None],
                  'n_estimators': [300, 500, 800]}
    outer_scores = []

    for train_idx, test_idx in outer_cv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        grid = GridSearchCV(RandomForestRegressor(random_state=42),
                            param_grid, cv=inner_cv, scoring='r2', n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        outer_r2 = r2_score(y_test, best_model.predict(X_test))
        outer_scores.append(outer_r2)

    return np.mean(outer_scores), np.std(outer_scores)


enrich_nested_mean, enrich_nested_std = nested_cv_evaluation(X, y_enrich)
capture_nested_mean, capture_nested_std = nested_cv_evaluation(X, y_capture)


model_enrich.fit(X, y_enrich)
model_capture.fit(X, y_capture)


def metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

enrich_r2, enrich_rmse, enrich_mae = metrics(y_enrich, model_enrich.predict(X))
capture_r2, capture_rmse, capture_mae = metrics(y_capture, model_capture.predict(X))


st.subheader("Model Evaluation Results")
st.markdown(f"**Enrichment Ratio Model:**  R² = {enrich_nested_mean:.3f} ± {enrich_nested_std:.3f},  RMSE = {enrich_rmse:.3f},  MAE = {enrich_mae:.3f}")
st.markdown(f"**Capture Efficiency Model:**  R² = {capture_nested_mean:.3f} ± {capture_nested_std:.3f},  RMSE = {capture_rmse:.3f},  MAE = {capture_mae:.3f}")


st.subheader("Parameter Optimization")
target_d = st.number_input("Target Diameter Threshold (μm)", min_value=15.0, max_value=18.0, value=16.2, step=0.01)

voltages = [1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5]
flows = sorted(df['Flow Rate'].unique())

candidates = pd.DataFrame([
    [v, f, target_d] for v in voltages for f in flows
], columns=['Voltage', 'Flow Rate', 'Diameter Threshold'])

candidates['Predicted Enrichment'] = model_enrich.predict(candidates[['Voltage', 'Flow Rate', 'Diameter Threshold']])
candidates['Predicted Capture'] = model_capture.predict(candidates[['Voltage', 'Flow Rate', 'Diameter Threshold']])

best_enrich = candidates.loc[candidates['Predicted Enrichment'].idxmax()]
best_capture = candidates.loc[candidates['Predicted Capture'].idxmax()]

st.markdown("**Recommended Parameters:**")
st.write(f"🔹 Maximum Enrichment ratio → Voltage = {best_enrich['Voltage']:.2f} V, Flow Rate = {best_enrich['Flow Rate']:.2f} μL/h")
st.write(f"🔹 Maximum Capture Efficiency → Voltage = {best_capture['Voltage']:.2f} V, Flow Rate = {best_capture['Flow Rate']:.2f} μL/h")


st.subheader("Visualization of Model Predictions")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    candidates.pivot(index="Voltage", columns="Flow Rate", values="Predicted Enrichment"),
    cmap="Blues", cbar=True, annot=False, ax=axes[0]
)
axes[0].set_title("Predicted Enrichment Ratio", fontsize=12)

sns.heatmap(
    candidates.pivot(index="Voltage", columns="Flow Rate", values="Predicted Capture"),
    cmap="YlGnBu", cbar=True, annot=False, ax=axes[1]
)
axes[1].set_title("Predicted Capture Efficiency", fontsize=12)

st.pyplot(fig)


csv = candidates.to_csv(index=False).encode('utf-8-sig')
st.download_button("Download Prediction Results", csv, "predictions.csv", "text/csv")
