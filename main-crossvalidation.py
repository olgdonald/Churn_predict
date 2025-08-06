# === Imports ===
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier, plot_importance

# === Chargement et nettoyage ===
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.drop(columns=['customerID'], inplace=True)
df.dropna(inplace=True)

# === Cible et variables ===
target = 'Churn'
y = df[target].map({'Yes': 1, 'No': 0})
X = df.drop(columns=[target])

categorical_cols = X.select_dtypes(include='object').columns.tolist()
numerical_cols = X.select_dtypes(exclude='object').columns.tolist()

# === Pipelines de prétraitement ===
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# === SMOTE (Oversampling des classes minoritaires) ===
smote = SMOTE(random_state=42)

# === Modèle XGBoost avec poids pour classe minoritaire ===
xgb = XGBClassifier(
    eval_metric='logloss',
    scale_pos_weight=3,  # ajusté selon ratio de churn
    random_state=42
)

# === Pipeline complet avec SMOTE ===
model_pipeline = ImbPipeline(steps=[
    ("preprocessing", preprocessor),
    ("smote", smote),
    ("classifier", xgb)
])

# === Split données ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# === Validation croisée ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    model_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring=['accuracy', 'roc_auc', 'precision', 'recall', 'f1']
)

print("\n=== Résultats de validation croisée (5-fold CV) ===")
for metric in ['test_accuracy', 'test_roc_auc', 'test_precision', 'test_recall', 'test_f1']:
    print(f"{metric.replace('test_', '').capitalize():<10}: {cv_results[metric].mean():.4f}")

# === Entraînement final ===
model_pipeline.fit(X_train, y_train)

# === Évaluation sur test set ===
y_pred = model_pipeline.predict(X_test)
y_proba = model_pipeline.predict_proba(X_test)[:, 1]

print("\n=== Rapport de classification (jeu de test) ===")
print(classification_report(y_test, y_pred))
print(f"ROC AUC (jeu de test) : {roc_auc_score(y_test, y_proba):.4f}")

# === Matrice de confusion ===
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Matrice de confusion")
plt.grid(False)
plt.show()

# === Courbe ROC ===
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("Courbe ROC")
plt.grid(True)
plt.show()

# === Interprétabilité avec SHAP ===
print("\n=== Interprétabilité SHAP ===")
X_preprocessed = preprocessor.fit_transform(X_train)
explainer = shap.Explainer(model_pipeline.named_steps['classifier'])
shap_values = explainer(X_preprocessed)

# Summary Plot
shap.summary_plot(shap_values, X_preprocessed, max_display=15, show=True)

# === Importance des variables ===
print("\n=== Importance des variables (top 15) ===")
plot_importance(model_pipeline.named_steps['classifier'], max_num_features=15, importance_type='gain')
plt.title("Importance des variables (Gain)")
plt.tight_layout()
plt.show()

# joblib.dump(model_pipeline, 'telco_churn_model.joblib')
# print(" Modèle sauvegardé sous 'telco_churn_model.joblib'")