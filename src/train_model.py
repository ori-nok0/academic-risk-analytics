import pandas as pd
import sqlite3
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc
import xgboost as xgb
import matplotlib.pyplot as plt
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
db_path = os.path.join(BASE_DIR, "data", "database.db")
models_path = os.path.join(BASE_DIR, "models")

os.makedirs(models_path, exist_ok=True)

# Загружаем данные
conn = sqlite3.connect(db_path)
df = pd.read_sql("SELECT * FROM students", conn)
print("Количество строк в базе:", len(df))

conn.close()

X = df[["avg_grade", "attendance", "retakes", "lms_activity"]]
y = df["risk_group"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# XGBoost
xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

print("=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

print("=== XGBoost ===")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print(classification_report(y_test, xgb_pred))

# ROC-кривая
y_prob = xgb_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost")
plt.legend()

roc_path = os.path.join(BASE_DIR, "data", "roc_curve.png")
plt.savefig(roc_path)
plt.close()

# Сохраняем модели
joblib.dump(rf, os.path.join(models_path, "random_forest.pkl"))
joblib.dump(xgb_model, os.path.join(models_path, "xgboost.pkl"))

print("✅ Модели обучены.")
print("ROC сохранён:", roc_path)