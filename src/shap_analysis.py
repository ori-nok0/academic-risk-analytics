import shap
import joblib
import pandas as pd
import sqlite3
import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
db_path = os.path.join(BASE_DIR, "data", "database.db")
model_path = os.path.join(BASE_DIR, "models", "xgboost.pkl")

# Загружаем модель
model = joblib.load(model_path)

# Загружаем данные
conn = sqlite3.connect(db_path)
df = pd.read_sql("SELECT * FROM students", conn)
conn.close()

X = df[["avg_grade", "attendance", "retakes", "lms_activity"]]

# SHAP
explainer = shap.Explainer(model)
shap_values = explainer(X)

plt.figure()
shap.summary_plot(shap_values, X, show=False)

shap_path = os.path.join(BASE_DIR, "data", "shap_summary.png")
plt.savefig(shap_path, bbox_inches="tight")
plt.close()

print(" SHAP-анализ выполнен.")
print("Файл сохранён:", shap_path)