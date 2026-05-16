import pandas as pd
import sqlite3
import os

# Определяем путь к проекту
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "students.csv")
db_path = os.path.join(BASE_DIR, "data", "database.db")

# Читаем CSV
df = pd.read_csv(data_path)

# Заполнение пропусков (на всякий случай)
df.fillna(df.median(numeric_only=True), inplace=True)

# Подключение к SQLite
conn = sqlite3.connect(db_path)

# Сохраняем таблицу
df.to_sql("students", conn, if_exists="replace", index=False)

conn.close()

print(" Данные загружены в SQLite.")
print("База данных создана по пути:", db_path)