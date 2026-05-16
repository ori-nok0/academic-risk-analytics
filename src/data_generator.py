import pandas as pd
import numpy as np
from faker import Faker
import random
import os

fake = Faker()
np.random.seed(42)

N = 1000

data = []

for i in range(N):
    avg_grade = round(np.random.normal(3.8, 0.7), 2)
    attendance = random.randint(50, 100)
    retakes = random.randint(0, 3)
    lms_activity = random.randint(10, 100)

    # Вероятностная модель риска
    risk_probability = (
        (4 - avg_grade) * 0.4 +
        (100 - attendance) * 0.01 +
        retakes * 0.3 +
        (50 - lms_activity) * 0.005
    )

    risk_probability = max(0, min(1, risk_probability))

    risk = np.random.binomial(1, risk_probability)

    data.append([
        i,
        fake.name(),
        random.randint(18, 24),
        avg_grade,
        attendance,
        retakes,
        lms_activity,
        risk
    ])

columns = [
    "student_id",
    "name",
    "age",
    "avg_grade",
    "attendance",
    "retakes",
    "lms_activity",
    "risk_group"
]

df = pd.DataFrame(data, columns=columns)

print("Количество строк в DataFrame:", len(df))  # ВАЖНО ДЛЯ ПРОВЕРКИ

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "students.csv")

df.to_csv(data_path, index=False)

print(" Данные сгенерированы и сохранены.")