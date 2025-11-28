import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler




np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "age": np.random.randint(18, 70, n),
    "deposit_count": np.random.poisson(10, n),
    "avg_bet": np.random.uniform(1, 200, n),
    "lost_total": np.random.uniform(0, 5000, n),
    "won_total": np.random.uniform(0, 5000, n),
    "sessions_last_30d": np.random.randint(0, 50, n),
})


data["churn"] = (
    (data["sessions_last_30d"] < 5) |
    (data["deposit_count"] < 3) |
    (data["lost_total"] < data["won_total"] * 0.5)
).astype(int)



X = data.drop("churn", axis=1)
y = data["churn"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)




model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)




y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))



new_client = pd.DataFrame({
    "age": [30],
    "deposit_count": [4],
    "avg_bet": [35],
    "lost_total": [300],
    "won_total": [500],
    "sessions_last_30d": [3]
})

new_client_scaled = scaler.transform(new_client)
prediction = model.predict(new_client_scaled)

print("\nПрогноз:", "УЙДЁТ" if prediction[0] == 1 else "ОСТАНЕТСЯ")
