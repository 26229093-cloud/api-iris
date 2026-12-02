"""Passos 1-3: dataset, treino rápido e serialização com joblib."""
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(f"Acurácia no teste: {accuracy_score(y_test, model.predict(X_test)):.2%}")

# Salva o modelo junto com os metadados que a API precisa (features e classes)
joblib.dump(
    {
        "model": model,
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "classes": list(iris.target_names),
    },
    "model.pkl",
)
print("Modelo salvo em model.pkl")
