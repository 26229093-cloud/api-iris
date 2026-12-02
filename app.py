"""Passo 4: API Flask com endpoint POST /predict."""
import os

import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)

# Modelo carregado UMA vez, globalmente (fora da rota)
ARTIFACT = joblib.load(os.path.join(os.path.dirname(__file__), "model.pkl"))
MODEL = ARTIFACT["model"]
FEATURES = ARTIFACT["features"]
CLASSES = ARTIFACT["classes"]


@app.get("/")
def health():
    return jsonify(status="ok", features=FEATURES, exemplo={f: 1.0 for f in FEATURES})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(erro="Envie um JSON no corpo da requisição."), 400

    # Validação: campos ausentes
    faltando = [f for f in FEATURES if f not in data or data[f] is None]
    if faltando:
        return jsonify(erro="Campos ausentes.", faltando=faltando), 400

    # Validação: tipo numérico e valores positivos
    try:
        valores = [float(data[f]) for f in FEATURES]
    except (TypeError, ValueError):
        return jsonify(erro="Todos os campos devem ser numéricos."), 400
    if any(v <= 0 for v in valores):
        return jsonify(erro="Os valores devem ser maiores que zero."), 400

    try:
        indice = int(MODEL.predict([valores])[0])
        probas = MODEL.predict_proba([valores])[0]
    except Exception:
        return jsonify(erro="Falha ao gerar a predição."), 500

    return jsonify(
        classe=CLASSES[indice],
        probabilidades={c: round(float(p), 4) for c, p in zip(CLASSES, probas)},
    )


if __name__ == "__main__":
    # Só para teste local; em produção quem serve é o Gunicorn
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
