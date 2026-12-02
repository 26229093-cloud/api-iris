# Sua API no Ar — Iris + Flask

## Rodar local
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py          # gera model.pkl
python app.py            # sobe em http://localhost:5000
```

Testar:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```
Resposta: `{"classe":"setosa","probabilidades":{...}}`

## Push para o GitHub (inclua o model.pkl!)
```bash
git init && git add . && git commit -m "API Iris"
git branch -M main
git remote add origin https://github.com/SEU_USUARIO/api-iris.git
git push -u origin main
```

## Deploy no Render
1. New + > Web Service > conecte o repositório.
2. Build Command: `pip install -r requirements.txt`
3. Start Command: `gunicorn app:app`
4. Instance type: Free. Clique em Deploy e copie a URL pública.

## Deploy no Railway
New Project > Deploy from GitHub repo. O `Procfile` já define o start (`gunicorn app:app --bind 0.0.0.0:$PORT`). Em Settings > Networking, clique em Generate Domain.

## Checklist do deploy (onde está cada item)
1. Modelo salvo (.pkl): `train.py` gera `model.pkl`
2. Features mapeadas e validadas: lista `FEATURES` + validação no `/predict`
3. Flask sem erros de sintaxe: `python app.py` roda
4. Modelo carregado globalmente: `MODEL` no topo do `app.py`
5. POST retornando JSON válido: `jsonify` em todas as respostas
6. Erros e dados ausentes: respostas 400/500 com mensagem
7. requirements.txt com versões exatas: `==` em todas as linhas
8. Gunicorn como servidor de produção: `Procfile` / Start Command
9. Código versionado no GitHub: passo acima
10. Variáveis de ambiente e porta: `PORT` lida do ambiente (Render/Railway definem sozinhos)

Aviso: o `model.pkl` foi treinado com scikit-learn 1.9.1. Mantenha a mesma versão no deploy, senão o joblib pode falhar ao carregar.
