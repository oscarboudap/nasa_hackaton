# Exoplanet-AI — Space Apps 2025


**Objetivo MVP (48h)**: Detectar candidatos a exoplanetas por **tránsitos** con IA, generar un **JSON físico** uniforme y mostrarlo en una **demo web**.


### Entregables
- API `/infer/transit` (FastAPI) → JSON con probabilidad de planeta + parámetros de tránsito.
- Script `train.py` para entrenar el modelo (dataset de ejemplo incluido).
- Dashboard `streamlit run app/dashboard.py` para subir curva de luz y ver resultado.
- Métricas: ROC-AUC, F1, calibración.


### Quickstart
```bash
poetry install
poetry run uvicorn src.serving.api:app --reload
poetry run streamlit run app/dashboard.py
```


### Roadmap corto (post-MVP)
RVNet → LensNet → Atmósferas surrogate → Fusión (PoE) → Índice de Habitabilidad.