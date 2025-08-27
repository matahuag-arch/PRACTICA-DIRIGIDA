# ML Geología — Fase 4 (Trabajo individual)

Repositorio base para la **fase 4: Aplicación** del curso *Machine Learning aplicado a la geología: implementación con Python*.

## 🎯 Objetivo
Implementar la **evaluación de un modelo de clasificación** y aplicar **técnicas de selección de características** para optimizarlo. Comparar rendimiento **antes y después** y documentar hallazgos.

## 🧱 Estructura
```
repo_ml_geologia_fase4/
├─ data/
│  └─ generate_dataset.py        # Genera dataset geológico sintético
├─ src/
│  ├─ feature_selection.py       # Métodos de selección de características
│  └─ train_eval.py              # Entrena, evalúa y guarda métricas/figuras
├─ outputs/                      # Resultados (se autocompleta)
├─ requirements.txt
├─ .gitignore
├─ LICENSE
└─ README.md
```

## ⚙️ Instalación (local o Colab)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 🗂️ 1) Generar dataset
```bash
python data/generate_dataset.py --n-per-class 100 --out data/geological_dataset.csv
```

## 🤖 2) Entrenar y evaluar
```bash
# Sin selección de características
python src/train_eval.py --data data/geological_dataset.csv --model random_forest --save-prefix outputs/base

# Con selección de características (KBest/chi2, k=3)
python src/train_eval.py --data data/geological_dataset.csv --model random_forest   --fs-method kbest --k 3 --save-prefix outputs/kbest3

# Con RFE (regresión logística, 3 características)
python src/train_eval.py --data data/geological_dataset.csv --model random_forest   --fs-method rfe --rfe-estimator logistic --k 3 --save-prefix outputs/rfe3

# Con importancia de modelo (RandomForest)
python src/train_eval.py --data data/geological_dataset.csv --model random_forest   --fs-method model_importance --k 3 --save-prefix outputs/modelimp3
```

## 📈 Salidas esperadas
- `outputs/*_metrics.json` → accuracy, recall, f1, auc_ovr, matriz de confusión.
- `outputs/*_confusion_matrix.png` → figura de la matriz.
- `outputs/*_feature_importances.json` (si aplica).

## 📝 Entregable sugerido
- Un **informe breve (máx. 2 páginas)** con:
  1. Métricas base vs. optimizadas.
  2. Método de selección usado y justificación.
  3. Conclusión sobre impacto en precisión/relevancia en el contexto geológico.

## ✅ Rúbrica (resumen)
- Correcta ejecución y reproducibilidad (entorno, comandos).  
- Uso apropiado de métricas y al menos **una** técnica de selección.  
- Análisis comparativo claro y conclusiones fundamentadas.  

---

> Sugerencia: registra versiones de `requirements.txt` y fija la semilla para reproducibilidad.
