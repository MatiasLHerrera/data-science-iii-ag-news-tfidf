# Pre-entrega 3 — Clasificador supervisado con TF-IDF

Pipeline completo de clasificación de noticias **AG News** con `TfidfVectorizer` y un
clasificador lineal. Se reutiliza el texto limpio de la Pre-entrega 2 y se respeta la separación
train/test provista por la cátedra.

## Dataset y prevención de data leakage

- `data/ag_news_train.csv`: 120.000 noticias (30.000 por clase).
- `data/ag_news_test.csv`: 7.600 noticias (1.900 por clase).
- `data/ag_news_train_clean.csv` / `data/ag_news_test_clean.csv`: texto lematizado y sin
  stop-words obtenido en la Pre-entrega 2.

**Selección sin leakage.** El test no participa de ninguna decisión. Del train se separa un
10% estratificado para validación (12.000 noticias). La grilla de hiperparámetros y la elección
del clasificador se hacen con ese conjunto de validación. Recién al final se reajusta el
`TfidfVectorizer` y el modelo sobre los 120.000 ejemplos de train y se evalúa **una sola vez**
sobre test. El vocabulario y el IDF nunca ven el test.

## Pipeline

1. Carga de los splits y de la columna `text_clean`.
2. Separación estratificada del train: 108.000 para selección y 12.000 para validación.
3. Búsqueda en grilla de `max_features` ∈ {20k, 50k, 100k} y
   `ngram_range` ∈ {(1,1), (1,2)} evaluada en validación.
4. Comparación de tres clasificadores sobre la mejor configuración, también en validación:
   `LinearSVC`, `LogisticRegression` y `MultinomialNB`.
5. Refit final sobre todo el train y evaluación única en test.
6. Reporte de clasificación, matriz de confusión, métricas por clase y coeficientes
   interpretables.

## Configuración final

| Parámetro | Valor |
|---|---|
| `max_features` | 100.000 |
| `ngram_range` | (1, 2) |
| `min_df` | 2 |
| `sublinear_tf` | True |
| `lowercase` | False (el texto ya está normalizado) |
| Clasificador | `LinearSVC(C=1.0)` |
| Matriz train | 120.000 × 100.000 (dispersa) |

## Resultados de la grilla (validación)

| max_features | ngram_range | Accuracy val | F1 macro val |
|---:|---|---:|---:|
| **100.000** | **(1, 2)** | **0,9167** | **0,9167** |
| 50.000 | (1, 2) | 0,9159 | 0,9159 |
| 50.000 | (1, 1) | 0,9140 | 0,9139 |
| 100.000 | (1, 1) | 0,9140 | 0,9139 |
| 20.000 | (1, 1) | 0,9133 | 0,9133 |
| 20.000 | (1, 2) | 0,9112 | 0,9112 |

Los bigramas aportan contexto útil (`oil price`, `prime minister`, `red sox`) y mejoran el F1
en validación. **50k y 100k unigramas dan exactamente el mismo resultado porque el vocabulario
de unigramas tiene solo 30.467 términos**: pedir 100k no agrega features nuevas. Con bigramas,
en cambio, 100k sí aporta y es la mejor configuración.

## Comparación de clasificadores (validación)

| Modelo | Accuracy val | F1 macro val | Tiempo de entrenamiento |
|---|---:|---:|---:|
| **LinearSVC** | **0,9167** | **0,9167** | 4,3 s |
| LogisticRegression | 0,9141 | 0,9140 | 4,9 s |
| MultinomialNB | 0,9113 | 0,9111 | 0,02 s |

**¿Por qué LinearSVC?** SVM y regresión logística quedan prácticamente empatados: la diferencia
es de 0,0027 en F1 macro, dentro del margen de error de una validación de 12.000 ejemplos
(aproximadamente ±0,005). No se elige SVM por una superioridad estadística clara, sino porque
entrena algo más rápido, maneja bien matrices dispersas de alta dimensión y no necesita calibrar
probabilidades para esta tarea. Naive Bayes es el más rápido, pero asume independencia
condicional entre palabras, un supuesto que en noticias no se cumple.

## Métricas finales en test

| Clase | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Business | 0,8776 | 0,8795 | 0,8785 | 1.900 |
| Sci_Tech | 0,8905 | 0,8947 | 0,8926 | 1.900 |
| Sports | 0,9545 | 0,9816 | 0,9678 | 1.900 |
| World | 0,9318 | 0,8989 | 0,9151 | 1.900 |

**Accuracy global: 0,9137 — F1 macro: 0,9135.** El test se usó una sola vez, después de elegir
todo con validación.

## Análisis de la matriz de confusión

La matriz completa está en `outputs/confusion_matrix.png`. Los patrones principales son:

- **Business ↔ Sci_Tech** es la confusión más frecuente: 155 noticias de Business se predicen
  como Sci_Tech y 135 de Sci_Tech como Business. Comparten vocabulario de empresas, productos,
  resultados financieros y tecnología (`company`, `market`, `software`, `apple`, `microsoft`,
  `earnings`).
- **World ↔ Business** también se mezcla: 89 noticias de World caen en Business y 58 de Business
  caen en World, por términos como `oil`, `trade`, `economy`, `sanctions` y `government`.
- **World → Sports**: 58 noticias de World se predicen como Sports. Son eventos deportivos
  internacionales (Juegos Olímpicos, fútbol, selecciones) que comparten entidades de países y
  ciudades con noticias de política exterior.
- **Sports** es la clase más fácil: su vocabulario (`coach`, `team`, `cup`, `nba`, `nfl`,
  `baseball`) es muy específico, con F1 0,968.
- **World** tiene buen recall (0,899) pero comparte frontera con Business y Sports; sus features
  más pesadas son entidades y geografía (`iraq`, `arafat`, `palestinian`, `nuclear`, `troop`).
- **Sci_Tech** mejora con términos técnicos claros (`nasa`, `linux`, `dvd`, `software`,
  `internet`), pero baja en notas de tecnología de consumo con lenguaje de negocios.

## Limitaciones

- **Ruido de fuente en las top features.** Aunque se limpiaron agencias y dominios, quedaron
  tokens como `adv` (marcas "ADV:" de avisos), `update tokyo` (estilo de agencia) y
  `wire magazine` (nombre de publicación). El modelo puede estar aprendiendo la fuente y no solo
  el tema. Una mejora sería filtrar esas fuentes o validar en un corpus con otras fuentes.
- **Clases intrínsecamente solapadas.** Business y Sci_Tech comparten mucho vocabulario; una
  noticia sobre resultados de una tecnológica puede pertenecer legítimamente a cualquiera de las
  dos.
- **Bolsa de palabras.** TF-IDF no captura orden ni contexto; los bigramas mitigan parcialmente
  el problema, pero no lo resuelven.

## Cómo ejecutarlo

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train_tfidf.py
# Si ya existe outputs/grid_results.csv y solo se quiere reentrenar el mejor modelo:
python src/train_tfidf.py --skip-grid

# Medición de inferencia end-to-end (SpaCy + TF-IDF + SVM)
python src/benchmark_inference.py
```

Si los archivos `data/ag_news_*_clean.csv` no existen, el script preprocesa el texto crudo y
requiere el modelo de SpaCy:

```bash
python -m spacy download en_core_web_sm
```

## Artefactos de salida

- `outputs/grid_results.csv`: resultados de las seis configuraciones en validación.
- `outputs/classifier_comparison.csv`: comparación de los tres clasificadores en validación.
- `outputs/classification_report.txt`: reporte completo de scikit-learn en test.
- `outputs/confusion_matrix.png`: matriz de confusión del mejor modelo en test.
- `outputs/metricas_por_clase.csv`: precision, recall, F1 y support por clase.
- `outputs/top_features.csv`: 15 features con mayor peso por clase.
- `outputs/metrics.json`: resumen reproducible con selección, validación y test.
- `outputs/model.joblib`: vectorizador + modelo entrenados sobre todo el train.
- `outputs/ejemplos_predicciones.csv`: 20 ejemplos de test con predicción.
- `outputs/inference_benchmark.json`: tiempo de inferencia end-to-end (SpaCy + TF-IDF + SVM).

## Estructura

```
ag-news-tfidf/
├── cargar_dataset.py
├── data/
├── outputs/
├── src/
│   ├── preprocess.py
│   ├── train_tfidf.py
│   └── benchmark_inference.py
├── requirements.txt
└── README.md
```
